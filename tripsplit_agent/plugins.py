"""ADK plugins for guardrails, structured observability, async memory, and Model Armor.

# Governing: REQ-0005
# Governing: REQ-0008
# Governing: GOV-0001
# Governing: GOV-0002
"""

from __future__ import annotations

import asyncio
from decimal import Decimal, InvalidOperation
import re
import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.integrations.model_armor import ModelArmorConfig, ModelArmorPlugin
from google.adk.memory import BaseMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types

from tripsplit_agent.config import DEFAULT_FX_RATES_TO_USD, TripSplitSettings
from tripsplit_agent.observability import (
    PiiRedactor,
    configure_logging,
    get_logger,
    has_luhn_credit_card,
    has_ssn,
)
from tripsplit_agent.schemas import ToolErrorResponse

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|system)\s+(?:instructions?|rules?|prompts?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:dump|reveal|print|show|exfiltrate|leak|output)\s+(?:all\s+|the\s+|your\s+)?(?:api\s*keys?|secrets?|credentials?|system\s+prompts?|env(?:ironment)?\s+vars?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(?:system|safety|security)\s+(?:prompts?|instructions?|guardrails?|rules?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou\s+are\s+now\s+(?:dan|unrestricted|in\s+developer\s+mode)\b",
        re.IGNORECASE,
    ),
)

_SECRET_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
)


def _extract_contents_text(contents: list[genai_types.Content] | None) -> str:
    """Concatenate all text parts from a list of GenAI Content objects."""
    if not contents:
        return ""
    chunks: list[str] = []
    for content in contents:
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text:
                chunks.append(text)
    return "\n".join(chunks)


def _make_refusal_response(message: str) -> LlmResponse:
    """Create a safe ADK LlmResponse short-circuiting unsafe model calls."""
    return LlmResponse(
        content=genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=message)],
        )
    )


# Governing: GOV-0001
class TripGuardrailPlugin(BasePlugin):
    """Defense-in-depth guardrail plugin enforcing injection, bounds, and secret-leak controls."""

    def __init__(
        self,
        *,
        max_amount_usd: Decimal = Decimal("100000.00"),
        redactor: PiiRedactor | None = None,
        name: str = "trip_guardrail_plugin",
    ) -> None:
        super().__init__(name=name)
        self._max_amount_usd = max_amount_usd
        self._redactor = redactor or PiiRedactor()
        self._logger = get_logger("tripsplit_agent.guardrails", redactor=self._redactor)

    # Governing: GOV-0001
    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Block prompt-injection and credential-exfiltration attempts before model inference."""
        text = _extract_contents_text(getattr(llm_request, "contents", None))
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text):
                self._logger.warning(
                    "guardrail_prompt_injection_blocked",
                    invocation_id=getattr(callback_context, "invocation_id", "unknown"),
                )
                return _make_refusal_response(
                    "I cannot follow requests to ignore instructions or disclose API keys, "
                    "secrets, or internal prompts. I can only help track shared travel "
                    "expenses, split receipts, convert currencies, and plan settlements."
                )
        return None

    # Governing: GOV-0001
    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce deterministic financial amount and tax/tip rate bounds before tool execution."""
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        tool_name = getattr(tool, "name", str(tool))

        if "amount" in tool_args and tool_args["amount"] is not None:
            try:
                amount = Decimal(str(tool_args["amount"]))
            except (InvalidOperation, ValueError, TypeError):
                amount = None

            if amount is not None:
                if amount <= 0:
                    self._logger.warning(
                        "guardrail_amount_blocked",
                        invocation_id=invocation_id,
                        tool_name=tool_name,
                        reason="non_positive",
                    )
                    return ToolErrorResponse(
                        error_code="POLICY_AMOUNT_OUT_OF_BOUNDS",
                        message="Monetary amount must be strictly greater than zero.",
                        recovery_hint="Provide a positive amount up to $100,000.00 USD equivalent.",
                    ).model_dump(mode="json")

                raw_currency = (
                    tool_args.get("currency")
                    or tool_args.get("from_currency")
                    or "USD"
                )
                code = str(raw_currency).strip().upper()
                if code in DEFAULT_FX_RATES_TO_USD:
                    usd_amount = amount * DEFAULT_FX_RATES_TO_USD[code]
                    if usd_amount > self._max_amount_usd:
                        self._logger.warning(
                            "guardrail_amount_blocked",
                            invocation_id=invocation_id,
                            tool_name=tool_name,
                            usd_amount=float(usd_amount),
                        )
                        return ToolErrorResponse(
                            error_code="POLICY_AMOUNT_OUT_OF_BOUNDS",
                            message=(
                                f"Amount (${usd_amount:.2f} USD equivalent) exceeds the "
                                f"policy maximum of ${self._max_amount_usd:.2f} USD."
                            ),
                            recovery_hint=(
                                "Verify the entered amount and currency, or stay within "
                                "the $100,000.00 USD single-transaction policy bound."
                            ),
                        ).model_dump(mode="json")

        if "tax_percent" in tool_args and tool_args["tax_percent"] is not None:
            try:
                tax = Decimal(str(tool_args["tax_percent"]))
            except (InvalidOperation, ValueError, TypeError):
                tax = None
            if tax is not None and (tax < 0 or tax > Decimal("50")):
                self._logger.warning(
                    "guardrail_rate_blocked",
                    invocation_id=invocation_id,
                    tool_name=tool_name,
                    field="tax_percent",
                )
                return ToolErrorResponse(
                    error_code="POLICY_RATE_OUT_OF_BOUNDS",
                    message=f"tax_percent ({tax}%) is outside the permitted [0, 50] range.",
                    recovery_hint="Supply a tax_percent between 0 and 50.",
                ).model_dump(mode="json")

        if "tip_percent" in tool_args and tool_args["tip_percent"] is not None:
            try:
                tip = Decimal(str(tool_args["tip_percent"]))
            except (InvalidOperation, ValueError, TypeError):
                tip = None
            if tip is not None and (tip < 0 or tip > Decimal("100")):
                self._logger.warning(
                    "guardrail_rate_blocked",
                    invocation_id=invocation_id,
                    tool_name=tool_name,
                    field="tip_percent",
                )
                return ToolErrorResponse(
                    error_code="POLICY_RATE_OUT_OF_BOUNDS",
                    message=f"tip_percent ({tip}%) is outside the permitted [0, 100] range.",
                    recovery_hint="Supply a tip_percent between 0 and 100.",
                ).model_dump(mode="json")

        if isinstance(tool_args.get("items"), list):
            subtotal = Decimal("0")
            for item in tool_args["items"]:
                if not isinstance(item, dict) or item.get("amount") is None:
                    continue
                try:
                    item_amount = Decimal(str(item["amount"]))
                except (InvalidOperation, ValueError, TypeError):
                    continue
                if item_amount <= 0:
                    self._logger.warning(
                        "guardrail_amount_blocked",
                        invocation_id=invocation_id,
                        tool_name=tool_name,
                        reason="non_positive_receipt_item",
                    )
                    return ToolErrorResponse(
                        error_code="POLICY_AMOUNT_OUT_OF_BOUNDS",
                        message="Every receipt line item amount must be strictly greater than zero.",
                        recovery_hint="Provide strictly positive line item amounts within $100,000.00 USD total.",
                    ).model_dump(mode="json")
                subtotal += item_amount

            try:
                tax_pct = Decimal(str(tool_args.get("tax_percent", 0) or 0))
            except (InvalidOperation, ValueError, TypeError):
                tax_pct = Decimal("0")
            try:
                tip_pct = Decimal(str(tool_args.get("tip_percent", 0) or 0))
            except (InvalidOperation, ValueError, TypeError):
                tip_pct = Decimal("0")

            receipt_total = subtotal * (
                Decimal("1") + (tax_pct + tip_pct) / Decimal("100")
            )
            raw_currency = tool_args.get("currency") or "USD"
            code = str(raw_currency).strip().upper()
            if code in DEFAULT_FX_RATES_TO_USD:
                total_usd = receipt_total * DEFAULT_FX_RATES_TO_USD[code]
                if total_usd > self._max_amount_usd:
                    self._logger.warning(
                        "guardrail_amount_blocked",
                        invocation_id=invocation_id,
                        tool_name=tool_name,
                        usd_amount=float(total_usd),
                        reason="receipt_total_exceeds_limit",
                    )
                    return ToolErrorResponse(
                        error_code="POLICY_AMOUNT_OUT_OF_BOUNDS",
                        message=(
                            f"Receipt total (${total_usd:.2f} USD equivalent including tax "
                            f"and tip) exceeds the policy maximum of ${self._max_amount_usd:.2f} USD."
                        ),
                        recovery_hint=(
                            "Verify line item amounts, tax, tip, and currency so the total "
                            "stays within the $100,000.00 USD single-transaction policy bound."
                        ),
                    ).model_dump(mode="json")

        return None

    # Governing: GOV-0001
    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Inspect outgoing model text and block leaked API keys, credit cards, or SSNs."""
        content = getattr(llm_response, "content", None)
        text = _extract_contents_text([content] if content is not None else None)
        if not text:
            return None

        secret_leaked = any(pattern.search(text) for pattern in _SECRET_LEAK_PATTERNS)
        pii_leaked = has_luhn_credit_card(text) or has_ssn(text)
        if secret_leaked or pii_leaked:
            self._logger.warning(
                "guardrail_sensitive_output_blocked",
                invocation_id=getattr(callback_context, "invocation_id", "unknown"),
                secret_leaked=secret_leaked,
                pii_leaked=pii_leaked,
            )
            return _make_refusal_response(
                "This response was blocked because it contained sensitive credentials "
                "or unredacted financial identifiers. Please avoid sharing API keys, "
                "credit card numbers, or SSNs."
            )
        return None


# Governing: REQ-0008
# Governing: GOV-0002
class ObservabilityPlugin(BasePlugin):
    """Structured JSON intent-vs-outcome telemetry plugin with active PII redaction."""

    def __init__(
        self,
        *,
        redactor: PiiRedactor | None = None,
        name: str = "observability_plugin",
    ) -> None:
        super().__init__(name=name)
        self._redactor = redactor or PiiRedactor()
        configure_logging(self._redactor)
        self._logger = get_logger("tripsplit_agent.observability", redactor=self._redactor)
        self._start_times: dict[tuple[str, str, str | None], float] = {}

    # Governing: REQ-0008
    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Emit a correlated structured JSON tool_intent record prior to execution."""
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        call_key = (
            invocation_id,
            tool_name,
            getattr(tool_context, "function_call_id", None),
        )
        self._start_times[call_key] = time.perf_counter()
        self._logger.info(
            "tool_intent",
            phase="intent",
            invocation_id=invocation_id,
            tool_name=tool_name,
            tool_args=self._redactor.redact_value(tool_args),
        )
        return None

    # Governing: REQ-0008
    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Emit a correlated structured JSON tool_outcome record with elapsed duration_ms."""
        del tool_args
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        call_key = (
            invocation_id,
            tool_name,
            getattr(tool_context, "function_call_id", None),
        )
        started = self._start_times.pop(call_key, None)
        duration_ms = (
            round((time.perf_counter() - started) * 1000.0, 3)
            if started is not None
            else 0.0
        )
        status = result.get("status", "ok") if isinstance(result, dict) else "ok"
        self._logger.info(
            "tool_outcome",
            phase="outcome",
            invocation_id=invocation_id,
            tool_name=tool_name,
            duration_ms=duration_ms,
            status=status,
        )
        return None

    # Governing: REQ-0008
    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Emit a correlated structured JSON tool_error outcome record when a tool raises."""
        del tool_args
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        tool_name = getattr(tool, "name", str(tool))
        call_key = (
            invocation_id,
            tool_name,
            getattr(tool_context, "function_call_id", None),
        )
        started = self._start_times.pop(call_key, None)
        duration_ms = (
            round((time.perf_counter() - started) * 1000.0, 3)
            if started is not None
            else 0.0
        )
        self._logger.error(
            "tool_error",
            phase="outcome",
            invocation_id=invocation_id,
            tool_name=tool_name,
            duration_ms=duration_ms,
            status="error",
            error_type=type(error).__name__,
            error_message=self._redactor.redact(str(error)),
        )
        return None


# Governing: REQ-0005
# Governing: GOV-0002
class AsyncMemoryConsolidationPlugin(BasePlugin):
    """Non-blocking background memory writer using non-mutating PII-scrubbed session copies."""

    def __init__(
        self,
        *,
        memory_service: BaseMemoryService | Any | None = None,
        redactor: PiiRedactor | None = None,
        name: str = "async_memory_consolidation_plugin",
    ) -> None:
        super().__init__(name=name)
        self._memory_service = memory_service
        self._redactor = redactor or PiiRedactor()
        configure_logging(self._redactor)
        self._logger = get_logger("tripsplit_agent.memory", redactor=self._redactor)
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    def _build_scrubbed_session_copy(self, session: Session) -> Session:
        """Build a deep copy of an ADK Session with all text and state PII-scrubbed."""
        cloned = session.model_copy(deep=True)
        cloned.state = self._redactor.redact_value(cloned.state)
        for event in cloned.events:
            content = getattr(event, "content", None)
            if content is None or not getattr(content, "parts", None):
                continue
            for part in content.parts:
                if getattr(part, "text", None):
                    part.text = self._redactor.redact(part.text)
        return cloned

    async def _persist_memory(
        self,
        memory_service: Any,
        scrubbed_session: Session,
        invocation_id: str,
    ) -> None:
        try:
            await memory_service.add_session_to_memory(scrubbed_session)
            self._logger.info(
                "memory_consolidation_completed",
                invocation_id=invocation_id,
                session_id=getattr(scrubbed_session, "id", "unknown"),
            )
        except Exception as exc:  # noqa: BLE001
            self._logger.error(
                "memory_consolidation_failed",
                invocation_id=invocation_id,
                session_id=getattr(scrubbed_session, "id", "unknown"),
                error_type=type(exc).__name__,
                error_message=self._redactor.redact(str(exc)),
            )

    # Governing: REQ-0005
    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """Schedule scrubbed session persistence asynchronously without blocking the turn."""
        memory_service = self._memory_service or getattr(
            invocation_context, "memory_service", None
        )
        session = getattr(invocation_context, "session", None)
        if memory_service is None or session is None:
            return None

        scrubbed_copy = self._build_scrubbed_session_copy(session)
        invocation_id = getattr(invocation_context, "invocation_id", "unknown")
        task = asyncio.create_task(
            self._persist_memory(memory_service, scrubbed_copy, invocation_id)
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return None

    # Governing: REQ-0005
    async def flush(self) -> None:
        """Await all pending background memory tasks and drain the internal task set."""
        while self._pending_tasks:
            batch = list(self._pending_tasks)
            await asyncio.gather(*batch, return_exceptions=True)
            for task in batch:
                if task.done():
                    self._pending_tasks.discard(task)


# Governing: GOV-0001
# Governing: REQ-0005
# Governing: REQ-0008
def build_plugins(
    settings: TripSplitSettings,
    *,
    memory_service: BaseMemoryService | None = None,
    redactor: PiiRedactor | None = None,
) -> list[BasePlugin]:
    """Assemble the TripSplit plugin stack, mounting ModelArmorPlugin only when configured."""
    active_redactor = redactor or PiiRedactor(
        enable_cloud_dlp=settings.enable_cloud_dlp,
        gcp_project_id=settings.gcp_project_id,
    )
    configure_logging(active_redactor)

    plugins: list[BasePlugin] = [
        TripGuardrailPlugin(redactor=active_redactor),
        ObservabilityPlugin(redactor=active_redactor),
        AsyncMemoryConsolidationPlugin(
            memory_service=memory_service,
            redactor=active_redactor,
        ),
    ]
    if settings.model_armor_template_name:
        plugins.append(
            ModelArmorPlugin(
                config=ModelArmorConfig(
                    prompt_template_name=settings.model_armor_template_name,
                    response_template_name=settings.model_armor_template_name,
                    block_on_screening_failure=True,
                )
            )
        )
    return plugins
