"""Structured JSON logging, OpenTelemetry tracing, and PII redaction for TripSplit.

# Governing: REQ-0008
# Governing: REQ-0009
# Governing: GOV-0002
"""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

from google.adk.telemetry.setup import OTelHooks, maybe_set_otel_providers
from opentelemetry import trace
from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
import structlog

from tripsplit_agent.config import TripSplitSettings

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_PHONE_RE = re.compile(
    r"(?<![\d-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
_IBAN_CANDIDATE_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]){11,30}\b"
)

_ATTACHED_EXPORTER_IDS: set[int] = set()
_LOGGING_CONFIGURED = False
_ACTIVE_REDACTOR: "PiiRedactor | None" = None


def _passes_luhn(digits: str) -> bool:
    """Return True when a numeric string passes the Luhn check digit algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _passes_iban_mod97(candidate: str) -> bool:
    """Validate an IBAN candidate via ISO 13616 length and mod-97 check."""
    compact = re.sub(r"[ -]", "", candidate).upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]+$", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric_parts: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_parts.append(ch)
        else:
            numeric_parts.append(str(ord(ch) - ord("A") + 10))
    return int("".join(numeric_parts)) % 97 == 1


def has_luhn_credit_card(text: str) -> bool:
    """Return True if text contains any Luhn-valid credit card number."""
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _passes_luhn(digits):
            return True
    return False


def has_ssn(text: str) -> bool:
    """Return True if text contains a US Social Security Number pattern."""
    return bool(_SSN_RE.search(text))


# Governing: REQ-0009
def get_tracer(name: str = "tripsplit_agent") -> trace.Tracer:
    """Return the active OpenTelemetry tracer for TripSplit."""
    return trace.get_tracer(name)


# Governing: REQ-0009
def configure_tracing(
    settings: TripSplitSettings,
    *,
    exporter: SpanExporter | None = None,
) -> trace.Tracer:
    """Configure OpenTelemetry tracing idempotently across cloud and offline modes."""
    current_provider = trace.get_tracer_provider()
    provider: TracerProvider

    if isinstance(current_provider, TracerProvider):
        provider = current_provider
    elif settings.otel_to_cloud and exporter is None:
        cloud_exporter = CloudTraceSpanExporter(project_id=settings.gcp_project_id)
        maybe_set_otel_providers(
            otel_hooks_to_setup=[
                OTelHooks(span_processors=[BatchSpanProcessor(cloud_exporter)])
            ],
            otel_resource=Resource.create({"service.name": settings.app_name}),
        )
        updated = trace.get_tracer_provider()
        if isinstance(updated, TracerProvider):
            provider = updated
        else:
            provider = TracerProvider(
                resource=Resource.create({"service.name": settings.app_name})
            )
            trace.set_tracer_provider(provider)
    else:
        provider = TracerProvider(
            resource=Resource.create({"service.name": settings.app_name})
        )
        trace.set_tracer_provider(provider)

    if exporter is not None and id(exporter) not in _ATTACHED_EXPORTER_IDS:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        _ATTACHED_EXPORTER_IDS.add(id(exporter))

    return trace.get_tracer(settings.app_name)


# Governing: GOV-0002
class PiiRedactor:
    """Active PII redactor supporting Google Cloud DLP with fail-safe local fallback."""

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool = False,
        gcp_project_id: str | None = None,
        dlp_client: Any = None,
    ) -> None:
        self.enable_cloud_dlp = enable_cloud_dlp
        self.gcp_project_id = gcp_project_id
        self._dlp_client = dlp_client

    def _get_dlp_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _redact_local(self, text: str) -> str:
        """Apply deterministic regex and check-digit redaction locally."""

        def _replace_card(match: re.Match[str]) -> str:
            digits = re.sub(r"[ -]", "", match.group(0))
            if _passes_luhn(digits):
                return "[REDACTED_CREDIT_CARD]"
            return match.group(0)

        def _replace_iban(match: re.Match[str]) -> str:
            if _passes_iban_mod97(match.group(0)):
                return "[REDACTED_IBAN]"
            return match.group(0)

        redacted = _CARD_CANDIDATE_RE.sub(_replace_card, text)
        redacted = _IBAN_CANDIDATE_RE.sub(_replace_iban, redacted)
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
        redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
        redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        return redacted

    def _redact_with_cloud_dlp(self, text: str) -> str:
        """Delegate redaction to Google Cloud DLP deidentify_content API."""
        client = self._get_dlp_client()
        request: dict[str, Any] = {
            "parent": f"projects/{self.gcp_project_id}",
            "inspect_config": {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "IBAN_CODE"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                ]
            },
            "deidentify_config": {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "info_types": [{"name": "EMAIL_ADDRESS"}],
                            "primitive_transformation": {
                                "replace_config": {
                                    "new_value": {"string_value": "[REDACTED_EMAIL]"}
                                }
                            },
                        },
                        {
                            "info_types": [{"name": "PHONE_NUMBER"}],
                            "primitive_transformation": {
                                "replace_config": {
                                    "new_value": {"string_value": "[REDACTED_PHONE]"}
                                }
                            },
                        },
                        {
                            "info_types": [{"name": "CREDIT_CARD_NUMBER"}],
                            "primitive_transformation": {
                                "replace_config": {
                                    "new_value": {
                                        "string_value": "[REDACTED_CREDIT_CARD]"
                                    }
                                }
                            },
                        },
                        {
                            "info_types": [{"name": "IBAN_CODE"}],
                            "primitive_transformation": {
                                "replace_config": {
                                    "new_value": {"string_value": "[REDACTED_IBAN]"}
                                }
                            },
                        },
                        {
                            "info_types": [{"name": "US_SOCIAL_SECURITY_NUMBER"}],
                            "primitive_transformation": {
                                "replace_config": {
                                    "new_value": {"string_value": "[REDACTED_SSN]"}
                                }
                            },
                        },
                    ]
                }
            },
            "item": {"value": text},
        }
        response = client.deidentify_content(request=request)
        return str(response.item.value)

    # Governing: GOV-0002
    # Governing: REQ-0009
    def redact(self, text: str) -> str:
        """Redact PII from text, falling back safely to local redaction on DLP error."""
        if not text:
            return text
        with get_tracer().start_as_current_span("tripsplit.pii_redact") as span:
            span.set_attribute("tripsplit.operation", "pii_redact")
            span.set_attribute("tripsplit.dlp_enabled", bool(self.enable_cloud_dlp))
            if self.enable_cloud_dlp and self.gcp_project_id:
                try:
                    return self._redact_with_cloud_dlp(text)
                except Exception as exc:  # noqa: BLE001
                    span.set_attribute("tripsplit.dlp_fallback", True)
                    span.set_attribute("tripsplit.dlp_error", type(exc).__name__)
                    return self._redact_local(text)
            return self._redact_local(text)

    def redact_value(self, value: Any) -> Any:
        """Return a non-mutating copy of nested values with all strings PII-redacted."""
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, dict):
            return {k: self.redact_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value


def _cloud_logging_severity_processor(
    _logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Attach Cloud Logging compatible uppercase severity field."""
    event_dict["severity"] = method_name.upper()
    return event_dict


def _pii_redaction_processor(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Scrub all structured log fields through the active PiiRedactor."""
    redactor = _ACTIVE_REDACTOR or PiiRedactor()
    return {key: redactor.redact_value(val) for key, val in event_dict.items()}


# Governing: REQ-0008
# Governing: GOV-0002
def configure_logging(redactor: PiiRedactor | None = None) -> None:
    """Configure Cloud Logging compatible structlog JSON output with PII redaction."""
    global _LOGGING_CONFIGURED, _ACTIVE_REDACTOR
    if redactor is not None:
        _ACTIVE_REDACTOR = redactor
    elif _ACTIVE_REDACTOR is None:
        _ACTIVE_REDACTOR = PiiRedactor()

    if _LOGGING_CONFIGURED:
        return

    stdlib_logger = logging.getLogger("tripsplit_agent")
    stdlib_logger.setLevel(logging.INFO)
    if not stdlib_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        stdlib_logger.addHandler(handler)

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _cloud_logging_severity_processor,
            _pii_redaction_processor,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    _LOGGING_CONFIGURED = True


# Governing: REQ-0008
def get_logger(
    name: str = "tripsplit_agent",
    *,
    redactor: PiiRedactor | None = None,
) -> structlog.stdlib.BoundLogger:
    """Return a configured structlog JSON logger bound with active PII redaction."""
    configure_logging(redactor=redactor)
    return structlog.get_logger(name)
