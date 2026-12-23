"""Acceptance and unit tests for TripSplit tools, Pydantic schemas, persistence, and HITL gating.

Governing requirements:
# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0003
# Governing: REQ-0007
"""

from __future__ import annotations

from decimal import Decimal
import inspect
import json
from pathlib import Path
import sqlite3
from typing import Any

from google.adk.memory import InMemoryMemoryService, VertexAiMemoryBankService
from google.adk.sessions import DatabaseSessionService
from google.adk.tools.tool_confirmation import ToolConfirmation
from pydantic import ValidationError
import pytest


class FakeToolContext:
    """Deterministic offline stand-in for ADK ToolContext HITL confirmation hooks."""

    def __init__(
        self,
        *,
        tool_confirmation: ToolConfirmation | None = None,
        invocation_id: str = "inv-test-001",
    ) -> None:
        self.tool_confirmation = tool_confirmation
        self.invocation_id = invocation_id
        self.state: dict[str, Any] = {}
        self.confirmation_requests: list[dict[str, Any]] = []

    def request_confirmation(
        self,
        hint: str | None = None,
        payload: Any = None,
    ) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test to a fresh SQLite ledger/session DB under tmp_path."""
    ledger_path = tmp_path / "tripsplit_ledger.db"
    session_path = tmp_path / "tripsplit_sessions.db"

    monkeypatch.setenv("TRIPSPLIT_LEDGER_DB_URL", f"sqlite:///{ledger_path}")
    monkeypatch.setenv("TRIPSPLIT_SESSION_DB_URL", f"sqlite+aiosqlite:///{session_path}")
    for var in (
        "DATABASE_URL",
        "GCP_PROJECT_ID",
        "GCP_LOCATION",
        "AGENT_ENGINE_ID",
        "MODEL_ARMOR_TEMPLATE_NAME",
        "ENABLE_CLOUD_DLP",
        "SECRET_MANAGER_ENABLED",
        "OTEL_TO_CLOUD",
        "TRIPSPLIT_FAST_MODEL",
        "TRIPSPLIT_REASONING_MODEL",
        "TRIPSPLIT_HIGH_VALUE_THRESHOLD_USD",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return ledger_path


def _extract_participant_cents_map(
    payload: dict[str, Any],
    participants: set[str],
) -> dict[str, int]:
    """Extract the per-participant integer cents mapping from a tool response."""
    preferred_keys = (
        "participant_shares_cents",
        "shares_cents",
        "breakdown_cents",
        "splits_cents",
        "split_cents",
        "per_participant_cents",
        "shares",
        "breakdown",
    )
    for key in preferred_keys:
        candidate = payload.get(key)
        if (
            isinstance(candidate, dict)
            and set(candidate.keys()) == participants
            and all(isinstance(v, int) and not isinstance(v, bool) for v in candidate.values())
        ):
            return candidate
    for value in payload.values():
        if (
            isinstance(value, dict)
            and set(value.keys()) == participants
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value.values())
        ):
            return value
    raise AssertionError(
        f"Could not find per-participant integer cents map for {participants} in payload: {payload}"
    )


def _extract_expense_id(payload: dict[str, Any]) -> str:
    """Extract the created expense identifier from a tool response."""
    for key in ("expense_id", "entry_id", "id"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    nested = payload.get("expense")
    if isinstance(nested, dict):
        for key in ("expense_id", "id"):
            val = nested.get(key)
            if isinstance(val, str) and val:
                return val
    raise AssertionError(f"Could not find non-empty expense_id in payload: {payload}")


def _extract_total_spend_cents(summary: dict[str, Any]) -> int:
    """Extract total trip spend in integer cents from get_trip_spending_summary output."""
    for key in (
        "total_spend_cents",
        "total_spent_cents",
        "total_cents",
        "total_amount_cents",
        "total_base_cents",
    ):
        val = summary.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    for key in ("total_spend", "total_spent", "total_amount", "total"):
        val = summary.get(key)
        if isinstance(val, (int, float, Decimal, str)):
            return int((Decimal(str(val)) * 100).quantize(Decimal("1")))
    raise AssertionError(f"Could not find total spend field in summary: {summary}")


# Governing: REQ-0001
def test_all_eight_tools_expose_contracted_signatures_and_google_docstrings() -> None:
    """Verify all 8 domain tools exist with exact Section 4 signatures and Google docstrings."""
    from tripsplit_agent import tools

    expected_params: dict[str, list[str]] = {
        "create_travel_trip": [
            "trip_id",
            "title",
            "participants",
            "base_currency",
            "budget_amount",
        ],
        "record_shared_trip_expense": [
            "trip_id",
            "description",
            "amount",
            "currency",
            "paid_by",
            "category",
            "split_among",
            "split_percentages",
            "tool_context",
        ],
        "itemize_restaurant_receipt": [
            "trip_id",
            "merchant",
            "paid_by",
            "currency",
            "items",
            "tax_percent",
            "tip_percent",
        ],
        "convert_trip_currency_amount": [
            "amount",
            "from_currency",
            "to_currency",
        ],
        "get_trip_spending_summary": ["trip_id"],
        "compute_minimum_settlement_transfers": ["trip_id"],
        "execute_settlement_payout": [
            "trip_id",
            "from_participant",
            "to_participant",
            "amount",
            "currency",
            "tool_context",
        ],
        "delete_trip_expense_entry": [
            "trip_id",
            "expense_id",
            "tool_context",
        ],
    }

    for func_name, params in expected_params.items():
        fn = getattr(tools, func_name, None)
        assert callable(fn), f"Missing required tool function: {func_name}"
        sig_params = list(inspect.signature(fn).parameters.keys())
        assert sig_params == params, f"{func_name} params {sig_params} != expected {params}"

        doc = inspect.getdoc(fn)
        assert doc, f"{func_name} must define a docstring"
        assert "Args:" in doc, f"{func_name} docstring must include Google-style 'Args:' section"
        assert "Returns:" in doc, f"{func_name} docstring must include Google-style 'Returns:' section"
        for param in params:
            if param != "tool_context":
                assert param in doc, f"{func_name} docstring must describe parameter '{param}'"


# Governing: REQ-0001
def test_core_pydantic_schemas_enforce_strict_constraints() -> None:
    """Verify Section 4 Pydantic v2 models validate contracts and reject invalid values."""
    from tripsplit_agent.schemas import (
        ReceiptLineItem,
        SettlementPlanOutput,
        SettlementTransfer,
        ToolErrorResponse,
    )

    err = ToolErrorResponse(
        error_code="INVALID_CURRENCY",
        message="Unsupported currency FAKE",
        recovery_hint="Use ISO code USD, EUR, JPY, or GBP.",
    )
    assert err.status == "error"
    assert err.valid_options == []
    assert json.loads(err.model_dump_json())["error_code"] == "INVALID_CURRENCY"

    item = ReceiptLineItem(
        description="Tonkotsu Ramen",
        amount=Decimal("24.50"),
        shared_by=["Alex", "Maya"],
    )
    assert item.amount == Decimal("24.50")

    with pytest.raises(ValidationError):
        ReceiptLineItem(description="", amount=Decimal("10.00"), shared_by=["Alex"])
    with pytest.raises(ValidationError):
        ReceiptLineItem(description="x" * 121, amount=Decimal("10.00"), shared_by=["Alex"])
    with pytest.raises(ValidationError):
        ReceiptLineItem(description="Soda", amount=Decimal("0"), shared_by=["Alex"])
    with pytest.raises(ValidationError):
        ReceiptLineItem(description="Soda", amount=Decimal("-5.00"), shared_by=["Alex"])
    with pytest.raises(ValidationError):
        ReceiptLineItem(description="Soda", amount=Decimal("5.00"), shared_by=[])

    transfer = SettlementTransfer(
        from_participant="Sam",
        to_participant="Alex",
        amount_cents=4500,
        currency="USD",
    )
    assert transfer.amount_cents == 4500
    with pytest.raises(ValidationError):
        SettlementTransfer(
            from_participant="Sam",
            to_participant="Alex",
            amount_cents=0,
            currency="USD",
        )

    plan = SettlementPlanOutput(
        trip_id="tokyo-2026",
        base_currency="USD",
        net_balances_cents={"Alex": 4500, "Sam": -4500},
        transfers=[transfer],
        conservation_verified=True,
    )
    assert plan.status == "ok"
    assert plan.conservation_verified is True


# Governing: REQ-0001
def test_itemize_restaurant_receipt_conserves_every_cent_deterministically(
    isolated_env: Path,
) -> None:
    """REQ-0001 Scenario 1: $100 subtotal + 10% tax + 18% tip = 12800 cents, deterministic split."""
    from tripsplit_agent.schemas import SettlementPlanOutput
    from tripsplit_agent.tools import (
        compute_minimum_settlement_transfers,
        create_travel_trip,
        itemize_restaurant_receipt,
    )

    trip_res = create_travel_trip(
        trip_id="tokyo-2026",
        title="Tokyo Spring 2026",
        participants=["Alex", "Maya", "Sam"],
        base_currency="USD",
    )
    assert trip_res["status"] == "ok"
    json.dumps(trip_res)

    receipt_res = itemize_restaurant_receipt(
        trip_id="tokyo-2026",
        merchant="Ichiran Shibuya",
        paid_by="Alex",
        currency="USD",
        items=[
            {"description": "Ramen & Gyoza Platter", "amount": 60.0, "shared_by": ["Alex", "Maya", "Sam"]},
            {"description": "Matcha Desserts & Drinks", "amount": 40.0, "shared_by": ["Alex", "Maya", "Sam"]},
        ],
        tax_percent=10.0,
        tip_percent=18.0,
    )
    assert receipt_res["status"] == "ok"
    json.dumps(receipt_res)

    breakdown = _extract_participant_cents_map(receipt_res, {"Alex", "Maya", "Sam"})
    assert sum(breakdown.values()) == 12800
    # 12800 / 3 = 4266 rem 2; equal fractional remainders break alphabetically -> Alex & Maya +1 cent
    assert breakdown == {"Alex": 4267, "Maya": 4267, "Sam": 4266}

    plan_dict = compute_minimum_settlement_transfers("tokyo-2026")
    plan = SettlementPlanOutput.model_validate(plan_dict)
    assert plan.conservation_verified is True
    assert plan.net_balances_cents == {"Alex": 8533, "Maya": -4267, "Sam": -4266}
    assert sum(plan.net_balances_cents.values()) == 0


# Governing: REQ-0001
def test_largest_remainder_precedes_alphabetical_tie_breaking(
    isolated_env: Path,
) -> None:
    """Verify strictly larger fractional remainder wins extra cent even if alphabetically last."""
    from tripsplit_agent.schemas import SettlementPlanOutput
    from tripsplit_agent.tools import (
        compute_minimum_settlement_transfers,
        create_travel_trip,
        record_shared_trip_expense,
    )

    assert create_travel_trip(
        trip_id="kyoto-2026",
        title="Kyoto Day Trip",
        participants=["Alex", "Maya", "Sam"],
        base_currency="USD",
    )["status"] == "ok"

    # $1.00 = 100 cents: Alex=10.1 (rem 0.1), Maya=10.1 (rem 0.1), Sam=79.8 (rem 0.8) -> Sam gets 80 cents
    exp_res = record_shared_trip_expense(
        trip_id="kyoto-2026",
        description="Vending Machine Tea",
        amount=1.00,
        currency="USD",
        paid_by="Alex",
        split_percentages={"Alex": 10.1, "Maya": 10.1, "Sam": 79.8},
    )
    assert exp_res["status"] == "ok"

    plan = SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("kyoto-2026")
    )
    assert plan.net_balances_cents == {"Alex": 90, "Maya": -10, "Sam": -80}
    assert sum(plan.net_balances_cents.values()) == 0


# Governing: REQ-0001
def test_schema_rejects_invalid_currency_and_non_positive_amounts(
    isolated_env: Path,
) -> None:
    """REQ-0001 Scenario 2: invalid currency and amount <= 0 return ToolErrorResponse without mutating ledger."""
    from tripsplit_agent.schemas import ToolErrorResponse
    from tripsplit_agent.tools import (
        convert_trip_currency_amount,
        create_travel_trip,
        get_trip_spending_summary,
        record_shared_trip_expense,
    )

    assert create_travel_trip(
        trip_id="tokyo-2026",
        title="Tokyo Trip",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"

    bad_currency = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Souvenir",
        amount=25.0,
        currency="FAKE",
        paid_by="Alex",
    )
    err_currency = ToolErrorResponse.model_validate(bad_currency)
    assert err_currency.status == "error"
    assert err_currency.recovery_hint

    zero_amount = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Zero entry",
        amount=0.0,
        currency="USD",
        paid_by="Alex",
    )
    assert ToolErrorResponse.model_validate(zero_amount).status == "error"

    negative_amount = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Negative entry",
        amount=-12.50,
        currency="USD",
        paid_by="Alex",
    )
    assert ToolErrorResponse.model_validate(negative_amount).status == "error"

    # Ledger must remain untouched after rejected requests
    summary = get_trip_spending_summary("tokyo-2026")
    assert summary["status"] == "ok"
    assert _extract_total_spend_cents(summary) == 0

    # Currency conversion happy path & rejection
    fx_ok = convert_trip_currency_amount(100.0, "EUR", "USD")
    assert fx_ok["status"] == "ok"
    json.dumps(fx_ok)
    converted_val = (
        fx_ok.get("converted_amount")
        or fx_ok.get("result_amount")
        or fx_ok.get("amount_converted")
    )
    if converted_val is not None:
        assert Decimal(str(converted_val)).quantize(Decimal("0.01")) == Decimal("110.00")
    else:
        assert fx_ok.get("converted_amount_cents") == 11000

    fx_bad = convert_trip_currency_amount(100.0, "FAKE", "USD")
    assert ToolErrorResponse.model_validate(fx_bad).status == "error"


# Governing: REQ-0002
def test_unknown_participant_triggers_guided_recovery(isolated_env: Path) -> None:
    """REQ-0002 Scenario 1: unknown paid_by returns UNKNOWN_PARTICIPANT and valid_options."""
    from tripsplit_agent.schemas import ToolErrorResponse
    from tripsplit_agent.tools import create_travel_trip, record_shared_trip_expense

    assert create_travel_trip(
        trip_id="tokyo-2026",
        title="Tokyo Trip",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"

    res = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Airport Train",
        amount=30.0,
        currency="USD",
        paid_by="Jordan",
    )
    err = ToolErrorResponse.model_validate(res)
    assert err.status == "error"
    assert err.error_code == "UNKNOWN_PARTICIPANT"
    assert err.recovery_hint
    assert err.valid_options == ["Alex", "Maya"]


# Governing: REQ-0002
def test_mismatched_custom_split_percentages_returns_exact_delta(
    isolated_env: Path,
) -> None:
    """REQ-0002 Scenario 2: 60% + 30% split returns INVALID_SPLIT_TOTAL with exact 10.0% discrepancy."""
    from tripsplit_agent.schemas import ToolErrorResponse
    from tripsplit_agent.tools import create_travel_trip, record_shared_trip_expense

    assert create_travel_trip(
        trip_id="tokyo-2026",
        title="Tokyo Trip",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"

    res = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Hotel Deposit",
        amount=200.0,
        currency="USD",
        paid_by="Alex",
        split_percentages={"Alex": 60.0, "Maya": 30.0},
    )
    err = ToolErrorResponse.model_validate(res)
    assert err.status == "error"
    assert err.error_code == "INVALID_SPLIT_TOTAL"
    assert "10.0%" in err.recovery_hint or "10.0" in err.recovery_hint


# Governing: REQ-0003
def test_trip_ledger_survives_store_reinitialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-0003 Scenario 1: persisted SQLite trip & expense survive re-opening TripLedgerStore."""
    from tripsplit_agent.storage import TripLedgerStore
    from tripsplit_agent.tools import (
        create_travel_trip,
        get_trip_spending_summary,
        record_shared_trip_expense,
    )

    monkeypatch.delenv("DATABASE_URL", raising=False)
    primary_db = tmp_path / "primary_ledger.db"
    other_db = tmp_path / "empty_other.db"
    primary_url = f"sqlite:///{primary_db}"
    other_url = f"sqlite:///{other_db}"

    monkeypatch.setenv("TRIPSPLIT_LEDGER_DB_URL", primary_url)
    assert create_travel_trip(
        trip_id="osaka-2026",
        title="Osaka Food Tour",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"
    assert record_shared_trip_expense(
        trip_id="osaka-2026",
        description="Takoyaki & Okonomiyaki",
        amount=85.50,
        currency="USD",
        paid_by="Alex",
    )["status"] == "ok"

    assert primary_db.exists()
    with sqlite3.connect(primary_db) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        assert len(tables) > 0, "TripLedgerStore must persist SQLAlchemy tables to SQLite"

    # Re-open a brand-new TripLedgerStore against the same ledger_db_url
    reopened_store = TripLedgerStore(primary_url)
    assert reopened_store is not None

    # Switch to an unrelated empty DB to prove tools are not reading from an in-memory dict
    monkeypatch.setenv("TRIPSPLIT_LEDGER_DB_URL", other_url)
    missing = get_trip_spending_summary("osaka-2026")
    assert missing["status"] == "error"

    # Point back to primary SQLite DB and verify exact persisted state
    monkeypatch.setenv("TRIPSPLIT_LEDGER_DB_URL", primary_url)
    summary = get_trip_spending_summary("osaka-2026")
    assert summary["status"] == "ok"
    assert summary["trip_id"] == "osaka-2026"
    assert set(summary["participants"]) == {"Alex", "Maya"}
    assert _extract_total_spend_cents(summary) == 8550


# Governing: REQ-0003
def test_session_and_memory_factories_select_hybrid_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REQ-0003 Scenario 2: local SQLite, partial cloud fallback, and full cloud Postgres + Memory Bank."""
    from tripsplit_agent.config import TripSplitSettings
    from tripsplit_agent import storage
    from tripsplit_agent.storage import create_memory_service, create_session_service

    # 1. Local default settings
    for var in (
        "DATABASE_URL",
        "GCP_PROJECT_ID",
        "AGENT_ENGINE_ID",
        "TRIPSPLIT_SESSION_DB_URL",
        "TRIPSPLIT_LEDGER_DB_URL",
        "TRIPSPLIT_FAST_MODEL",
        "TRIPSPLIT_REASONING_MODEL",
        "TRIPSPLIT_HIGH_VALUE_THRESHOLD_USD",
    ):
        monkeypatch.delenv(var, raising=False)

    local_settings = TripSplitSettings.from_env()
    assert local_settings.fast_model == "gemini-3.8-flash"
    assert local_settings.reasoning_model == "gemini-4-neon"
    assert local_settings.high_value_threshold_usd == Decimal("500.00")
    assert local_settings.session_db_url == "sqlite+aiosqlite:///./tripsplit_sessions.db"
    assert local_settings.ledger_db_url == "sqlite:///./tripsplit_ledger.db"

    local_isolated = local_settings.model_copy(
        update={"session_db_url": f"sqlite+aiosqlite:///{tmp_path / 'local_sessions.db'}"}
    )
    local_session_svc = create_session_service(local_isolated)
    assert isinstance(local_session_svc, DatabaseSessionService)
    local_memory_svc = create_memory_service(local_isolated)
    assert isinstance(local_memory_svc, InMemoryMemoryService)

    # 2. Partial cloud settings (project set, agent_engine_id missing) -> safe fallback
    monkeypatch.setenv("GCP_PROJECT_ID", "demo-proj")
    monkeypatch.delenv("AGENT_ENGINE_ID", raising=False)
    partial_settings = TripSplitSettings.from_env()
    assert partial_settings.gcp_project_id == "demo-proj"
    assert partial_settings.agent_engine_id is None
    assert isinstance(create_memory_service(partial_settings), InMemoryMemoryService)

    # 3. Full cloud settings -> PostgreSQL for sessions + ledger, VertexAiMemoryBankService
    pg_url = "postgresql://tripsplit:placeholder@127.0.0.1:5432/tripsplit"
    monkeypatch.setenv("DATABASE_URL", pg_url)
    monkeypatch.setenv("GCP_PROJECT_ID", "demo-proj")
    monkeypatch.setenv("AGENT_ENGINE_ID", "1234567890")
    cloud_settings = TripSplitSettings.from_env()
    assert cloud_settings.ledger_db_url.startswith("postgresql")
    assert "127.0.0.1:5432/tripsplit" in cloud_settings.ledger_db_url
    assert cloud_settings.session_db_url.startswith("postgresql")
    assert "127.0.0.1:5432/tripsplit" in cloud_settings.session_db_url

    captured_session_urls: list[str] = []

    class _StubDatabaseSessionService:
        def __init__(self, db_url: str, **kwargs: Any) -> None:
            captured_session_urls.append(db_url)
            self.db_url = db_url

    monkeypatch.setattr(storage, "DatabaseSessionService", _StubDatabaseSessionService)
    cloud_session_svc = create_session_service(cloud_settings)
    assert isinstance(cloud_session_svc, _StubDatabaseSessionService)
    assert captured_session_urls and captured_session_urls[0].startswith("postgresql")

    captured_memory_kwargs: list[dict[str, Any]] = []

    class _StubVertexAiMemoryBankService(VertexAiMemoryBankService):
        def __init__(
            self,
            project: str | None = None,
            location: str | None = None,
            agent_engine_id: str | None = None,
            **kwargs: Any,
        ) -> None:
            captured_memory_kwargs.append(
                {
                    "project": project,
                    "location": location,
                    "agent_engine_id": agent_engine_id,
                    **kwargs,
                }
            )

    monkeypatch.setattr(storage, "VertexAiMemoryBankService", _StubVertexAiMemoryBankService)
    cloud_memory_svc = create_memory_service(cloud_settings)
    assert isinstance(cloud_memory_svc, VertexAiMemoryBankService)
    assert captured_memory_kwargs == [
        {
            "project": "demo-proj",
            "location": "us-central1",
            "agent_engine_id": "1234567890",
        }
    ]


# Governing: REQ-0007
def test_settlement_payout_and_expense_deletion_fail_closed_without_confirmation(
    isolated_env: Path,
) -> None:
    """REQ-0007 Scenario 1: payout and deletion fail closed unless confirmed=True."""
    from tripsplit_agent.schemas import SettlementPlanOutput, ToolErrorResponse
    from tripsplit_agent.tools import (
        compute_minimum_settlement_transfers,
        create_travel_trip,
        delete_trip_expense_entry,
        execute_settlement_payout,
        record_shared_trip_expense,
    )

    assert create_travel_trip(
        trip_id="tokyo-2026",
        title="Tokyo Trip",
        participants=["Alex", "Sam"],
        base_currency="USD",
    )["status"] == "ok"

    # Alex pays $90 split equally -> Sam owes Alex $45 (4500 cents)
    exp1 = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Shinkansen Tickets",
        amount=90.0,
        currency="USD",
        paid_by="Alex",
    )
    assert exp1["status"] == "ok"

    # 1a. execute_settlement_payout with tool_context=None -> CONFIRMATION_CONTEXT_REQUIRED
    payout_no_ctx = execute_settlement_payout(
        trip_id="tokyo-2026",
        from_participant="Sam",
        to_participant="Alex",
        amount=45.0,
        currency="USD",
        tool_context=None,
    )
    err_no_ctx = ToolErrorResponse.model_validate(payout_no_ctx)
    assert err_no_ctx.error_code == "CONFIRMATION_CONTEXT_REQUIRED"
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 4500, "Sam": -4500}

    # 1b. execute_settlement_payout with tool_confirmation=None -> request_confirmation & pending
    pending_ctx = FakeToolContext(tool_confirmation=None)
    payout_pending = execute_settlement_payout(
        trip_id="tokyo-2026",
        from_participant="Sam",
        to_participant="Alex",
        amount=45.0,
        currency="USD",
        tool_context=pending_ctx,  # type: ignore[arg-type]
    )
    assert payout_pending["status"] == "pending_confirmation"
    assert len(pending_ctx.confirmation_requests) == 1
    assert pending_ctx.confirmation_requests[0]["hint"]
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 4500, "Sam": -4500}

    # 1c. execute_settlement_payout with confirmed=False -> cancelled, no mutation
    rejected_ctx = FakeToolContext(
        tool_confirmation=ToolConfirmation(confirmed=False, hint="confirm payout")
    )
    payout_cancelled = execute_settlement_payout(
        trip_id="tokyo-2026",
        from_participant="Sam",
        to_participant="Alex",
        amount=45.0,
        currency="USD",
        tool_context=rejected_ctx,  # type: ignore[arg-type]
    )
    assert payout_cancelled["status"] == "cancelled"
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 4500, "Sam": -4500}

    # 1d. execute_settlement_payout with confirmed=True -> commits and settles trip
    approved_ctx = FakeToolContext(
        tool_confirmation=ToolConfirmation(confirmed=True, hint="confirm payout")
    )
    payout_ok = execute_settlement_payout(
        trip_id="tokyo-2026",
        from_participant="Sam",
        to_participant="Alex",
        amount=45.0,
        currency="USD",
        tool_context=approved_ctx,  # type: ignore[arg-type]
    )
    assert payout_ok["status"] == "ok"
    settled_plan = SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    )
    assert settled_plan.net_balances_cents == {"Alex": 0, "Sam": 0}
    assert settled_plan.transfers == []

    # 2. delete_trip_expense_entry gating on a newly logged expense
    exp2 = record_shared_trip_expense(
        trip_id="tokyo-2026",
        description="Museum Passes",
        amount=60.0,
        currency="USD",
        paid_by="Alex",
    )
    assert exp2["status"] == "ok"
    expense_id = _extract_expense_id(exp2)

    del_no_ctx = delete_trip_expense_entry("tokyo-2026", expense_id, tool_context=None)
    assert ToolErrorResponse.model_validate(del_no_ctx).error_code == "CONFIRMATION_CONTEXT_REQUIRED"
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 3000, "Sam": -3000}

    del_pending_ctx = FakeToolContext(tool_confirmation=None)
    del_pending = delete_trip_expense_entry(
        "tokyo-2026",
        expense_id,
        tool_context=del_pending_ctx,  # type: ignore[arg-type]
    )
    assert del_pending["status"] == "pending_confirmation"
    assert len(del_pending_ctx.confirmation_requests) == 1
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 3000, "Sam": -3000}

    del_cancelled = delete_trip_expense_entry(
        "tokyo-2026",
        expense_id,
        tool_context=FakeToolContext(
            tool_confirmation=ToolConfirmation(confirmed=False, hint="confirm delete")
        ),  # type: ignore[arg-type]
    )
    assert del_cancelled["status"] == "cancelled"
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 3000, "Sam": -3000}

    del_ok = delete_trip_expense_entry(
        "tokyo-2026",
        expense_id,
        tool_context=FakeToolContext(
            tool_confirmation=ToolConfirmation(confirmed=True, hint="confirm delete")
        ),  # type: ignore[arg-type]
    )
    assert del_ok["status"] == "ok"
    assert SettlementPlanOutput.model_validate(
        compute_minimum_settlement_transfers("tokyo-2026")
    ).net_balances_cents == {"Alex": 0, "Sam": 0}


# Governing: REQ-0007
def test_conditional_confirmation_predicate_boundary_and_fx_gating(
    isolated_env: Path,
) -> None:
    """REQ-0007 Scenario 2: threshold > $500.00 USD (exact $500.00 allowed; EUR converted at 1.10)."""
    from tripsplit_agent.schemas import ToolErrorResponse
    from tripsplit_agent.tools import (
        create_travel_trip,
        get_trip_spending_summary,
        record_shared_trip_expense,
        requires_high_value_confirmation,
    )

    assert requires_high_value_confirmation(500.00, "USD") is False
    assert requires_high_value_confirmation(500.01, "USD") is True
    assert requires_high_value_confirmation(400.00, "EUR") is False
    assert requires_high_value_confirmation(500.00, "EUR") is True

    assert create_travel_trip(
        trip_id="paris-2026",
        title="Paris Trip",
        participants=["Alex", "Maya"],
        base_currency="USD",
    )["status"] == "ok"

    # Exact $500.00 USD does NOT require confirmation
    exact_res = record_shared_trip_expense(
        trip_id="paris-2026",
        description="Boutique Hotel Night 1",
        amount=500.00,
        currency="USD",
        paid_by="Alex",
        tool_context=None,
    )
    assert exact_res["status"] == "ok"
    assert _extract_total_spend_cents(get_trip_spending_summary("paris-2026")) == 50000

    # $500.01 USD fails closed when tool_context is None
    over_no_ctx = record_shared_trip_expense(
        trip_id="paris-2026",
        description="Boutique Hotel Night 2",
        amount=500.01,
        currency="USD",
        paid_by="Alex",
        tool_context=None,
    )
    assert ToolErrorResponse.model_validate(over_no_ctx).error_code == "CONFIRMATION_CONTEXT_REQUIRED"
    assert _extract_total_spend_cents(get_trip_spending_summary("paris-2026")) == 50000

    # EUR 500.00 ($550.00 USD) triggers confirmation when pending/rejected, succeeds when confirmed
    pending_ctx = FakeToolContext(tool_confirmation=None)
    eur_pending = record_shared_trip_expense(
        trip_id="paris-2026",
        description="Seine Yacht Dinner",
        amount=500.00,
        currency="EUR",
        paid_by="Maya",
        tool_context=pending_ctx,  # type: ignore[arg-type]
    )
    assert eur_pending["status"] == "pending_confirmation"
    assert len(pending_ctx.confirmation_requests) == 1
    assert _extract_total_spend_cents(get_trip_spending_summary("paris-2026")) == 50000

    eur_cancelled = record_shared_trip_expense(
        trip_id="paris-2026",
        description="Seine Yacht Dinner",
        amount=500.00,
        currency="EUR",
        paid_by="Maya",
        tool_context=FakeToolContext(
            tool_confirmation=ToolConfirmation(confirmed=False, hint="confirm expense")
        ),  # type: ignore[arg-type]
    )
    assert eur_cancelled["status"] == "cancelled"
    assert _extract_total_spend_cents(get_trip_spending_summary("paris-2026")) == 50000

    eur_confirmed = record_shared_trip_expense(
        trip_id="paris-2026",
        description="Seine Yacht Dinner",
        amount=500.00,
        currency="EUR",
        paid_by="Maya",
        tool_context=FakeToolContext(
            tool_confirmation=ToolConfirmation(confirmed=True, hint="confirm expense")
        ),  # type: ignore[arg-type]
    )
    assert eur_confirmed["status"] == "ok"
    assert _extract_total_spend_cents(get_trip_spending_summary("paris-2026")) == 105000
