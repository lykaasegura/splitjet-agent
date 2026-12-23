"""Strict Pydantic v2 data and tool interface contracts for TripSplit.

# Governing: REQ-0001
# Governing: REQ-0002
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tripsplit_agent.config import DEFAULT_FX_RATES_TO_USD

SUPPORTED_CURRENCIES: tuple[str, ...] = tuple(sorted(DEFAULT_FX_RATES_TO_USD.keys()))


def _normalize_currency(value: str) -> str:
    """Normalize and validate an ISO currency code against supported FX rates."""
    code = value.strip().upper()
    if code not in DEFAULT_FX_RATES_TO_USD:
        raise ValueError(
            f"Unsupported currency '{value}'. Supported currencies: {', '.join(SUPPORTED_CURRENCIES)}."
        )
    return code


# Governing: REQ-0002
class ToolErrorResponse(BaseModel):
    """Structured error envelope enabling LLM self-recovery without unhandled exceptions."""

    status: Literal["error"] = "error"
    error_code: str
    message: str
    recovery_hint: str
    valid_options: list[str] = Field(default_factory=list)


# Governing: REQ-0001
class ReceiptLineItem(BaseModel):
    """Single itemized line on a restaurant receipt assigned to one or more participants."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1, max_length=120)
    amount: Decimal = Field(gt=0)
    shared_by: list[str] = Field(min_length=1)

    @field_validator("description")
    @classmethod
    def _strip_description(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Line item description cannot be blank.")
        return stripped

    @field_validator("shared_by")
    @classmethod
    def _validate_shared_by(cls, value: list[str]) -> list[str]:
        cleaned = [p.strip() for p in value if p and p.strip()]
        if not cleaned:
            raise ValueError("shared_by must contain at least one participant.")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("shared_by must not contain duplicate participants.")
        return cleaned


# Governing: REQ-0001
class SettlementTransfer(BaseModel):
    """Single directed reimbursement transfer between two trip participants."""

    from_participant: str
    to_participant: str
    amount_cents: int = Field(gt=0)
    currency: str


# Governing: REQ-0001
class SettlementPlanOutput(BaseModel):
    """Verified minimum-transfer settlement output conserving exact zero-sum balances."""

    status: Literal["ok"] = "ok"
    trip_id: str
    base_currency: str
    net_balances_cents: dict[str, int]
    transfers: list[SettlementTransfer]
    conservation_verified: bool


# Governing: REQ-0001
class CreateTripInput(BaseModel):
    """Validated input schema for creating a shared travel trip."""

    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    participants: list[str] = Field(min_length=1)
    base_currency: str = "USD"
    budget_amount: Decimal | None = Field(default=None, gt=0)

    @field_validator("trip_id", "title")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("participants")
    @classmethod
    def _validate_participants(cls, value: list[str]) -> list[str]:
        cleaned = [p.strip() for p in value if p and p.strip()]
        if not cleaned:
            raise ValueError("At least one participant is required.")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Participant names must be unique.")
        return cleaned

    @field_validator("base_currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_currency(value)


# Governing: REQ-0001
class CreateTripOutput(BaseModel):
    """Output payload returned after creating a travel trip."""

    status: Literal["ok"] = "ok"
    trip_id: str
    title: str
    participants: list[str]
    base_currency: str
    budget_cents: int | None = None


# Governing: REQ-0001
class RecordExpenseInput(BaseModel):
    """Validated input schema for logging a shared trip expense."""

    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=200)
    amount: Decimal = Field(gt=0)
    currency: str
    paid_by: str = Field(min_length=1)
    category: str = Field(default="general", min_length=1, max_length=64)
    split_among: list[str] | None = None
    split_percentages: dict[str, Decimal] | None = None

    @field_validator("trip_id", "description", "paid_by", "category")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_currency(value)


# Governing: REQ-0001
class RecordExpenseOutput(BaseModel):
    """Output payload returned after persisting a shared trip expense."""

    status: Literal["ok"] = "ok"
    expense_id: str
    trip_id: str
    description: str
    category: str
    paid_by: str
    original_currency: str
    original_amount_cents: int
    base_currency: str
    base_amount_cents: int
    participant_shares_cents: dict[str, int]


# Governing: REQ-0001
class ItemizeReceiptInput(BaseModel):
    """Validated input schema for itemizing a restaurant receipt with tax and tip."""

    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(min_length=1, max_length=100)
    merchant: str = Field(min_length=1, max_length=120)
    paid_by: str = Field(min_length=1)
    currency: str
    items: list[ReceiptLineItem] = Field(min_length=1)
    tax_percent: Decimal = Field(default=Decimal("0"), ge=0, le=50)
    tip_percent: Decimal = Field(default=Decimal("0"), ge=0, le=100)

    @field_validator("trip_id", "merchant", "paid_by")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_currency(value)


# Governing: REQ-0001
class ItemizeReceiptOutput(BaseModel):
    """Output payload for a deterministically itemized restaurant receipt."""

    status: Literal["ok"] = "ok"
    expense_id: str
    trip_id: str
    merchant: str
    paid_by: str
    original_currency: str
    base_currency: str
    subtotal_cents: int
    tax_cents: int
    tip_cents: int
    total_cents: int
    participant_shares_cents: dict[str, int]


# Governing: REQ-0001
class ConvertCurrencyInput(BaseModel):
    """Validated input schema for deterministic currency conversion."""

    model_config = ConfigDict(extra="forbid")

    amount: Decimal = Field(gt=0)
    from_currency: str
    to_currency: str

    @field_validator("from_currency", "to_currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_currency(value)


# Governing: REQ-0001
class ConvertCurrencyOutput(BaseModel):
    """Output payload for currency conversion using deterministic FX rates."""

    status: Literal["ok"] = "ok"
    original_amount: float
    from_currency: str
    to_currency: str
    exchange_rate: float
    converted_amount: float
    converted_amount_cents: int


# Governing: REQ-0001
class TripSpendingSummaryOutput(BaseModel):
    """Read-only spending summary for a travel trip."""

    status: Literal["ok"] = "ok"
    trip_id: str
    title: str
    base_currency: str
    participants: list[str]
    total_spend_cents: int
    budget_cents: int | None = None
    remaining_budget_cents: int | None = None
    expense_count: int
    payout_count: int
    net_balances_cents: dict[str, int]
    expenses: list[dict[str, Any]]


# Governing: REQ-0001
class ExecutePayoutInput(BaseModel):
    """Validated input schema for recording a settlement payout."""

    model_config = ConfigDict(extra="forbid")

    trip_id: str = Field(min_length=1, max_length=100)
    from_participant: str = Field(min_length=1)
    to_participant: str = Field(min_length=1)
    amount: Decimal = Field(gt=0)
    currency: str

    @field_validator("trip_id", "from_participant", "to_participant")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _normalize_currency(value)


# Governing: REQ-0001
class ExecutePayoutOutput(BaseModel):
    """Output payload returned after recording a confirmed settlement payout."""

    status: Literal["ok"] = "ok"
    payout_id: str
    trip_id: str
    from_participant: str
    to_participant: str
    original_currency: str
    original_amount_cents: int
    base_currency: str
    base_amount_cents: int


# Governing: REQ-0001
class DeleteExpenseOutput(BaseModel):
    """Output payload returned after deleting a confirmed expense entry."""

    status: Literal["ok"] = "ok"
    trip_id: str
    expense_id: str
    deleted: bool = True
