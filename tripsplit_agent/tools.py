"""Domain tools, deterministic cent-exact math, settlement optimization, and HITL gates.

# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0006
# Governing: REQ-0007
# Governing: REQ-0009
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from fractions import Fraction
from typing import Any

from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from tripsplit_agent.config import DEFAULT_FX_RATES_TO_USD, TripSplitSettings
from tripsplit_agent.observability import get_logger, get_tracer
from tripsplit_agent.schemas import (
    ConvertCurrencyInput,
    ConvertCurrencyOutput,
    CreateTripInput,
    CreateTripOutput,
    DeleteExpenseOutput,
    ExecutePayoutInput,
    ExecutePayoutOutput,
    ItemizeReceiptInput,
    ItemizeReceiptOutput,
    RecordExpenseInput,
    RecordExpenseOutput,
    SUPPORTED_CURRENCIES,
    SettlementPlanOutput,
    SettlementTransfer,
    ToolErrorResponse,
    TripSpendingSummaryOutput,
)
from tripsplit_agent.storage import ExpenseData, PayoutData, TripData, TripLedgerStore


def _get_store() -> TripLedgerStore:
    """Resolve the active TripLedgerStore from current environment settings."""
    settings = TripSplitSettings.from_env()
    return TripLedgerStore(settings.ledger_db_url)


def _error_dict(
    *,
    error_code: str,
    message: str,
    recovery_hint: str,
    valid_options: list[str] | None = None,
) -> dict[str, Any]:
    """Serialize a structured ToolErrorResponse for LLM self-recovery."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_hint=recovery_hint,
        valid_options=list(valid_options or []),
    ).model_dump(mode="json")


def _validation_error_to_response(exc: ValidationError) -> dict[str, Any]:
    """Convert a Pydantic ValidationError into a guided ToolErrorResponse."""
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(part) for part in first.get("loc", ()))
    msg = str(first.get("msg", str(exc)))

    if "currency" in loc or "Unsupported currency" in msg:
        return _error_dict(
            error_code="INVALID_CURRENCY",
            message=msg,
            recovery_hint=(
                f"Provide one of the supported ISO currency codes: {', '.join(SUPPORTED_CURRENCIES)}."
            ),
            valid_options=list(SUPPORTED_CURRENCIES),
        )
    if "amount" in loc:
        return _error_dict(
            error_code="INVALID_AMOUNT",
            message=f"Invalid amount ({loc}): {msg}",
            recovery_hint="Provide a strictly positive numeric amount greater than 0.",
        )
    if "tax_percent" in loc or "tip_percent" in loc:
        return _error_dict(
            error_code="INVALID_RATE",
            message=f"Invalid rate ({loc}): {msg}",
            recovery_hint="Provide tax_percent in [0, 50] and tip_percent in [0, 100].",
        )
    return _error_dict(
        error_code="VALIDATION_ERROR",
        message=f"Input validation failed at '{loc or 'input'}': {msg}",
        recovery_hint="Fix the highlighted input field and retry the tool call.",
    )


def _convert_decimal(amount: Decimal, from_currency: str, to_currency: str) -> Decimal:
    """Convert a Decimal monetary value using deterministic FX rates."""
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src == dst:
        return amount
    usd_amount = amount * DEFAULT_FX_RATES_TO_USD[src]
    return usd_amount / DEFAULT_FX_RATES_TO_USD[dst]


def _to_cents(amount: Decimal) -> int:
    """Quantize a Decimal amount to integer minor units using ROUND_HALF_UP."""
    return int((amount * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _allocate_cents_by_weights(
    total_cents: int,
    weights: dict[str, Fraction],
) -> dict[str, int]:
    """Allocate integer cents deterministically via largest remainder + alphabetical tie-break."""
    total_weight = sum(weights.values(), Fraction(0))
    if total_weight <= 0:
        raise ValueError("Total split weight must be strictly positive.")

    floors: dict[str, int] = {}
    remainders: dict[str, Fraction] = {}
    for participant, weight in weights.items():
        exact = Fraction(total_cents) * weight / total_weight
        floor_val = exact.numerator // exact.denominator
        floors[participant] = floor_val
        remainders[participant] = exact - floor_val

    remaining_cents = total_cents - sum(floors.values())
    ordered = sorted(
        weights.keys(),
        key=lambda name: (-remainders[name], name),
    )
    for participant in ordered[:remaining_cents]:
        floors[participant] += 1

    return {participant: floors[participant] for participant in sorted(floors.keys())}


def _compute_net_balances(
    trip: TripData,
    expenses: list[ExpenseData],
    payouts: list[PayoutData],
) -> dict[str, int]:
    """Compute exact integer cent net balances across all trip participants."""
    balances: dict[str, int] = {participant: 0 for participant in trip.participants}
    for expense in expenses:
        balances[expense.paid_by] = balances.get(expense.paid_by, 0) + expense.base_amount_cents
        for participant, share_cents in expense.participant_shares_cents.items():
            balances[participant] = balances.get(participant, 0) - share_cents
    for payout in payouts:
        balances[payout.from_participant] = (
            balances.get(payout.from_participant, 0) + payout.base_amount_cents
        )
        balances[payout.to_participant] = (
            balances.get(payout.to_participant, 0) - payout.base_amount_cents
        )
    return balances


# Governing: REQ-0007
def requires_high_value_confirmation(
    amount: float,
    currency: str = "USD",
    **kwargs: Any,
) -> bool:
    """Return True when an expense strictly exceeds the configured USD confirmation threshold."""
    del kwargs
    try:
        dec_amount = Decimal(str(amount))
    except (InvalidOperation, ValueError, TypeError):
        return False
    if dec_amount <= 0:
        return False

    code = str(currency).strip().upper()
    if code not in DEFAULT_FX_RATES_TO_USD:
        return False

    threshold = TripSplitSettings.from_env().high_value_threshold_usd
    converted_usd = _convert_decimal(dec_amount, code, "USD")
    return converted_usd > threshold


# Governing: REQ-0007
def _enforce_hitl_confirmation(
    tool_context: ToolContext | None,
    *,
    action_name: str,
    hint: str,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Fail-closed HITL confirmation gate returning a halt dict unless confirmed is True."""
    if tool_context is None:
        return _error_dict(
            error_code="CONFIRMATION_CONTEXT_REQUIRED",
            message=(
                f"Explicit human confirmation context is required before executing '{action_name}'."
            ),
            recovery_hint=(
                "Invoke this mutation through an ADK session with ToolContext confirmation enabled."
            ),
        )

    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        tool_context.request_confirmation(hint=hint, payload=payload)
        return {
            "status": "pending_confirmation",
            "message": f"Awaiting explicit human confirmation before executing '{action_name}'.",
            "confirmation_hint": hint,
            "payload": payload,
        }

    if not confirmation.confirmed:
        return {
            "status": "cancelled",
            "message": f"Action '{action_name}' was cancelled by the user. Ledger was not modified.",
        }

    return None


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0009
def create_travel_trip(
    trip_id: str,
    title: str,
    participants: list[str],
    base_currency: str = "USD",
    budget_amount: float | None = None,
) -> dict[str, Any]:
    """Create a new shared travel trip in the persistent TripSplit ledger.

    Args:
        trip_id: Unique short slug identifying the trip (for example, "tokyo-2026").
        title: Human-readable title for the group trip.
        participants: Non-empty list of unique participant names sharing expenses.
        base_currency: Three-letter ISO currency code used for balances and settlements.
        budget_amount: Optional positive group spending budget in base_currency.

    Returns:
        A JSON-serializable dict with status="ok" and trip metadata, or a
        ToolErrorResponse dict when validation fails or trip_id already exists.
    """
    with get_tracer().start_as_current_span("tripsplit.tool.create_travel_trip") as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "create_travel_trip")
        try:
            validated = CreateTripInput(
                trip_id=trip_id,
                title=title,
                participants=participants,
                base_currency=base_currency,
                budget_amount=(
                    Decimal(str(budget_amount)) if budget_amount is not None else None
                ),
            )
            budget_cents = (
                _to_cents(validated.budget_amount)
                if validated.budget_amount is not None
                else None
            )
            store = _get_store()
            if store.get_trip(validated.trip_id) is not None:
                return _error_dict(
                    error_code="TRIP_ALREADY_EXISTS",
                    message=f"Trip '{validated.trip_id}' already exists.",
                    recovery_hint="Choose a new unique trip_id or log expenses to the existing trip.",
                    valid_options=store.list_trip_ids(),
                )
            created = store.create_trip(
                trip_id=validated.trip_id,
                title=validated.title,
                participants=validated.participants,
                base_currency=validated.base_currency,
                budget_cents=budget_cents,
            )
            return CreateTripOutput(
                trip_id=created.trip_id,
                title=created.title,
                participants=created.participants,
                base_currency=created.base_currency,
                budget_cents=created.budget_cents,
            ).model_dump(mode="json")
        except ValidationError as exc:
            return _validation_error_to_response(exc)
        except Exception as exc:  # noqa: BLE001
            get_logger().error("create_travel_trip_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to create trip: {exc}",
                recovery_hint="Verify parameters and retry creating the trip.",
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0007
# Governing: REQ-0009
def record_shared_trip_expense(
    trip_id: str,
    description: str,
    amount: float,
    currency: str,
    paid_by: str,
    category: str = "general",
    split_among: list[str] | None = None,
    split_percentages: dict[str, float] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Record a shared group expense with deterministic cent-exact split allocation.

    Expenses strictly exceeding the configured USD threshold ($500.00 default) require
    explicit human-in-the-loop confirmation before mutating the ledger.

    Args:
        trip_id: Identifier of an existing trip in the ledger.
        description: Concise description of the shared expense.
        amount: Strictly positive expense total in the supplied currency.
        currency: Three-letter ISO currency code for the expense amount.
        paid_by: Name of the trip participant who paid for the expense.
        category: Optional spending category label (default "general").
        split_among: Optional subset of trip participants sharing the cost equally.
        split_percentages: Optional mapping of participant name to percentage share summing to 100.
        tool_context: Optional ADK ToolContext used to enforce HITL confirmation for high-value expenses.

    Returns:
        A JSON-serializable dict with status="ok" and exact cent shares, status="pending_confirmation"
        or "cancelled" when gated by HITL, or a structured ToolErrorResponse on invalid inputs.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.record_shared_trip_expense"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "record_shared_trip_expense")
        try:
            pct_map = (
                {k: Decimal(str(v)) for k, v in split_percentages.items()}
                if split_percentages is not None
                else None
            )
            validated = RecordExpenseInput(
                trip_id=trip_id,
                description=description,
                amount=Decimal(str(amount)),
                currency=currency,
                paid_by=paid_by,
                category=category,
                split_among=split_among,
                split_percentages=pct_map,
            )

            store = _get_store()
            trip = store.get_trip(validated.trip_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{validated.trip_id}' does not exist.",
                    recovery_hint="Create the trip first with create_travel_trip or use an existing trip_id.",
                    valid_options=store.list_trip_ids(),
                )

            participant_set = set(trip.participants)
            if validated.paid_by not in participant_set:
                return _error_dict(
                    error_code="UNKNOWN_PARTICIPANT",
                    message=(
                        f"Participant '{validated.paid_by}' is not registered on trip '{trip.trip_id}'."
                    ),
                    recovery_hint=(
                        f"Retry with one of the registered participants: {', '.join(trip.participants)}."
                    ),
                    valid_options=list(trip.participants),
                )

            weights: dict[str, Fraction]
            if validated.split_percentages is not None:
                if not validated.split_percentages:
                    return _error_dict(
                        error_code="INVALID_SPLIT_TOTAL",
                        message="split_percentages cannot be empty.",
                        recovery_hint="Provide participant percentages summing to 100.0%.",
                        valid_options=list(trip.participants),
                    )
                unknown_splitters = [
                    p for p in validated.split_percentages if p not in participant_set
                ]
                if unknown_splitters:
                    return _error_dict(
                        error_code="UNKNOWN_PARTICIPANT",
                        message=f"Unknown split participant(s): {', '.join(unknown_splitters)}.",
                        recovery_hint=(
                            f"Use only registered trip participants: {', '.join(trip.participants)}."
                        ),
                        valid_options=list(trip.participants),
                    )
                if any(pct <= 0 for pct in validated.split_percentages.values()):
                    return _error_dict(
                        error_code="INVALID_SPLIT_PERCENTAGE",
                        message="Every percentage in split_percentages must be strictly positive.",
                        recovery_hint="Provide percentages strictly greater than 0 summing to 100.0%.",
                        valid_options=list(trip.participants),
                    )
                total_pct = sum(validated.split_percentages.values(), Decimal("0"))
                if abs(total_pct - Decimal("100")) > Decimal("0.0001"):
                    delta = abs(Decimal("100") - total_pct).quantize(
                        Decimal("0.1"), rounding=ROUND_HALF_UP
                    )
                    return _error_dict(
                        error_code="INVALID_SPLIT_TOTAL",
                        message=(
                            f"Custom split percentages sum to {total_pct:.1f}%, not 100.0%."
                        ),
                        recovery_hint=(
                            f"Adjust split_percentages by {delta:.1f}% so the total equals exactly 100.0%."
                        ),
                        valid_options=list(trip.participants),
                    )
                weights = {
                    p: Fraction(pct) for p, pct in validated.split_percentages.items()
                }
            elif validated.split_among is not None:
                cleaned_among = [p.strip() for p in validated.split_among if p and p.strip()]
                if not cleaned_among:
                    return _error_dict(
                        error_code="INVALID_SPLIT_PARTICIPANTS",
                        message="split_among must include at least one participant.",
                        recovery_hint=(
                            f"Provide one or more participants from: {', '.join(trip.participants)}."
                        ),
                        valid_options=list(trip.participants),
                    )
                unknown_among = [p for p in cleaned_among if p not in participant_set]
                if unknown_among:
                    return _error_dict(
                        error_code="UNKNOWN_PARTICIPANT",
                        message=f"Unknown split_among participant(s): {', '.join(unknown_among)}.",
                        recovery_hint=(
                            f"Use only registered trip participants: {', '.join(trip.participants)}."
                        ),
                        valid_options=list(trip.participants),
                    )
                unique_among = list(dict.fromkeys(cleaned_among))
                weights = {p: Fraction(1) for p in unique_among}
            else:
                weights = {p: Fraction(1) for p in trip.participants}

            if requires_high_value_confirmation(
                amount=float(validated.amount),
                currency=validated.currency,
            ):
                usd_equiv = _convert_decimal(validated.amount, validated.currency, "USD").quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                gate = _enforce_hitl_confirmation(
                    tool_context,
                    action_name="record_shared_trip_expense",
                    hint=(
                        f"Confirm high-value expense '{validated.description}' of "
                        f"{validated.amount:.2f} {validated.currency} (${usd_equiv:.2f} USD) "
                        f"paid by {validated.paid_by} on trip '{trip.trip_id}'."
                    ),
                    payload={
                        "trip_id": trip.trip_id,
                        "description": validated.description,
                        "amount": float(validated.amount),
                        "currency": validated.currency,
                        "usd_equivalent": float(usd_equiv),
                        "paid_by": validated.paid_by,
                    },
                )
                if gate is not None:
                    return gate

            original_cents = _to_cents(validated.amount)
            base_decimal = _convert_decimal(
                validated.amount, validated.currency, trip.base_currency
            )
            base_cents = _to_cents(base_decimal)
            shares_cents = _allocate_cents_by_weights(base_cents, weights)

            saved = store.add_expense(
                trip_id=trip.trip_id,
                description=validated.description,
                category=validated.category,
                paid_by=validated.paid_by,
                original_currency=validated.currency,
                original_amount_cents=original_cents,
                base_currency=trip.base_currency,
                base_amount_cents=base_cents,
                participant_shares_cents=shares_cents,
            )
            return RecordExpenseOutput(
                expense_id=saved.expense_id,
                trip_id=saved.trip_id,
                description=saved.description,
                category=saved.category,
                paid_by=saved.paid_by,
                original_currency=saved.original_currency,
                original_amount_cents=saved.original_amount_cents,
                base_currency=saved.base_currency,
                base_amount_cents=saved.base_amount_cents,
                participant_shares_cents=saved.participant_shares_cents,
            ).model_dump(mode="json")
        except ValidationError as exc:
            return _validation_error_to_response(exc)
        except Exception as exc:  # noqa: BLE001
            get_logger().error("record_shared_trip_expense_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to record shared expense: {exc}",
                recovery_hint="Check all expense parameters and retry.",
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0009
def itemize_restaurant_receipt(
    trip_id: str,
    merchant: str,
    paid_by: str,
    currency: str,
    items: list[dict[str, Any]],
    tax_percent: float = 0.0,
    tip_percent: float = 0.0,
) -> dict[str, Any]:
    """Itemize a restaurant receipt across participants with proportional tax and tip.

    All line items, tax, and tip are converted to integer minor units (cents) and
    allocated via the largest-remainder method with alphabetical tie-breaking so no
    cent is created or dropped.

    Args:
        trip_id: Identifier of an existing trip in the ledger.
        merchant: Name of the restaurant or dining venue.
        paid_by: Name of the registered participant who paid the bill.
        currency: Three-letter ISO currency code on the receipt.
        items: Non-empty list of line item dicts containing description, amount, and shared_by.
        tax_percent: Tax percentage applied to the subtotal (0 to 50).
        tip_percent: Tip percentage applied to the subtotal (0 to 100).

    Returns:
        A JSON-serializable dict with status="ok", subtotal/tax/tip/total in cents, and
        participant_shares_cents, or a structured ToolErrorResponse on invalid inputs.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.itemize_restaurant_receipt"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "itemize_restaurant_receipt")
        try:
            validated = ItemizeReceiptInput(
                trip_id=trip_id,
                merchant=merchant,
                paid_by=paid_by,
                currency=currency,
                items=items,  # type: ignore[arg-type]
                tax_percent=Decimal(str(tax_percent)),
                tip_percent=Decimal(str(tip_percent)),
            )

            store = _get_store()
            trip = store.get_trip(validated.trip_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{validated.trip_id}' does not exist.",
                    recovery_hint="Create the trip first or use an existing trip_id.",
                    valid_options=store.list_trip_ids(),
                )

            participant_set = set(trip.participants)
            if validated.paid_by not in participant_set:
                return _error_dict(
                    error_code="UNKNOWN_PARTICIPANT",
                    message=(
                        f"Payer '{validated.paid_by}' is not registered on trip '{trip.trip_id}'."
                    ),
                    recovery_hint=(
                        f"Choose paid_by from: {', '.join(trip.participants)}."
                    ),
                    valid_options=list(trip.participants),
                )

            weights: dict[str, Fraction] = {}
            subtotal_orig = Decimal("0")
            for line in validated.items:
                unknown_sharers = [p for p in line.shared_by if p not in participant_set]
                if unknown_sharers:
                    return _error_dict(
                        error_code="UNKNOWN_PARTICIPANT",
                        message=(
                            f"Unknown participant(s) {', '.join(unknown_sharers)} "
                            f"on receipt item '{line.description}'."
                        ),
                        recovery_hint=(
                            f"Assign items only to registered participants: {', '.join(trip.participants)}."
                        ),
                        valid_options=list(trip.participants),
                    )
                subtotal_orig += line.amount
                per_person_weight = Fraction(line.amount) / len(line.shared_by)
                for participant in line.shared_by:
                    weights[participant] = weights.get(participant, Fraction(0)) + per_person_weight

            tax_orig = subtotal_orig * (validated.tax_percent / Decimal("100"))
            tip_orig = subtotal_orig * (validated.tip_percent / Decimal("100"))
            total_orig = subtotal_orig + tax_orig + tip_orig

            original_total_cents = _to_cents(total_orig)
            total_base_cents = _to_cents(
                _convert_decimal(total_orig, validated.currency, trip.base_currency)
            )
            if validated.tax_percent == 0 and validated.tip_percent == 0:
                subtotal_base_cents = total_base_cents
                tax_base_cents = 0
                tip_base_cents = 0
            elif validated.tip_percent == 0:
                subtotal_base_cents = _to_cents(
                    _convert_decimal(subtotal_orig, validated.currency, trip.base_currency)
                )
                tip_base_cents = 0
                tax_base_cents = total_base_cents - subtotal_base_cents
            elif validated.tax_percent == 0:
                subtotal_base_cents = _to_cents(
                    _convert_decimal(subtotal_orig, validated.currency, trip.base_currency)
                )
                tax_base_cents = 0
                tip_base_cents = total_base_cents - subtotal_base_cents
            else:
                subtotal_base_cents = _to_cents(
                    _convert_decimal(subtotal_orig, validated.currency, trip.base_currency)
                )
                tax_base_cents = _to_cents(
                    _convert_decimal(tax_orig, validated.currency, trip.base_currency)
                )
                tip_base_cents = total_base_cents - subtotal_base_cents - tax_base_cents

            shares_cents = _allocate_cents_by_weights(total_base_cents, weights)
            saved = store.add_expense(
                trip_id=trip.trip_id,
                description=f"Receipt: {validated.merchant}",
                category="dining",
                paid_by=validated.paid_by,
                original_currency=validated.currency,
                original_amount_cents=original_total_cents,
                base_currency=trip.base_currency,
                base_amount_cents=total_base_cents,
                participant_shares_cents=shares_cents,
            )

            return ItemizeReceiptOutput(
                expense_id=saved.expense_id,
                trip_id=saved.trip_id,
                merchant=validated.merchant,
                paid_by=validated.paid_by,
                original_currency=validated.currency,
                base_currency=trip.base_currency,
                subtotal_cents=subtotal_base_cents,
                tax_cents=tax_base_cents,
                tip_cents=tip_base_cents,
                total_cents=total_base_cents,
                participant_shares_cents=shares_cents,
            ).model_dump(mode="json")
        except ValidationError as exc:
            return _validation_error_to_response(exc)
        except Exception as exc:  # noqa: BLE001
            get_logger().error("itemize_restaurant_receipt_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to itemize receipt: {exc}",
                recovery_hint="Verify receipt items, tax_percent, and tip_percent, then retry.",
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0009
def convert_trip_currency_amount(
    amount: float,
    from_currency: str,
    to_currency: str,
) -> dict[str, Any]:
    """Convert a monetary amount between supported currencies using deterministic FX rates.

    Args:
        amount: Strictly positive numeric amount in from_currency.
        from_currency: Source three-letter ISO currency code.
        to_currency: Target three-letter ISO currency code.

    Returns:
        A JSON-serializable dict with status="ok", exchange_rate, converted_amount, and
        converted_amount_cents, or a ToolErrorResponse if inputs are invalid.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.convert_trip_currency_amount"
    ) as span:
        span.set_attribute("tripsplit.operation", "convert_trip_currency_amount")
        try:
            validated = ConvertCurrencyInput(
                amount=Decimal(str(amount)),
                from_currency=from_currency,
                to_currency=to_currency,
            )
            converted_dec = _convert_decimal(
                validated.amount, validated.from_currency, validated.to_currency
            )
            converted_cents = _to_cents(converted_dec)
            rate = (
                DEFAULT_FX_RATES_TO_USD[validated.from_currency]
                / DEFAULT_FX_RATES_TO_USD[validated.to_currency]
            )
            return ConvertCurrencyOutput(
                original_amount=float(validated.amount),
                from_currency=validated.from_currency,
                to_currency=validated.to_currency,
                exchange_rate=float(rate.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)),
                converted_amount=float(
                    (Decimal(converted_cents) / Decimal("100")).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                ),
                converted_amount_cents=converted_cents,
            ).model_dump(mode="json")
        except ValidationError as exc:
            return _validation_error_to_response(exc)
        except Exception as exc:  # noqa: BLE001
            get_logger().error("convert_trip_currency_amount_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Currency conversion failed: {exc}",
                recovery_hint=f"Use supported currencies: {', '.join(SUPPORTED_CURRENCIES)}.",
                valid_options=list(SUPPORTED_CURRENCIES),
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0009
def get_trip_spending_summary(trip_id: str) -> dict[str, Any]:
    """Retrieve a read-only spending summary and net balances for a trip.

    Args:
        trip_id: Identifier of an existing trip in the persistent ledger.

    Returns:
        A JSON-serializable dict with status="ok", total_spend_cents, participants,
        net_balances_cents, and itemized expenses, or a ToolErrorResponse if not found.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.get_trip_spending_summary"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "get_trip_spending_summary")
        try:
            cleaned_id = trip_id.strip()
            store = _get_store()
            trip = store.get_trip(cleaned_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{trip_id}' was not found.",
                    recovery_hint="Provide an existing trip_id or create the trip first.",
                    valid_options=store.list_trip_ids(),
                )

            expenses = store.list_expenses(trip.trip_id)
            payouts = store.list_payouts(trip.trip_id)
            total_spend_cents = sum(e.base_amount_cents for e in expenses)
            remaining_budget = (
                trip.budget_cents - total_spend_cents
                if trip.budget_cents is not None
                else None
            )
            net_balances = _compute_net_balances(trip, expenses, payouts)

            expense_rows = [
                {
                    "expense_id": e.expense_id,
                    "description": e.description,
                    "category": e.category,
                    "paid_by": e.paid_by,
                    "original_currency": e.original_currency,
                    "original_amount_cents": e.original_amount_cents,
                    "base_amount_cents": e.base_amount_cents,
                    "participant_shares_cents": e.participant_shares_cents,
                }
                for e in expenses
            ]
            return TripSpendingSummaryOutput(
                trip_id=trip.trip_id,
                title=trip.title,
                base_currency=trip.base_currency,
                participants=trip.participants,
                total_spend_cents=total_spend_cents,
                budget_cents=trip.budget_cents,
                remaining_budget_cents=remaining_budget,
                expense_count=len(expenses),
                payout_count=len(payouts),
                net_balances_cents=net_balances,
                expenses=expense_rows,
            ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            get_logger().error("get_trip_spending_summary_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to retrieve trip summary: {exc}",
                recovery_hint="Verify trip_id and retry.",
            )


# Governing: REQ-0001
# Governing: REQ-0006
# Governing: REQ-0009
def compute_minimum_settlement_transfers(trip_id: str) -> dict[str, Any]:
    """Compute a deterministic minimum-transfer settlement plan conserving zero-sum balances.

    Args:
        trip_id: Identifier of an existing trip in the persistent ledger.

    Returns:
        A JSON-serializable SettlementPlanOutput dict containing net_balances_cents,
        transfers (at most N - 1 positive transfers), and conservation_verified, or a
        ToolErrorResponse if the trip does not exist.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.compute_minimum_settlement_transfers"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "compute_minimum_settlement_transfers")
        try:
            cleaned_id = trip_id.strip()
            store = _get_store()
            trip = store.get_trip(cleaned_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{trip_id}' was not found.",
                    recovery_hint="Provide an existing trip_id or create the trip first.",
                    valid_options=store.list_trip_ids(),
                )

            expenses = store.list_expenses(trip.trip_id)
            payouts = store.list_payouts(trip.trip_id)
            net_balances = _compute_net_balances(trip, expenses, payouts)
            conservation_verified = sum(net_balances.values()) == 0

            debtors: list[tuple[int, str]] = [
                (-bal, participant)
                for participant, bal in net_balances.items()
                if bal < 0
            ]
            creditors: list[tuple[int, str]] = [
                (bal, participant)
                for participant, bal in net_balances.items()
                if bal > 0
            ]

            transfers: list[SettlementTransfer] = []
            while debtors and creditors:
                debtors.sort(key=lambda item: (-item[0], item[1]))
                creditors.sort(key=lambda item: (-item[0], item[1]))
                debt_cents, debtor = debtors.pop(0)
                credit_cents, creditor = creditors.pop(0)

                transfer_cents = min(debt_cents, credit_cents)
                transfers.append(
                    SettlementTransfer(
                        from_participant=debtor,
                        to_participant=creditor,
                        amount_cents=transfer_cents,
                        currency=trip.base_currency,
                    )
                )
                if debt_cents > transfer_cents:
                    debtors.append((debt_cents - transfer_cents, debtor))
                if credit_cents > transfer_cents:
                    creditors.append((credit_cents - transfer_cents, creditor))

            return SettlementPlanOutput(
                trip_id=trip.trip_id,
                base_currency=trip.base_currency,
                net_balances_cents=net_balances,
                transfers=transfers,
                conservation_verified=conservation_verified,
            ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            get_logger().error("compute_minimum_settlement_transfers_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to compute settlement transfers: {exc}",
                recovery_hint="Verify trip_id and retry settlement calculation.",
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0007
# Governing: REQ-0009
def execute_settlement_payout(
    trip_id: str,
    from_participant: str,
    to_participant: str,
    amount: float,
    currency: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Record a synthetic reimbursement payout between two participants after HITL approval.

    This mutation ALWAYS fails closed unless tool_context carries an explicit human
    confirmation (confirmed=True). No real banking or payment processor API is called.

    Args:
        trip_id: Identifier of an existing trip in the ledger.
        from_participant: Participant sending the reimbursement.
        to_participant: Participant receiving the reimbursement.
        amount: Strictly positive payout amount in the supplied currency.
        currency: Three-letter ISO currency code for the payout.
        tool_context: ADK ToolContext supplying explicit HITL confirmation state.

    Returns:
        A JSON-serializable dict with status="ok" and payout details when confirmed,
        status="pending_confirmation" or "cancelled" when unapproved, or ToolErrorResponse.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.execute_settlement_payout"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "execute_settlement_payout")
        try:
            validated = ExecutePayoutInput(
                trip_id=trip_id,
                from_participant=from_participant,
                to_participant=to_participant,
                amount=Decimal(str(amount)),
                currency=currency,
            )

            store = _get_store()
            trip = store.get_trip(validated.trip_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{validated.trip_id}' does not exist.",
                    recovery_hint="Provide an existing trip_id before executing a payout.",
                    valid_options=store.list_trip_ids(),
                )

            participant_set = set(trip.participants)
            for name in (validated.from_participant, validated.to_participant):
                if name not in participant_set:
                    return _error_dict(
                        error_code="UNKNOWN_PARTICIPANT",
                        message=f"Participant '{name}' is not registered on trip '{trip.trip_id}'.",
                        recovery_hint=(
                            f"Choose registered participants from: {', '.join(trip.participants)}."
                        ),
                        valid_options=list(trip.participants),
                    )

            if validated.from_participant == validated.to_participant:
                return _error_dict(
                    error_code="SAME_PARTICIPANT_PAYOUT",
                    message="from_participant and to_participant must be different people.",
                    recovery_hint="Specify distinct sender and recipient participants.",
                    valid_options=list(trip.participants),
                )

            gate = _enforce_hitl_confirmation(
                tool_context,
                action_name="execute_settlement_payout",
                hint=(
                    f"Confirm recording synthetic settlement payout: {validated.from_participant} "
                    f"pays {validated.to_participant} {validated.amount:.2f} {validated.currency} "
                    f"on trip '{trip.trip_id}'."
                ),
                payload={
                    "trip_id": trip.trip_id,
                    "from_participant": validated.from_participant,
                    "to_participant": validated.to_participant,
                    "amount": float(validated.amount),
                    "currency": validated.currency,
                },
            )
            if gate is not None:
                return gate

            original_cents = _to_cents(validated.amount)
            base_cents = _to_cents(
                _convert_decimal(validated.amount, validated.currency, trip.base_currency)
            )
            saved = store.add_payout(
                trip_id=trip.trip_id,
                from_participant=validated.from_participant,
                to_participant=validated.to_participant,
                original_currency=validated.currency,
                original_amount_cents=original_cents,
                base_currency=trip.base_currency,
                base_amount_cents=base_cents,
            )
            return ExecutePayoutOutput(
                payout_id=saved.payout_id,
                trip_id=saved.trip_id,
                from_participant=saved.from_participant,
                to_participant=saved.to_participant,
                original_currency=saved.original_currency,
                original_amount_cents=saved.original_amount_cents,
                base_currency=saved.base_currency,
                base_amount_cents=saved.base_amount_cents,
            ).model_dump(mode="json")
        except ValidationError as exc:
            return _validation_error_to_response(exc)
        except Exception as exc:  # noqa: BLE001
            get_logger().error("execute_settlement_payout_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to execute settlement payout: {exc}",
                recovery_hint="Verify payout parameters and confirmation state, then retry.",
            )


# Governing: REQ-0001
# Governing: REQ-0002
# Governing: REQ-0007
# Governing: REQ-0009
def delete_trip_expense_entry(
    trip_id: str,
    expense_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Delete an existing expense entry from a trip after explicit HITL confirmation.

    This mutation ALWAYS fails closed unless tool_context carries an explicit human
    confirmation (confirmed=True).

    Args:
        trip_id: Identifier of the trip owning the expense entry.
        expense_id: Unique identifier of the expense entry to delete.
        tool_context: ADK ToolContext supplying explicit HITL confirmation state.

    Returns:
        A JSON-serializable dict with status="ok" after confirmed deletion,
        status="pending_confirmation" or "cancelled" when unapproved, or ToolErrorResponse.
    """
    with get_tracer().start_as_current_span(
        "tripsplit.tool.delete_trip_expense_entry"
    ) as span:
        span.set_attribute("tripsplit.trip_id", str(trip_id))
        span.set_attribute("tripsplit.operation", "delete_trip_expense_entry")
        try:
            cleaned_trip_id = trip_id.strip()
            cleaned_expense_id = expense_id.strip()
            if not cleaned_trip_id or not cleaned_expense_id:
                return _error_dict(
                    error_code="VALIDATION_ERROR",
                    message="Both trip_id and expense_id must be non-empty strings.",
                    recovery_hint="Supply a valid trip_id and expense_id from get_trip_spending_summary.",
                )

            store = _get_store()
            trip = store.get_trip(cleaned_trip_id)
            if trip is None:
                return _error_dict(
                    error_code="TRIP_NOT_FOUND",
                    message=f"Trip '{cleaned_trip_id}' does not exist.",
                    recovery_hint="Provide an existing trip_id.",
                    valid_options=store.list_trip_ids(),
                )

            expense = store.get_expense(trip.trip_id, cleaned_expense_id)
            if expense is None:
                existing_ids = [e.expense_id for e in store.list_expenses(trip.trip_id)]
                return _error_dict(
                    error_code="EXPENSE_NOT_FOUND",
                    message=f"Expense '{cleaned_expense_id}' was not found in trip '{trip.trip_id}'.",
                    recovery_hint="Check valid_options or call get_trip_spending_summary for valid expense IDs.",
                    valid_options=existing_ids,
                )

            gate = _enforce_hitl_confirmation(
                tool_context,
                action_name="delete_trip_expense_entry",
                hint=(
                    f"Confirm permanently deleting expense '{expense.expense_id}' "
                    f"('{expense.description}', {expense.base_amount_cents / 100:.2f} "
                    f"{expense.base_currency}) from trip '{trip.trip_id}'."
                ),
                payload={
                    "trip_id": trip.trip_id,
                    "expense_id": expense.expense_id,
                    "description": expense.description,
                    "base_amount_cents": expense.base_amount_cents,
                },
            )
            if gate is not None:
                return gate

            deleted = store.delete_expense(trip.trip_id, expense.expense_id)
            if not deleted:
                return _error_dict(
                    error_code="EXPENSE_NOT_FOUND",
                    message=f"Expense '{expense.expense_id}' could not be deleted.",
                    recovery_hint="Refresh the trip summary and verify the expense still exists.",
                )
            return DeleteExpenseOutput(
                trip_id=trip.trip_id,
                expense_id=expense.expense_id,
                deleted=True,
            ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            get_logger().error("delete_trip_expense_entry_failed", error=str(exc))
            return _error_dict(
                error_code="INTERNAL_TOOL_ERROR",
                message=f"Failed to delete expense entry: {exc}",
                recovery_hint="Verify trip_id, expense_id, and confirmation state, then retry.",
            )
