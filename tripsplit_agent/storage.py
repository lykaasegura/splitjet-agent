"""Hybrid persistent storage factories and SQLAlchemy TripLedgerStore for TripSplit.

# Governing: REQ-0003
# Governing: REQ-0009
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any
from uuid import uuid4

from google.adk.memory import (
    BaseMemoryService,
    InMemoryMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.sessions import BaseSessionService, DatabaseSessionService
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool

from tripsplit_agent.config import TripSplitSettings
from tripsplit_agent.observability import get_tracer


class _Base(DeclarativeBase):
    """Declarative base for TripSplit relational ledger tables."""


class _TripRecord(_Base):
    __tablename__ = "trips"

    trip_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    base_currency: Mapped[str] = mapped_column(String(10), nullable=False)
    participants_json: Mapped[str] = mapped_column(Text, nullable=False)
    budget_cents: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class _ExpenseRecord(_Base):
    __tablename__ = "expenses"

    expense_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    trip_id: Mapped[str] = mapped_column(
        String(120), ForeignKey("trips.trip_id", ondelete="CASCADE"), index=True
    )
    description: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="general")
    paid_by: Mapped[str] = mapped_column(String(120), nullable=False)
    original_currency: Mapped[str] = mapped_column(String(10), nullable=False)
    original_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    base_currency: Mapped[str] = mapped_column(String(10), nullable=False)
    base_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    shares_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class _PayoutRecord(_Base):
    __tablename__ = "settlement_payouts"

    payout_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    trip_id: Mapped[str] = mapped_column(
        String(120), ForeignKey("trips.trip_id", ondelete="CASCADE"), index=True
    )
    from_participant: Mapped[str] = mapped_column(String(120), nullable=False)
    to_participant: Mapped[str] = mapped_column(String(120), nullable=False)
    original_currency: Mapped[str] = mapped_column(String(10), nullable=False)
    original_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    base_currency: Mapped[str] = mapped_column(String(10), nullable=False)
    base_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


@dataclass(frozen=True)
class TripData:
    """Domain view of a persisted trip."""

    trip_id: str
    title: str
    base_currency: str
    participants: list[str]
    budget_cents: int | None


@dataclass(frozen=True)
class ExpenseData:
    """Domain view of a persisted trip expense."""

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


@dataclass(frozen=True)
class PayoutData:
    """Domain view of a persisted settlement payout."""

    payout_id: str
    trip_id: str
    from_participant: str
    to_participant: str
    original_currency: str
    original_amount_cents: int
    base_currency: str
    base_amount_cents: int


# Governing: REQ-0003
def create_session_service(settings: TripSplitSettings) -> BaseSessionService:
    """Create the hybrid ADK DatabaseSessionService for local SQLite or Cloud SQL PostgreSQL."""
    return DatabaseSessionService(db_url=settings.session_db_url)


# Governing: REQ-0003
def create_memory_service(settings: TripSplitSettings) -> BaseMemoryService:
    """Select VertexAiMemoryBankService when fully configured, else InMemoryMemoryService."""
    if settings.gcp_project_id and settings.agent_engine_id:
        return VertexAiMemoryBankService(
            project=settings.gcp_project_id,
            location=settings.gcp_location,
            agent_engine_id=settings.agent_engine_id,
        )
    return InMemoryMemoryService()


# Governing: REQ-0003
# Governing: REQ-0009
class TripLedgerStore:
    """SQLAlchemy-backed persistent ledger supporting SQLite locally and PostgreSQL in Cloud Run."""

    def __init__(self, ledger_db_url: str | None = None) -> None:
        self.ledger_db_url = ledger_db_url or TripSplitSettings.from_env().ledger_db_url
        engine_kwargs: dict[str, Any] = {"future": True}
        if self.ledger_db_url.startswith("sqlite"):
            engine_kwargs["poolclass"] = NullPool
        else:
            engine_kwargs["pool_pre_ping"] = True
        self.engine = create_engine(self.ledger_db_url, **engine_kwargs)
        _Base.metadata.create_all(self.engine)

    def create_trip(
        self,
        *,
        trip_id: str,
        title: str,
        participants: list[str],
        base_currency: str,
        budget_cents: int | None = None,
    ) -> TripData:
        """Persist a new trip row and raise ValueError if trip_id already exists."""
        with get_tracer().start_as_current_span("tripsplit.ledger.create_trip") as span:
            span.set_attribute("tripsplit.trip_id", trip_id)
            span.set_attribute("tripsplit.operation", "ledger_create_trip")
            with Session(self.engine) as db:
                existing = db.get(_TripRecord, trip_id)
                if existing is not None:
                    raise ValueError(f"Trip '{trip_id}' already exists.")
                record = _TripRecord(
                    trip_id=trip_id,
                    title=title,
                    base_currency=base_currency,
                    participants_json=json.dumps(participants),
                    budget_cents=budget_cents,
                )
                db.add(record)
                db.commit()
                return TripData(
                    trip_id=record.trip_id,
                    title=record.title,
                    base_currency=record.base_currency,
                    participants=list(participants),
                    budget_cents=record.budget_cents,
                )

    def list_trip_ids(self) -> list[str]:
        """Return all stored trip IDs in sorted order."""
        with Session(self.engine) as db:
            rows = db.scalars(select(_TripRecord.trip_id).order_by(_TripRecord.trip_id)).all()
            return list(rows)

    def get_trip(self, trip_id: str) -> TripData | None:
        """Fetch a single trip by ID, returning None if absent."""
        with Session(self.engine) as db:
            record = db.get(_TripRecord, trip_id)
            if record is None:
                return None
            return TripData(
                trip_id=record.trip_id,
                title=record.title,
                base_currency=record.base_currency,
                participants=json.loads(record.participants_json),
                budget_cents=record.budget_cents,
            )

    def add_expense(
        self,
        *,
        trip_id: str,
        description: str,
        category: str,
        paid_by: str,
        original_currency: str,
        original_amount_cents: int,
        base_currency: str,
        base_amount_cents: int,
        participant_shares_cents: dict[str, int],
    ) -> ExpenseData:
        """Persist a shared expense entry and its exact cent shares."""
        with get_tracer().start_as_current_span("tripsplit.ledger.add_expense") as span:
            span.set_attribute("tripsplit.trip_id", trip_id)
            span.set_attribute("tripsplit.operation", "ledger_add_expense")
            expense_id = f"exp_{uuid4().hex[:10]}"
            with Session(self.engine) as db:
                record = _ExpenseRecord(
                    expense_id=expense_id,
                    trip_id=trip_id,
                    description=description,
                    category=category,
                    paid_by=paid_by,
                    original_currency=original_currency,
                    original_amount_cents=original_amount_cents,
                    base_currency=base_currency,
                    base_amount_cents=base_amount_cents,
                    shares_json=json.dumps(participant_shares_cents),
                )
                db.add(record)
                db.commit()
                return ExpenseData(
                    expense_id=record.expense_id,
                    trip_id=record.trip_id,
                    description=record.description,
                    category=record.category,
                    paid_by=record.paid_by,
                    original_currency=record.original_currency,
                    original_amount_cents=record.original_amount_cents,
                    base_currency=record.base_currency,
                    base_amount_cents=record.base_amount_cents,
                    participant_shares_cents=dict(participant_shares_cents),
                )

    def list_expenses(self, trip_id: str) -> list[ExpenseData]:
        """Return all persisted expenses for a trip."""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(_ExpenseRecord)
                .where(_ExpenseRecord.trip_id == trip_id)
                .order_by(_ExpenseRecord.created_at, _ExpenseRecord.expense_id)
            ).all()
            return [
                ExpenseData(
                    expense_id=r.expense_id,
                    trip_id=r.trip_id,
                    description=r.description,
                    category=r.category,
                    paid_by=r.paid_by,
                    original_currency=r.original_currency,
                    original_amount_cents=r.original_amount_cents,
                    base_currency=r.base_currency,
                    base_amount_cents=r.base_amount_cents,
                    participant_shares_cents=json.loads(r.shares_json),
                )
                for r in rows
            ]

    def get_expense(self, trip_id: str, expense_id: str) -> ExpenseData | None:
        """Fetch a specific expense entry belonging to a trip."""
        with Session(self.engine) as db:
            record = db.get(_ExpenseRecord, expense_id)
            if record is None or record.trip_id != trip_id:
                return None
            return ExpenseData(
                expense_id=record.expense_id,
                trip_id=record.trip_id,
                description=record.description,
                category=record.category,
                paid_by=record.paid_by,
                original_currency=record.original_currency,
                original_amount_cents=record.original_amount_cents,
                base_currency=record.base_currency,
                base_amount_cents=record.base_amount_cents,
                participant_shares_cents=json.loads(record.shares_json),
            )

    def delete_expense(self, trip_id: str, expense_id: str) -> bool:
        """Delete an expense entry belonging to a trip, returning True if deleted."""
        with get_tracer().start_as_current_span("tripsplit.ledger.delete_expense") as span:
            span.set_attribute("tripsplit.trip_id", trip_id)
            span.set_attribute("tripsplit.operation", "ledger_delete_expense")
            with Session(self.engine) as db:
                record = db.get(_ExpenseRecord, expense_id)
                if record is None or record.trip_id != trip_id:
                    return False
                db.delete(record)
                db.commit()
                return True

    def add_payout(
        self,
        *,
        trip_id: str,
        from_participant: str,
        to_participant: str,
        original_currency: str,
        original_amount_cents: int,
        base_currency: str,
        base_amount_cents: int,
    ) -> PayoutData:
        """Persist a confirmed synthetic settlement payout."""
        with get_tracer().start_as_current_span("tripsplit.ledger.add_payout") as span:
            span.set_attribute("tripsplit.trip_id", trip_id)
            span.set_attribute("tripsplit.operation", "ledger_add_payout")
            payout_id = f"pay_{uuid4().hex[:10]}"
            with Session(self.engine) as db:
                record = _PayoutRecord(
                    payout_id=payout_id,
                    trip_id=trip_id,
                    from_participant=from_participant,
                    to_participant=to_participant,
                    original_currency=original_currency,
                    original_amount_cents=original_amount_cents,
                    base_currency=base_currency,
                    base_amount_cents=base_amount_cents,
                )
                db.add(record)
                db.commit()
                return PayoutData(
                    payout_id=record.payout_id,
                    trip_id=record.trip_id,
                    from_participant=record.from_participant,
                    to_participant=record.to_participant,
                    original_currency=record.original_currency,
                    original_amount_cents=record.original_amount_cents,
                    base_currency=record.base_currency,
                    base_amount_cents=record.base_amount_cents,
                )

    def list_payouts(self, trip_id: str) -> list[PayoutData]:
        """Return all persisted settlement payouts for a trip."""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(_PayoutRecord)
                .where(_PayoutRecord.trip_id == trip_id)
                .order_by(_PayoutRecord.created_at, _PayoutRecord.payout_id)
            ).all()
            return [
                PayoutData(
                    payout_id=r.payout_id,
                    trip_id=r.trip_id,
                    from_participant=r.from_participant,
                    to_participant=r.to_participant,
                    original_currency=r.original_currency,
                    original_amount_cents=r.original_amount_cents,
                    base_currency=r.base_currency,
                    base_amount_cents=r.base_amount_cents,
                )
                for r in rows
            ]
