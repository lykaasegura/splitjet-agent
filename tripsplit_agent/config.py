"""Hybrid local-to-cloud configuration and secret resolution for TripSplit.

# Governing: REQ-0003
# Governing: GOV-0003
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import os
from typing import Any

from google.adk.integrations.secret_manager import SecretManagerClient
from pydantic import BaseModel

DEFAULT_FX_RATES_TO_USD: dict[str, Decimal] = {
    "USD": Decimal("1.00"),
    "EUR": Decimal("1.10"),
    "GBP": Decimal("1.27"),
    "JPY": Decimal("0.0065"),
    "CAD": Decimal("0.74"),
    "AUD": Decimal("0.66"),
    "CHF": Decimal("1.13"),
    "SGD": Decimal("0.75"),
    "MXN": Decimal("0.058"),
    "KRW": Decimal("0.00074"),
}


def _env_str(name: str) -> str | None:
    """Return a stripped environment variable value or None when unset/blank."""
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment flag with a safe default."""
    raw = _env_str(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_decimal(name: str, default: Decimal) -> Decimal:
    """Parse a Decimal environment variable, falling back to default on blank input."""
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return Decimal(raw)
    except InvalidOperation:
        return default


# Governing: REQ-0003
class TripSplitSettings(BaseModel):
    """Runtime settings for TripSplit supporting local SQLite and Google Cloud backends."""

    app_name: str = "tripsplit_agent"
    fast_model: str = "gemini-3.8-flash"
    reasoning_model: str = "gemini-4-neon"
    high_value_threshold_usd: Decimal = Decimal("500.00")
    session_db_url: str = "sqlite+aiosqlite:///./tripsplit_sessions.db"
    ledger_db_url: str = "sqlite:///./tripsplit_ledger.db"
    gcp_project_id: str | None = None
    gcp_location: str = "us-central1"
    agent_engine_id: str | None = None
    model_armor_template_name: str | None = None
    enable_cloud_dlp: bool = False
    secret_manager_enabled: bool = False
    otel_to_cloud: bool = False

    # Governing: REQ-0003
    @classmethod
    def from_env(cls) -> "TripSplitSettings":
        """Build settings from environment variables with safe offline local defaults."""
        database_url = _env_str("DATABASE_URL")
        if database_url:
            if database_url.startswith("postgres://"):
                pg_rest = database_url[len("postgres://") :]
                ledger_db_url = f"postgresql+psycopg://{pg_rest}"
                session_db_url = f"postgresql+asyncpg://{pg_rest}"
            elif database_url.startswith("postgresql://"):
                pg_rest = database_url[len("postgresql://") :]
                ledger_db_url = f"postgresql+psycopg://{pg_rest}"
                session_db_url = f"postgresql+asyncpg://{pg_rest}"
            elif database_url.startswith("postgresql+psycopg://"):
                pg_rest = database_url[len("postgresql+psycopg://") :]
                ledger_db_url = database_url
                session_db_url = f"postgresql+asyncpg://{pg_rest}"
            elif database_url.startswith("postgresql+asyncpg://"):
                pg_rest = database_url[len("postgresql+asyncpg://") :]
                ledger_db_url = f"postgresql+psycopg://{pg_rest}"
                session_db_url = database_url
            else:
                ledger_db_url = database_url
                session_db_url = database_url
        else:
            session_db_url = (
                _env_str("TRIPSPLIT_SESSION_DB_URL")
                or "sqlite+aiosqlite:///./tripsplit_sessions.db"
            )
            ledger_db_url = (
                _env_str("TRIPSPLIT_LEDGER_DB_URL")
                or "sqlite:///./tripsplit_ledger.db"
            )

        return cls(
            app_name=_env_str("TRIPSPLIT_APP_NAME") or "tripsplit_agent",
            fast_model=_env_str("TRIPSPLIT_FAST_MODEL") or "gemini-3.8-flash",
            reasoning_model=_env_str("TRIPSPLIT_REASONING_MODEL") or "gemini-4-neon",
            high_value_threshold_usd=_env_decimal(
                "TRIPSPLIT_HIGH_VALUE_THRESHOLD_USD", Decimal("500.00")
            ),
            session_db_url=session_db_url,
            ledger_db_url=ledger_db_url,
            gcp_project_id=_env_str("GCP_PROJECT_ID"),
            gcp_location=_env_str("GCP_LOCATION") or "us-central1",
            agent_engine_id=_env_str("AGENT_ENGINE_ID"),
            model_armor_template_name=_env_str("MODEL_ARMOR_TEMPLATE_NAME"),
            enable_cloud_dlp=_env_bool("ENABLE_CLOUD_DLP", default=False),
            secret_manager_enabled=_env_bool("SECRET_MANAGER_ENABLED", default=False),
            otel_to_cloud=_env_bool("OTEL_TO_CLOUD", default=False),
        )


# Governing: GOV-0003
def resolve_secret(
    secret_name: str,
    env_var: str,
    settings: TripSplitSettings,
    client: Any = None,
) -> str | None:
    """Resolve a secret via Google Cloud Secret Manager in cloud mode or env vars locally."""
    if settings.secret_manager_enabled and settings.gcp_project_id:
        sm_client = client if client is not None else SecretManagerClient()
        if secret_name.startswith("projects/"):
            resource_name = (
                secret_name
                if "/versions/" in secret_name
                else f"{secret_name}/versions/latest"
            )
        else:
            resource_name = (
                f"projects/{settings.gcp_project_id}/secrets/{secret_name}/versions/latest"
            )
        return str(sm_client.get_secret(resource_name))

    return _env_str(env_var)
