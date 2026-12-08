import os
from pathlib import Path
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: str | None, default: float) -> float:
    """Parse a float defensively so a typo in .env cannot break app startup."""
    if value is None:
        return default
    try:
        return float(value.strip())
    except (TypeError, ValueError):
        return default


def _parse_int(value: str | None, default: int) -> int:
    """Parse an int defensively so a typo in .env cannot break app startup."""
    if value is None:
        return default
    try:
        return int(float(value.strip()))
    except (TypeError, ValueError):
        return default


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "FinMind")
    APP_ENV: str = os.getenv("APP_ENV", "local")
    APP_DEBUG: bool = _parse_bool(os.getenv("APP_DEBUG"), default=True)
    PORT: int = int(os.getenv("PORT", "8000"))

    # --- FinMind-ML service ------------------------------------------------
    # Backend listens on 8000, FinMind-ML on 8001 so both can run together.
    ML_SERVICE_BASE_URL: str = os.getenv(
        "ML_SERVICE_BASE_URL", "http://127.0.0.1:8001"
    )
    ML_SERVICE_TIMEOUT: float = _parse_float(
        os.getenv("ML_SERVICE_TIMEOUT"), default=5.0
    )
    ML_SERVICE_CONNECT_TIMEOUT: float = _parse_float(
        os.getenv("ML_SERVICE_CONNECT_TIMEOUT"), default=2.0
    )
    ML_SERVICE_MAX_RETRIES: int = _parse_int(
        os.getenv("ML_SERVICE_MAX_RETRIES"), default=1
    )
    #: Integration switch. False keeps the previous in-process behaviour so the
    #: new code path can be rolled out gradually.
    ML_SERVICE_ENABLED: bool = _parse_bool(
        os.getenv("ML_SERVICE_ENABLED"), default=False
    )

    RAW_DATABASE_URL: str = os.getenv("DATABASE_URL", "")
    SECRET_KEY: str = os.getenv("SECRET_KEY", "finmind-dev-secret-change-in-production")

    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
    JWT_ALGORITHM: str = "HS256"
    AUTH_COOKIE_NAME: str = "finmind_access_token"

    @property
    def database_url(self) -> str:
        url = self.RAW_DATABASE_URL.strip()
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql://", 1)
        return url

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.strip().lower() == "production"

    @property
    def ml_service_base_url(self) -> str:
        """Base URL without trailing slash so paths never become ``//predict``."""
        return self.ML_SERVICE_BASE_URL.strip().rstrip("/")

    @property
    def ml_service_points_at_self(self) -> bool:
        """True when the ML base URL resolves to this app's own port."""
        base = self.ml_service_base_url
        return base.endswith(f":{self.PORT}")


settings = Settings()

