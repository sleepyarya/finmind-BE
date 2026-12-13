from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

import app.models  # noqa: F401 - ensure all SQLAlchemy models are registered on Base.metadata
from app.config import APP_DIR, settings
from app.database import Base, SessionLocal, engine
from app.routers import (
    analysis,
    auth,
    budgets,
    categories,
    dashboard,
    ml_predictions,
    transactions,
)
from app.security import WebAuthRedirect
from app.seeder import seed_initial_data
from app.services import ml_client
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("finmind")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema on Supabase/PostgreSQL and seed default accounts."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_initial_data(db)
    except Exception:
        logger.exception("Gagal menjalankan seeder saat startup.")
        raise
    finally:
        db.close()
    yield


app = FastAPI(
    title=f"{settings.APP_NAME} API",
    description=(
        "Aplikasi Manajemen Keuangan Mahasiswa berbasis FastAPI, Supabase PostgreSQL, "
        "dan layanan prediksi FinMind-ML (Random Forest Regressor, horizon 7 hari)."
    ),
    version="1.0.0",
    debug=settings.APP_DEBUG,
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
    
static_dir = APP_DIR / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.exception_handler(WebAuthRedirect)
async def web_auth_redirect_handler(_request: Request, exc: WebAuthRedirect):
    return RedirectResponse(url=exc.target_url, status_code=303)


app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(transactions.router)
app.include_router(categories.router)
app.include_router(budgets.router)
app.include_router(ml_predictions.router)
app.include_router(analysis.router)


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
    }


@app.get("/api/health/ml", tags=["System"])
def ml_health_check():
    """Status layanan prediksi FinMind-ML.

    Dipakai untuk membedakan tiga penyebab prediksi kosong: integrasi belum
    diaktifkan, layanan tidak dapat dihubungi, atau artefak model tidak termuat.
    Tidak pernah membalas 5xx: ketidaktersediaan ML bukan kegagalan Backend.
    """
    if settings.ml_service_points_at_self:
        return {
            "enabled": settings.ML_SERVICE_ENABLED,
            "ready": False,
            "status": "misconfigured",
            "base_url": settings.ml_service_base_url,
            "detail": (
                "ML_SERVICE_BASE_URL menunjuk ke port Backend sendiri. "
                "Jalankan FinMind-ML pada port terpisah (default 8001)."
            ),
        }

    if not settings.ML_SERVICE_ENABLED:
        return {
            "enabled": False,
            "ready": False,
            "status": "disabled",
            "base_url": settings.ml_service_base_url,
        }

    result = ml_client.health()
    return {
        "enabled": True,
        "ready": result.ready,
        "status": result.status,
        "base_url": settings.ml_service_base_url,
        "schema_version": result.schema_version,
        "model_name": result.model_name,
        "model_status": result.model_status,
        "tolerance_nominal": result.tolerance_nominal,
        "ml_beats_baseline": result.ml_beats_baseline,
        "usage_warning": result.usage_warning,
        "error": result.error,
    }

