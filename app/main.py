from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

import app.models  # noqa: F401 - ensure all SQLAlchemy models are registered on Base.metadata
from app.config import APP_DIR, settings
from app.database import Base, SessionLocal, engine
from app.routers import (
    auth,
    budgets,
    categories,
    dashboard,
    ml_predictions,
    transactions,
)
from app.security import WebAuthRedirect
from app.seeder import seed_initial_data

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
        "dan Machine Learning (Random Forest & K-Means)."
    ),
    version="1.0.0",
    debug=settings.APP_DEBUG,
    lifespan=lifespan,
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


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "env": settings.APP_ENV,
    }

