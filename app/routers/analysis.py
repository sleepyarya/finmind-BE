"""Router JSON untuk Analisis Pola Konsumsi (statistik deskriptif).

Hanya menyediakan endpoint data. Tidak ada tampilan web di sini karena fitur ini
dipakai oleh aplikasi mobile FinMind; menambah halaman web berarti menambah
permukaan yang harus dirawat tanpa ada pemakainya.

Seluruh perhitungan berada di :mod:`app.services.spending_pattern`. Router ini
sengaja tipis: memvalidasi parameter, menegakkan autentikasi, memanggil service,
lalu memvalidasi bentuk respons dengan schema.
"""

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User
from app.schemas.spending_pattern import SpendingPatternResponse
from app.security import get_current_user_api
from app.services import spending_pattern as spending_pattern_service
from app.services.finance_sync import validate_target_month

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


@router.get(
    "/spending-pattern",
    response_model=SpendingPatternResponse,
    summary="Analisis pola konsumsi pengguna",
    description=(
        "Menghitung pola pengeluaran pengguna pada periode tertentu memakai "
        "statistik deskriptif dan aturan ambang tetap (bukan K-Means/ML). "
        "Tanpa transaksi, endpoint tetap 200 dengan indikator NO_DATA."
    ),
    responses={
        400: {"description": "Format target_month tidak valid."},
        401: {"description": "Token autentikasi tidak ada atau tidak sah."},
    },
)
def get_spending_pattern(
    target_month: Optional[str] = Query(
        default=None,
        description="Periode analisis berformat YYYY-MM. Default: bulan berjalan.",
        examples=["2026-11"],
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user_api),
) -> SpendingPatternResponse:
    """Kembalikan analisis pola konsumsi milik pengguna yang sedang login.

    Data selalu dibatasi ke ``current_user.id``, sehingga pengguna tidak mungkin
    melihat agregat transaksi milik pengguna lain.
    """
    # ``validate_target_month`` menangani default bulan berjalan sekaligus
    # menolak format salah dengan HTTP 400, sama seperti endpoint transaksi.
    month = validate_target_month(target_month)

    try:
        payload = spending_pattern_service.build_spending_pattern(
            db, current_user.id, month, today=date.today()
        )
    except spending_pattern_service.InvalidPeriodError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    return SpendingPatternResponse.model_validate(payload)
