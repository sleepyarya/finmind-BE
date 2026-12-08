from datetime import date, datetime
from decimal import Decimal
from fastapi.templating import Jinja2Templates

from app.config import APP_DIR

templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

MONTH_NAMES_ID = {
    "01": "Januari",
    "02": "Februari",
    "03": "Maret",
    "04": "April",
    "05": "Mei",
    "06": "Juni",
    "07": "Juli",
    "08": "Agustus",
    "09": "September",
    "10": "Oktober",
    "11": "November",
    "12": "Desember",
}

SHORT_MONTH_NAMES_ID = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}


def format_rupiah(value: float | int | Decimal | None) -> str:
    """Format numeric value as Indonesian Rupiah currency string."""
    if value is None:
        return "Rp 0"
    num = float(value)
    sign = "-" if num < 0 else ""
    rounded = int(round(abs(num)))
    formatted = f"{rounded:,}".replace(",", ".")
    return f"{sign}Rp {formatted}"


def format_date_id(value: date | datetime | str | None) -> str:
    """Format date as 'DD MMM YYYY' in Indonesian."""
    if value is None:
        return "-"
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value[:10])
        except ValueError:
            return value
    if isinstance(value, datetime):
        value = value.date()
    return f"{value.day:02d} {SHORT_MONTH_NAMES_ID.get(value.month, value.month)} {value.year}"


def format_month_id(ym: str | None) -> str:
    """Format 'YYYY-MM' into 'MonthName YYYY' in Indonesian."""
    if not ym or len(ym) != 7 or "-" not in ym:
        return ym or "-"
    year, month = ym.split("-", 1)
    return f"{MONTH_NAMES_ID.get(month, month)} {year}"


def format_datetime_id(value: datetime | str | None) -> str:
    """Format an ISO timestamp as 'DD MMM YYYY HH:MM' in Indonesian.

    Dipakai untuk menampilkan ``prediction_synced_at``: pengguna perlu tahu
    *kapan* snapshot prediksi dibuat, bukan hanya tanggalnya. Nilai ``None``
    menjadi ``-`` agar template tidak pernah mencetak ``None``.
    """
    if value is None:
        return "-"
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    return (
        f"{value.day:02d} {SHORT_MONTH_NAMES_ID.get(value.month, value.month)} "
        f"{value.year} {value.hour:02d}:{value.minute:02d}"
    )


templates.env.filters["rupiah"] = format_rupiah
templates.env.filters["date_id"] = format_date_id
templates.env.filters["month_id"] = format_month_id
templates.env.filters["datetime_id"] = format_datetime_id

