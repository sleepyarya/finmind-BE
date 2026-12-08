"""Uji render template prediksi dengan ``MLForecastView`` asli.

Menangkap kesalahan Jinja yang tidak terdeteksi oleh pemeriksaan sintaks,
terutama saat field opsional bernilai ``None`` (ML tidak tersedia).

Jalankan: ``python -m tests.test_template_render``
"""

import os
import tempfile
from datetime import date

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_templates.db"
)

from app.services.finance_sync import (  # noqa: E402
    MLForecastView,
    MODEL_STATUS_INSUFFICIENT_HISTORY,
    MODEL_STATUS_OK,
    MODEL_STATUS_UNAVAILABLE,
)
from app.templating import templates  # noqa: E402

BASE_CONTEXT = {
    "app_name": "FinMind",
    "user": type("U", (), {"id": 1, "nim": "2210512001", "nama": "Budi"})(),
    "active_page": "predictions",
    "target_month": "2026-11",
    "ml_enabled": False,
    "flash_msg": None,
    "flash_err": None,
}


def _budget_row(**overrides):
    defaults = dict(
        monthly_budget=2_000_000.0,
        current_expense=1_072_000.0,
        ml_predicted_expense=1_172_000.0,
        real_remaining_budget=928_000.0,
        projected_end_balance=828_000.0,
        risk_status="safe",
    )
    defaults.update(overrides)
    return type("B", (), defaults)()


def _view(**overrides) -> MLForecastView:
    base = dict(
        periode_bulan="2026-11",
        available=True,
        model_status=MODEL_STATUS_OK,
        model_name="Random Forest Regressor",
        as_of=date(2026, 11, 29),
        predicted_7d_expense=700_000.0,
        lower_bound=650_000.0,
        upper_bound=760_000.0,
        tolerance=204.93,
        recent_weekly_pace=690_000.0,
        deviation_pct=1.4,
        level="SEJALAN_DENGAN_RATA_RATA_28D",
        usage_warning="Sajikan dengan interval toleransi +/-205 nominal.",
        history_days=60,
        transaction_count=6,
        projected_month_end=1_172_000.0,
        category_predictions=[
            {"kategori": "Makanan & Minuman", "actual_expense": 77000.0,
             "predicted_expense": 84000.0, "share_percent": 7.2},
            {"kategori": "Kos & Utilitas", "actual_expense": 900000.0,
             "predicted_expense": 984000.0, "share_percent": 84.0},
        ],
    )
    base.update(overrides)
    return MLForecastView(**base)


def test_render_ok_status() -> None:
    html = templates.env.get_template("mahasiswa/predictions.html").render(
        **BASE_CONTEXT, budget_row=_budget_row(), forecast=_view()
    )
    assert "Random Forest Regressor" in html
    assert "Rp" in html
    assert "SEJALAN_DENGAN_RATA_RATA_28D" in html
    assert "Cocok" in html, "status integritas nominal harus tampil"
    print("OK render: status OK, angka & peringatan tampil")


def test_render_prediction_range() -> None:
    """Batas bawah/atas, titik estimasi, dan tolerance wajib terlihat."""
    html = templates.env.get_template("mahasiswa/predictions.html").render(
        **BASE_CONTEXT, budget_row=_budget_row(), forecast=_view()
    )
    assert "Rentang Estimasi 7 Hari ke Depan" in html
    assert "Batas Bawah" in html and "Batas Atas" in html
    assert "Toleransi" in html
    assert "estimasi statistik" in " ".join(html.split())
    print("OK render: rentang bawah-atas + tolerance disajikan transparan")


def test_render_missing_bounds_is_flagged() -> None:
    """Proyeksi tanpa batas tidak boleh tampil seolah angka pasti."""
    view = _view(lower_bound=None, upper_bound=None, tolerance=None)
    html = templates.env.get_template("mahasiswa/predictions.html").render(
        **BASE_CONTEXT, budget_row=_budget_row(), forecast=view
    )
    assert "tidak dapat ditampilkan sebagai rentang" in html.replace("\n", " ")
    assert "None" not in html, "nilai None tidak boleh bocor ke HTML"
    print("OK render: proyeksi tanpa batas ditandai eksplisit")


def test_render_insufficient_history() -> None:
    view = _view(
        available=False,
        model_status=MODEL_STATUS_INSUFFICIENT_HISTORY,
        predicted_7d_expense=None,
        lower_bound=None,
        upper_bound=None,
        tolerance=None,
        recent_weekly_pace=None,
        deviation_pct=None,
        level=None,
        usage_warning=None,
        history_days=12,
        transaction_count=3,
    )
    html = templates.env.get_template("mahasiswa/predictions.html").render(
        **BASE_CONTEXT, budget_row=_budget_row(), forecast=view
    )
    assert "Belum tersedia" in html
    assert "minimum 28 hari" in html
    assert "None" not in html, "nilai None tidak boleh bocor ke HTML"
    print("OK render: INSUFFICIENT_HISTORY tampil sebagai 'Belum tersedia'")


def test_render_unavailable() -> None:
    view = _view(
        available=False,
        model_status=MODEL_STATUS_UNAVAILABLE,
        predicted_7d_expense=None,
        lower_bound=None,
        upper_bound=None,
        recent_weekly_pace=None,
        deviation_pct=None,
        level=None,
        usage_warning=None,
        error_message="FinMind-ML tidak dapat diakses pada http://127.0.0.1:8001",
        history_days=0,
        transaction_count=0,
    )
    html = templates.env.get_template("mahasiswa/predictions.html").render(
        **BASE_CONTEXT, budget_row=_budget_row(), forecast=view
    )
    assert "ML_UNAVAILABLE" in html
    assert "tidak dapat diakses" in html
    assert "None" not in html
    print("OK render: ML_UNAVAILABLE menampilkan pesan kegagalan")


def test_render_dashboard() -> None:
    summary = {
        "target_month": "2026-11",
        "total_income": 2_000_000.0,
        "raw_transaction_income": 0.0,
        "income_source": "anggaran",
        "current_expense": 1_072_000.0,
        "net_cashflow": 928_000.0,
        "monthly_budget": 2_000_000.0,
        "real_remaining_budget": 928_000.0,
        "ml_predicted_expense": 1_172_000.0,
        "projected_7d_expense": 700_000.0,
        "lower_bound": 650_000.0,
        "upper_bound": 760_000.0,
        "tolerance": 204.93,
        "transaction_count": 6,
        "amounts_consistent": True,
        "prediction_horizon_days": 7,
        "prediction_as_of": "2026-11-29",
        "projected_end_balance": 828_000.0,
        "actual_utilization_pct": 53.6,
        "projected_utilization_pct": 58.6,
        "risk_status": "safe",
        "prediction_state": "fresh",
        "predicted_risk_status": "safe",
        "real_risk_status": "safe",
        "prediction_synced_at": "2026-11-29T10:15:00+07:00",
        "prediction_basis_expense": 1_072_000.0,
        "prediction_basis_budget": 2_000_000.0,
        "ml_mode": "OK",
        "model_status": "OK",
        "usage_warning": "Sajikan dengan interval toleransi +/-205 nominal.",
        "history_days": 60,
        "category_breakdown": [],
        "daily_trend": [],
        "recent_transactions": [],
    }
    html = templates.env.get_template("mahasiswa/dashboard.html").render(
        **{**BASE_CONTEXT, "active_page": "dashboard"},
        summary=summary,
        categories=[],
        today_iso="2026-11-29",
    )
    assert "Status Model ML" in html
    assert "Peringatan model" in html
    assert "Rentang" in html, "dashboard harus menampilkan rentang estimasi"
    assert "Random Forest" not in html, "label algoritma lama tidak boleh tersisa"
    # Kesegaran prediksi wajib terlihat di dashboard.
    assert "Prediksi Terbaru" in html, "state FRESH harus tampil sebagai badge"
    assert "Risiko Realisasi" in html and "Risiko Proyeksi" in html, (
        "risiko aktual & risiko proyeksi harus dipisahkan"
    )
    print("OK render: dashboard menampilkan status & peringatan model")


if __name__ == "__main__":
    test_render_ok_status()
    test_render_prediction_range()
    test_render_missing_bounds_is_flagged()
    test_render_insufficient_history()
    test_render_unavailable()
    test_render_dashboard()
    print("\nSEMUA UJI RENDER TEMPLATE LULUS")
