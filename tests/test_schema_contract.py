"""Uji kesesuaian model database & skema dengan keluaran FinMind-ML.

Garis besar yang dijaga:

1. ``budgets_predictions`` mampu menyimpan seluruh keluaran prediksi 7 hari
   (proyeksi, batas bawah/atas, toleransi, status model, peringatan pemakaian,
   serta informasi riwayat transaksi).
2. Skema Pydantic mencerminkan algoritma **Random Forest Regressor**: tidak ada lagi
   ``cluster_analysis`` (K-Means) maupun ``ml_confidence`` — keduanya milik
   forecaster lama dan tidak pernah diterbitkan FinMind-ML.
3. ``category_predictions`` bersifat opsional (boleh kosong).
4. Kolom warisan tetap ada secara fisik tetapi tidak pernah dikirim/diisi.

Jalankan: ``python -m tests.test_schema_contract``
"""

import os
import tempfile

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_schema_contract.db"
)

import app.schemas as schemas  # noqa: E402
from app.models.budget_prediction import BudgetPrediction  # noqa: E402
from app.schemas.budget import BudgetPredictionOut  # noqa: E402
from app.schemas.dashboard import (  # noqa: E402
    DashboardSummaryResponse,
    StudentRiskRow,
)
from app.schemas.ml_prediction import MLPredictionResponse  # noqa: E402

#: Kolom yang wajib ada agar keluaran FinMind-ML dapat disimpan utuh.
REQUIRED_COLUMNS = {
    "projected_7d_expense",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "model_status",
    "usage_warning",
    "as_of_date",
    "history_days",
    "transaction_count",
    "amounts_consistent",
    "level",
    "level_rule",
    "rules_version",
    "category_predictions",
}

#: Bidang milik forecaster lama yang tidak boleh lagi muncul di skema.
RETIRED_FIELDS = ("cluster_analysis", "ml_confidence")


def test_model_stores_ml_output() -> None:
    columns = set(BudgetPrediction.__table__.columns.keys())

    missing = REQUIRED_COLUMNS - columns
    assert not missing, f"kolom keluaran FinMind-ML belum ada di ORM: {missing}"

    # Proyeksi 7 hari boleh kosong: ``INSUFFICIENT_HISTORY`` tidak menghasilkan
    # angka, dan menyimpan 0 akan tampak seperti proyeksi sungguhan.
    projected = BudgetPrediction.__table__.columns["projected_7d_expense"]
    assert projected.nullable, "projected_7d_expense harus nullable"

    for name in (
        "lower_bound",
        "upper_bound",
        "tolerance",
        "model_status",
        "usage_warning",
        "as_of_date",
        "history_days",
        "transaction_count",
        "amounts_consistent",
    ):
        assert BudgetPrediction.__table__.columns[name].nullable, (
            f"{name} harus nullable agar fallback tidak memaksa nilai palsu"
        )

    print("OK model: seluruh keluaran FinMind-ML punya kolom penyimpanan")


def test_legacy_columns_removed_from_model() -> None:
    columns = set(BudgetPrediction.__table__.columns.keys())

    # Forecaster lama (RandomForest + K-Means) sudah dihentikan, sehingga kolom
    # segmentasi maupun skor keyakinan tidak lagi menjadi bagian model. Kolom
    # fisiknya di-drop lewat migrasi README bagian 6.
    for legacy in ("spending_cluster", "ml_confidence"):
        assert legacy not in columns, (
            f"{legacy} masih ada di ORM padahal forecaster lama sudah dihapus"
        )

    print("OK model: kolom warisan K-Means/skor keyakinan sudah dihapus")



def test_ml_schema_matches_linear_regression() -> None:
    fields = set(MLPredictionResponse.model_fields)

    for retired in RETIRED_FIELDS:
        assert retired not in fields, (
            f"{retired} bukan keluaran Random Forest Regressor dan harus dihapus"
        )

    assert "category_predictions" in fields, "rincian kategori masih dikirim"
    factory = MLPredictionResponse.model_fields["category_predictions"].default_factory
    assert factory is list, "category_predictions harus opsional (default list kosong)"

    assert "level_rule" in fields and "rules_version" in fields, (
        "klasifikasi level wajib disertai aturan dasarnya"
    )

    print("OK skema ML: Random Forest Regressor, tanpa cluster_analysis/ml_confidence")


def test_response_builds_without_optional_category() -> None:
    response = MLPredictionResponse(
        periode_bulan="2026-11",
        model_mode="OK",
        training_samples=60,
        monthly_budget=2_000_000.0,
        current_expense=1_072_000.0,
        ml_predicted_expense=1_172_000.0,
        real_remaining_budget=928_000.0,
        projected_end_balance=828_000.0,
        risk_status="safe",
        model_status="OK",
    )
    payload = response.model_dump()

    assert payload["category_predictions"] == [], "default harus list kosong"
    for retired in RETIRED_FIELDS:
        assert retired not in payload, f"{retired} tidak boleh ikut terserialisasi"

    print("OK skema ML: respons valid tanpa category_predictions")


def test_dashboard_schema_cleaned() -> None:
    fields = set(DashboardSummaryResponse.model_fields)

    for retired in RETIRED_FIELDS + ("spending_cluster",):
        assert retired not in fields, f"{retired} harus dihapus dari ringkasan dashboard"

    assert "prediction_level" in fields and "level_rule" in fields, (
        "dashboard tetap menampilkan level beserta aturannya"
    )
    assert "spending_cluster" not in StudentRiskRow.model_fields, (
        "monitor admin tidak lagi punya kolom klaster"
    )

    print("OK skema dashboard: klaster & confidence dihapus, level dipertahankan")


def test_budget_schema_follows_model() -> None:
    fields = set(BudgetPredictionOut.model_fields)

    assert "spending_cluster" not in fields
    assert "ml_confidence" not in fields
    for required in (
        "projected_7d_expense",
        "lower_bound",
        "upper_bound",
        "tolerance",
        "model_status",
        "usage_warning",
        "transaction_count",
        "amounts_consistent",
        "level",
        "level_rule",
        "rules_version",
    ):
        assert required in fields, f"{required} belum diekspos di BudgetPredictionOut"

    print("OK skema budget: mengikuti kolom baru, tanpa bidang warisan")


def test_cluster_analysis_not_exported() -> None:
    assert not hasattr(schemas, "ClusterAnalysis"), (
        "ClusterAnalysis harus hilang dari paket skema"
    )
    print("OK paket skema: ClusterAnalysis tidak lagi diekspor")


if __name__ == "__main__":
    test_model_stores_ml_output()
    test_legacy_columns_removed_from_model()
    test_ml_schema_matches_linear_regression()
    test_response_builds_without_optional_category()
    test_dashboard_schema_cleaned()
    test_budget_schema_follows_model()
    test_cluster_analysis_not_exported()
    print("\nSEMUA UJI SKEMA & MODEL LULUS")
