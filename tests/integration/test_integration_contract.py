"""Uji **kontrak**: hasil yang diterima Backend sesuai struktur FinMind-ML.

Sumber kebenaran di sini adalah berkas milik repo ML, bukan salinan di repo
Backend:

``api/schemas.py``
    Model Pydantic yang menyalin kontrak JSON apa adanya, termasuk
    ``extra="forbid"`` pada ``TransactionIn`` dan ``EXPECTED_RECOMMENDATION_KEYS``.

``outputs/metrics/recommendation_example.json``
    Keluaran resmi ``scripts/recommend.py`` yang sudah lolos uji paritas
    29/29 terhadap CLI.

Karena itu perubahan kontrak di sisi ML akan menggagalkan suite ini — itulah
tujuan utamanya. Bila kontrak memang berubah, yang perlu diperbarui adalah
``ml_client``/``ml_adapter`` di Backend, bukan uji ini.

Jalankan: ``python -m tests.integration.test_integration_contract``
"""

import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_integration_contract.db"
)

from app.services import ml_client  # noqa: E402
from tests.integration import ml_fixtures as fx  # noqa: E402

STUDENT = "2210512001"
AS_OF = date(2026, 11, 29)

#: Blok tingkat atas pada dokumen rekomendasi (``RecommendationResponse``).
RECOMMENDATION_BLOCKS = {"schema_version", "model", "input", "rules", "recommendations"}

#: Blok tingkat atas pada dokumen prediksi (``PredictionResponse``).
PREDICTION_BLOCKS = {"schema_version", "model", "input", "predictions"}

#: Lima kunci blok ``model`` (``ModelInfo``).
MODEL_KEYS = {
    "name",
    "status",
    "tolerance_nominal",
    "ml_beats_baseline",
    "usage_warning",
}


def _read_schemas_source() -> str:
    """Baca ``api/schemas.py`` milik ML sebagai teks."""
    path = fx.SCHEMAS_PATH
    if path is None or not path.is_file():
        raise fx.MLRepoMissing("api/schemas.py FinMind-ML tidak ditemukan.")
    return path.read_text(encoding="utf-8")


def _declared_field_count(source: str, class_name: str) -> int:
    """Hitung bidang ``name: type`` pada satu kelas Pydantic di sumber ML.

    Dibaca dengan regex sederhana alih-alih mengimpor modul ML: repo ML memakai
    dependensi (pandas, sklearn, pydantic) yang tidak perlu dipasang hanya untuk
    memeriksa jumlah bidang.
    """
    match = re.search(
        rf"class {class_name}\(BaseModel\):(.*?)(?=\nclass |\Z)", source, re.S
    )
    if match is None:
        raise AssertionError(f"kelas {class_name} tidak ditemukan di api/schemas.py")
    body = match.group(1)
    fields = re.findall(r"^\s{4}([a-z_][a-z0-9_]*)\s*:", body, re.M)
    return len(fields)


# =============================================================================
# 1. Struktur dokumen
# =============================================================================
def test_recommendation_blocks_match_ml_contract() -> None:
    """Dokumen rekomendasi memuat tepat lima blok dengan nama yang sama."""
    document = fx.load_example()
    assert set(document) == RECOMMENDATION_BLOCKS, (
        sorted(document),
        sorted(RECOMMENDATION_BLOCKS),
    )
    print(f"OK blok rekomendasi = {sorted(document)}")


def test_prediction_blocks_match_ml_contract() -> None:
    """Dokumen prediksi memuat empat blok, tanpa blok ``rules``."""
    document = fx.predict_body()
    assert set(document) == PREDICTION_BLOCKS, (
        sorted(document),
        sorted(PREDICTION_BLOCKS),
    )
    assert "rules" not in document, "/predict memang tidak mengirim rules"
    print(f"OK blok prediksi = {sorted(document)}")


def test_model_block_has_five_keys() -> None:
    """Blok ``model`` memuat tepat lima kunci sesuai ``ModelInfo``."""
    model = fx.example_model_block()
    assert set(model) == MODEL_KEYS, (sorted(model), sorted(MODEL_KEYS))
    assert isinstance(model["ml_beats_baseline"], bool)
    assert isinstance(model["tolerance_nominal"], float)
    print(f"OK blok model = {sorted(model)}")


def test_entry_key_count_matches_schema_constant() -> None:
    """Jumlah kunci entri rekomendasi sama dengan ``EXPECTED_RECOMMENDATION_KEYS``."""
    source = _read_schemas_source()
    match = re.search(r"EXPECTED_RECOMMENDATION_KEYS\s*=\s*(\d+)", source)
    assert match is not None, "konstanta EXPECTED_RECOMMENDATION_KEYS tidak ditemukan"
    expected = int(match.group(1))

    entry = fx.example_entry(0)
    assert len(entry) == expected, (len(entry), expected)
    print(f"OK entri rekomendasi = {len(entry)} kunci (sesuai konstanta ML)")


def test_entry_field_count_matches_example() -> None:
    """Jumlah bidang ``RecommendationEntry`` di ML == jumlah kunci contoh resmi."""
    declared = _declared_field_count(_read_schemas_source(), "RecommendationEntry")
    actual = len(fx.example_entry(0))
    assert declared == actual, (declared, actual)
    print(f"OK bidang RecommendationEntry di ML = {declared} == contoh {actual}")


# =============================================================================
# 2. Kesesuaian klien Backend dengan kontrak ML
# =============================================================================
def test_client_maps_every_example_field() -> None:
    """Setiap kunci contoh resmi punya padanan pada ``MLPrediction``.

    Tanpa pemeriksaan ini, field baru di sisi ML akan terbuang diam-diam dan
    UI tidak pernah tahu angkanya ada.
    """
    entry = fx.example_entry(0)
    mapped = ml_client._parse_response(fx.recommend_body(), "recommendations")
    prediction = mapped.prediction

    missing = [key for key in entry if not hasattr(prediction, key)]
    assert not missing, f"kunci tidak terpetakan ke MLPrediction: {missing}"

    # Selain terpetakan, nilainya juga harus benar-benar terisi.
    for key in ("predicted_total_expense_7d", "lower_bound", "upper_bound", "tolerance"):
        assert getattr(prediction, key) is not None, f"{key} kosong"
    print(f"OK seluruh {len(entry)} kunci contoh terpetakan ke MLPrediction")


def test_absent_optional_fields_do_not_break_mapping() -> None:
    """Entri tanpa field opsional tetap terpetakan (ML boleh menambah/mengurangi
    field yang tidak wajib, mis. ``notes`` yang kosong)."""
    entry = fx.example_entry(0)
    entry.pop("notes", None)
    entry.pop("level", None)

    prediction = ml_client._parse_response(
        fx.recommend_body(entry=entry), "recommendations"
    ).prediction

    assert prediction.notes == (), prediction.notes
    assert prediction.level is None, prediction.level
    assert prediction.has_prediction, "angka inti tetap harus terbaca"
    print("OK field opsional yang hilang tidak mematahkan pemetaan")


def test_status_constants_match_ml_values() -> None:
    """Konstanta status Backend sama persis dengan nilai yang dikirim ML."""
    example = fx.load_example()
    statuses = {entry["status"] for entry in example["recommendations"]}
    insufficient = fx.insufficient_history_entry()["status"]

    assert ml_client.STATUS_OK in statuses, (ml_client.STATUS_OK, statuses)
    assert ml_client.STATUS_INSUFFICIENT_HISTORY == insufficient, (
        ml_client.STATUS_INSUFFICIENT_HISTORY,
        insufficient,
    )
    print(
        f"OK status: '{ml_client.STATUS_OK}' dan "
        f"'{ml_client.STATUS_INSUFFICIENT_HISTORY}' sesuai kontrak"
    )


def test_method_constants_match_ml_values() -> None:
    """Nilai ``method`` yang dikirim Backend termasuk yang diterima ML.

    ``MethodName`` di ML adalah ``Literal["ml", "baseline_global_mean"]``.
    """
    source = _read_schemas_source()
    match = re.search(r'MethodName\s*=\s*Literal\[(.*?)\]', source, re.S)
    assert match is not None, "MethodName tidak ditemukan di api/schemas.py"
    allowed = set(re.findall(r'"([^"]+)"', match.group(1)))

    assert ml_client.METHOD_ML in allowed, (ml_client.METHOD_ML, allowed)
    assert ml_client.METHOD_BASELINE in allowed, (ml_client.METHOD_BASELINE, allowed)
    print(f"OK method: {ml_client.METHOD_ML} dan {ml_client.METHOD_BASELINE} sah")


def test_transaction_columns_match_ml_transaction_schema() -> None:
    """Empat kolom kiriman sesuai bidang ``TransactionIn`` di ``api/schemas.py``."""
    source = _read_schemas_source()
    match = re.search(r"class TransactionIn\(BaseModel\):(.*?)(?=\nclass |\Z)", source, re.S)
    assert match is not None, "class TransactionIn tidak ditemukan"
    body = match.group(1)

    declared = set(re.findall(r"^\s{4}([a-z_][a-z0-9_]*)\s*:", body, re.M))
    assert declared == set(ml_client.ML_TRANSACTION_COLUMNS), (
        sorted(declared),
        sorted(ml_client.ML_TRANSACTION_COLUMNS),
    )
    assert 'extra="forbid"' in body, "TransactionIn di ML harus extra='forbid'"
    print(f"OK kolom transaksi = {sorted(declared)} (extra=forbid di ML)")


# =============================================================================
# 3. Kontrak bertahan sampai lapisan tampilan (finance_sync)
# =============================================================================
def test_finance_sync_view_carries_bounds_and_warning() -> None:
    """``MLForecastView`` memuat rentang, toleransi, dan peringatan dari ML.

    Uji ini menutup celah yang paling mudah lolos: kontrak dipetakan benar di
    klien, tetapi field-nya tidak pernah sampai ke template sehingga halaman
    menampilkan angka tanpa batas ketidakpastiannya.
    """
    from app.services.finance_sync import MLForecastView

    prediction = ml_client._parse_response(
        fx.recommend_body(student=STUDENT, as_of=AS_OF), "recommendations"
    ).prediction

    view = MLForecastView(
        periode_bulan="2026-11",
        available=prediction.has_prediction,
        model_status=prediction.model_status or "",
        model_name=prediction.model_name,
        as_of=prediction.as_of,
        predicted_7d_expense=prediction.predicted_total_expense_7d,
        lower_bound=prediction.lower_bound,
        upper_bound=prediction.upper_bound,
        tolerance=prediction.tolerance,
        recent_weekly_pace=prediction.recent_weekly_pace,
        deviation_pct=prediction.deviation_pct,
        level=prediction.level,
        usage_warning=prediction.usage_warning,
        history_days=prediction.history_days,
    )

    assert view.is_ml_backed, view.model_status
    assert view.lower_bound is not None and view.upper_bound is not None
    assert view.lower_bound <= view.upper_bound, (view.lower_bound, view.upper_bound)
    assert view.tolerance is not None, "toleransi harus ikut sampai ke view"
    # ``notes`` adalah satu-satunya jalur peringatan ke pengguna.
    assert any("toleransi" in note.lower() for note in view.notes), view.notes
    print(
        f"OK view: rentang=[{view.lower_bound}, {view.upper_bound}], "
        f"{len(view.notes)} catatan"
    )


def test_insufficient_history_view_shows_no_number() -> None:
    """Saat riwayat kurang, view tidak boleh membawa angka apa pun.

    Ini yang mencegah halaman menampilkan ``Rp 0`` seolah-olah proyeksi asli.
    """
    from app.services import finance_sync

    body = fx.insufficient_history_body(student=STUDENT, history_days=9)
    prediction = ml_client._parse_response(body, "recommendations").prediction

    view = finance_sync.MLForecastView(
        periode_bulan="2026-11",
        available=prediction.has_prediction,
        model_status=finance_sync.MODEL_STATUS_INSUFFICIENT_HISTORY,
        predicted_7d_expense=prediction.predicted_total_expense_7d,
        lower_bound=prediction.lower_bound,
        upper_bound=prediction.upper_bound,
        history_days=prediction.history_days,
    )

    assert view.available is False, "riwayat kurang bukan kondisi 'tersedia'"
    assert view.predicted_7d_expense is None, view.predicted_7d_expense
    assert view.lower_bound is None and view.upper_bound is None
    assert view.history_days == 9, view.history_days
    assert any("28 hari" in note for note in view.notes), view.notes
    print(
        f"OK view tanpa angka: history_days={view.history_days}, "
        f"catatan={len(view.notes)}"
    )


if __name__ == "__main__":
    test_recommendation_blocks_match_ml_contract()
    test_prediction_blocks_match_ml_contract()
    test_model_block_has_five_keys()
    test_entry_key_count_matches_schema_constant()
    test_entry_field_count_matches_example()
    test_client_maps_every_example_field()
    test_absent_optional_fields_do_not_break_mapping()
    test_status_constants_match_ml_values()
    test_method_constants_match_ml_values()
    test_transaction_columns_match_ml_transaction_schema()
    test_finance_sync_view_carries_bounds_and_warning()
    test_insufficient_history_view_shows_no_number()
    print("\nSEMUA UJI KONTRAK INTEGRASI LULUS")
