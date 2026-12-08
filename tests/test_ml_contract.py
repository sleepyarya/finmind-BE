"""Uji kontrak klien ML terhadap contoh respons resmi FinMind-ML.

Membaca ``outputs/metrics/recommendation_example.json`` milik repo ML lalu
memastikan klien dapat memetakan **seluruh** field tanpa kehilangan data.
Uji ini gagal bila kontrak ML berubah tanpa Backend ikut menyesuaikan.

Uji di sini sengaja dipisah menjadi dua golongan agar masing-masing punya
arti kegagalan yang jelas:

1. **Kontrak** (``test_*_contract*``, ``test_insufficient_history_*``):
   struktur, tipe, dan normalisasi ``None``. Nilainya diambil dari berkas
   contoh atau ditulis sendiri sebagai input sintetis, sehingga uji ini tidak
   perlu diubah setiap kali artefak dilatih ulang.
2. **Nilai artefak** (:func:`test_artifact_metadata_matches_example`): memeriksa
   nama model, status, ``ml_beats_baseline``, dan toleransi terhadap
   ``models/forecast_metadata.json``. Gagal di sini berarti artefak ML berganti
   dan Backend perlu diselaraskan — bukan berarti pemetaan klien rusak.

Jalankan: ``python -m tests.test_ml_contract``
"""

import json
import os
from pathlib import Path

from app.services.ml_client import (
    STATUS_INSUFFICIENT_HISTORY,
    STATUS_OK,
    _parse_response,
)

#: Lokasi contoh respons resmi. Dapat ditimpa lewat ``FINMIND_ML_EXAMPLE`` agar
#: uji ini tetap jalan ketika kedua repo tidak berada dalam satu folder induk.
_DEFAULT_EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / "Perbaikan"
    / "findmind-ml"
    / "outputs"
    / "metrics"
    / "recommendation_example.json"
)
EXAMPLE_PATH = Path(os.getenv("FINMIND_ML_EXAMPLE", str(_DEFAULT_EXAMPLE)))

#: Metadata artefak (sumber kebenaran nama model/status/toleransi).
#: Dipisahkan dari berkas contoh: contoh memuat angka per-mahasiswa, metadata
#: memuat identitas artefak. Keduanya harus sepakat.
_DEFAULT_METADATA = (
    Path(__file__).resolve().parents[3]
    / "Perbaikan"
    / "findmind-ml"
    / "models"
    / "forecast_metadata.json"
)
METADATA_PATH = Path(os.getenv("FINMIND_ML_METADATA", str(_DEFAULT_METADATA)))


def _load_example() -> dict:
    if not EXAMPLE_PATH.exists():
        raise SystemExit(
            f"Contoh respons tidak ditemukan di {EXAMPLE_PATH}. "
            "Jalankan uji ini dari repo yang memiliki findmind-ml bersebelahan."
        )
    return json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))


def _load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise SystemExit(
            f"Metadata artefak tidak ditemukan di {METADATA_PATH}. "
            "Set FINMIND_ML_METADATA bila repo ML berada di lokasi lain."
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def test_artifact_metadata_matches_example() -> None:
    """Identitas artefak di metadata harus sama dengan yang ada di contoh.

    Uji ini **boleh** gagal saat artefak dilatih ulang: itulah sinyalnya.
    Pesan kegagalan menyebutkan nilai mana yang berubah agar penyelarasan
    Backend mudah dilakukan.
    """
    metadata = _load_metadata()
    example_model = _load_example()["model"]

    expected_name = metadata["model"]["name"]
    expected_status = metadata["selection"]["status"]
    expected_beats = metadata["selection"]["ml_beats_baseline"]
    expected_tolerance = metadata["prediction"]["tolerance_nominal"]

    assert example_model["name"] == expected_name, (
        f"nama model di contoh ({example_model['name']!r}) tidak sama dengan "
        f"metadata ({expected_name!r})"
    )
    assert example_model["status"] == expected_status, example_model["status"]
    assert example_model["ml_beats_baseline"] is expected_beats, (
        example_model["ml_beats_baseline"]
    )
    assert example_model["tolerance_nominal"] == expected_tolerance, (
        example_model["tolerance_nominal"]
    )
    print(
        f"OK metadata: {expected_name} / {expected_status} / "
        f"beats_baseline={expected_beats} / tolerance={expected_tolerance}"
    )


def test_recommend_contract() -> None:
    envelope = _load_example()
    source = envelope["recommendations"][0]
    response = _parse_response(envelope, "recommendations")

    # Bagian kontrak: struktur & tipe. Nilai dibandingkan dengan berkas contoh
    # itu sendiri, bukan literal, sehingga pelatihan ulang artefak tidak
    # memecahkan uji ini selama bentuk responsnya tetap.
    assert response.schema_version == "1.0.0", response.schema_version
    assert response.model_info["name"] == source["model_name"]
    assert response.model_info["ml_beats_baseline"] is True
    assert len(response.predictions) == 5

    first = response.prediction
    assert first.student == "Aarav"
    assert first.status == STATUS_OK
    assert first.has_prediction
    assert first.predicted_total_expense_7d == source["predicted_total_expense_7d"]
    assert first.lower_bound == source["lower_bound"]
    assert first.upper_bound == source["upper_bound"]
    assert first.tolerance == source["tolerance"]
    assert first.recent_weekly_pace == source["recent_weekly_pace"]
    assert first.deviation_pct == source["deviation_pct"]
    assert first.level == source["level"]
    assert first.history_days == source["history_days"]
    assert first.clipped is False
    assert first.as_of is not None and first.as_of.isoformat() == source["as_of"]
    assert first.window_start.isoformat() == source["window_start"]
    assert first.window_end.isoformat() == source["window_end"]
    print("OK contract: seluruh field recommendations dipetakan")


def test_insufficient_history_normalisation() -> None:
    """``as_of``/``window_*`` string kosong harus menjadi ``None``."""
    envelope = _load_example()
    envelope["recommendations"] = [
        {
            "student": "Baru",
            "as_of": "",
            "window_start": "",
            "window_end": "",
            "horizon_days": 7,
            "method": "ml",
            "model_name": _load_metadata()["model"]["name"],
            "predicted_total_expense_7d": None,
            "lower_bound": None,
            "upper_bound": None,
            "tolerance": None,
            "model_status": "INSUFFICIENT_HISTORY",
            "usage_warning": None,
            "clipped": False,
            "notes": ["Riwayat kurang dari 28 hari."],
            "status": STATUS_INSUFFICIENT_HISTORY,
            "history_days": 12,
        }
    ]

    prediction = _parse_response(envelope, "recommendations").prediction

    assert prediction.status == STATUS_INSUFFICIENT_HISTORY
    assert prediction.as_of is None
    assert prediction.window_start is None
    assert prediction.window_end is None
    assert prediction.predicted_total_expense_7d is None
    assert prediction.has_prediction is False
    assert prediction.history_days == 12
    print("OK insufficient history: string kosong -> None, has_prediction False")


def test_predict_contract_without_rules() -> None:
    """``/predict`` tidak mengirim blok ``rules``; klien harus tetap jalan.

    Endpoint ini adalah subset ``/recommend``, sehingga pemanggil tidak boleh
    bergantung pada ``rules``/``level``/``recent_weekly_pace``.
    """
    envelope = _load_example()
    envelope.pop("rules", None)
    envelope["predictions"] = [
        {
            "student": entry["student"],
            "as_of": entry["as_of"],
            "window_start": entry["window_start"],
            "window_end": entry["window_end"],
            "horizon_days": entry["horizon_days"],
            "method": entry["method"],
            "model_name": entry["model_name"],
            "target_column": "total_expense",
            "predicted_total_expense_7d": entry["predicted_total_expense_7d"],
            "lower_bound": entry["lower_bound"],
            "upper_bound": entry["upper_bound"],
            "tolerance": entry["tolerance"],
            "model_status": entry["model_status"],
            "usage_warning": entry["usage_warning"],
            "clipped": entry["clipped"],
            "status": entry["status"],
            "history_days": entry["history_days"],
        }
        for entry in envelope.pop("recommendations")
    ]

    response = _parse_response(envelope, "predictions")
    first = response.prediction
    source = _load_example()["recommendations"][0]

    assert response.rules == {}, "blok rules memang tidak ada pada /predict"
    assert first.has_prediction
    assert first.predicted_total_expense_7d == source["predicted_total_expense_7d"]
    assert first.lower_bound == source["lower_bound"]
    assert first.upper_bound == source["upper_bound"]
    assert first.tolerance == source["tolerance"]
    assert first.target_column == "total_expense"
    # Field khusus rekomendasi tidak dikirim /predict.
    assert first.level is None
    assert first.recent_weekly_pace is None
    print("OK predict contract: tanpa rules/level, angka inti tetap terpetakan")


if __name__ == "__main__":
    test_artifact_metadata_matches_example()
    test_recommend_contract()
    test_insufficient_history_normalisation()
    test_predict_contract_without_rules()
    print("\nSEMUA UJI KONTRAK LULUS")
