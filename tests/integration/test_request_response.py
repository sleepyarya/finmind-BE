"""Uji **pengiriman request** dan **penerimaan response** antara kedua repo.

Berbeda dari ``tests/test_ml_adapter.py`` yang menguji satu fungsi, di sini
rantainya utuh: transaksi Backend → adapter → ``ml_client`` → HTTP (ditiru) →
``_parse_response``. Yang diperiksa adalah hal-hal yang hanya terlihat pada
sambungan:

- URL dan path yang benar-benar dipanggil (``/recommend``, bukan ``/predict``
  atau ``//recommend`` akibat garis miring ganda);
- body yang dikirim memuat ``student``, ``transactions``, dan ``as_of``;
- angka respons sampai ke pemanggil **tanpa pembulatan ulang** dan tanpa
  kehilangan ``lower_bound``/``upper_bound``/``tolerance``;
- blok ``rules`` dan ``usage_warning`` ikut terbawa agar UI dapat menjelaskan
  asal label, bukan sekadar menampilkannya.

Jalankan: ``python -m tests.integration.test_request_response``
"""

import os
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_integration_rr.db"
)
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"
os.environ["ML_SERVICE_MAX_RETRIES"] = "0"

import httpx  # noqa: E402

from app.config import settings  # noqa: E402
from app.services import ml_client  # noqa: E402
from tests.integration import ml_fixtures as fx  # noqa: E402

STUDENT = "2210512001"
AS_OF = date(2026, 11, 29)


def _transactions(student: str = STUDENT) -> list[dict]:
    return fx.canonical_payload_transactions(student=student, as_of=AS_OF)


def _call_recommend(handler) -> tuple[ml_client.MLResponse, list[dict]]:
    """Panggil ``recommend`` dengan transport tiruan; kembalikan hasil + rekaman."""
    recorder: list[dict] = []
    restore = fx.install_transport(
        fx.make_transport(handler=handler, recorder=recorder)
    )
    try:
        response = ml_client.recommend(
            student=STUDENT, transactions=_transactions(), as_of=AS_OF
        )
    finally:
        restore()
    return response, recorder


# =============================================================================
# 1. Pengiriman request
# =============================================================================
def test_request_targets_recommend_endpoint() -> None:
    """Klien memanggil ``POST {base}/recommend`` — satu garis miring, bukan dua."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _, recorder = _call_recommend(handler)

    assert len(recorder) == 1, recorder
    sent = recorder[0]
    assert sent["method"] == "POST", sent["method"]
    assert sent["path"] == ml_client.RECOMMEND_PATH == "/recommend", sent["path"]
    # Periksa garis miring ganda pada bagian path saja; skema "http://" memang
    # mengandung "//" sehingga pemeriksaan URL utuh akan selalu gagal.
    after_scheme = sent["url"].split("://", 1)[-1]
    assert "//" not in after_scheme, f"garis miring ganda pada URL: {sent['url']}"
    assert sent["path"] == "/recommend", sent["path"]
    expected = f"{settings.ml_service_base_url}{ml_client.RECOMMEND_PATH}"
    assert sent["url"] == expected, (sent["url"], expected)
    print(f"OK request: POST {sent['url']}")


def test_request_body_shape() -> None:
    """Body memuat ``student``, ``transactions[]``, ``as_of``, dan ``method``."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _, recorder = _call_recommend(handler)
    sent = recorder[0]["json"]

    assert sent is not None, "body bukan JSON yang sah"
    assert set(sent) == {"student", "transactions", "as_of", "method"}, sorted(sent)
    assert sent["student"] == STUDENT, sent["student"]
    assert sent["as_of"] == AS_OF.isoformat(), sent["as_of"]
    assert sent["method"] == ml_client.METHOD_ML, sent["method"]
    assert len(sent["transactions"]) == len(_transactions()), len(sent["transactions"])

    for row in sent["transactions"]:
        assert set(row) == set(ml_client.ML_TRANSACTION_COLUMNS), sorted(row)
    print(f"OK body: student={sent['student']}, {len(sent['transactions'])} transaksi")


def test_request_sends_json_content_type() -> None:
    """Body dikirim sebagai ``application/json`` agar dibaca Pydantic."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _, recorder = _call_recommend(handler)
    headers = {k.lower(): v for k, v in recorder[0]["headers"].items()}
    assert headers.get("content-type", "").startswith("application/json"), headers
    print(f"OK header: content-type={headers.get('content-type')}")


def test_request_transactions_within_as_of() -> None:
    """Tidak ada transaksi bertanggal masa depan yang ikut terkirim."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _, recorder = _call_recommend(handler)
    rows = recorder[0]["json"]["transactions"]
    assert fx.days_within_as_of(rows, AS_OF), "ada transaksi melewati as_of"
    print(f"OK jendela: seluruh {len(rows)} transaksi <= {AS_OF.isoformat()}")


# =============================================================================
# 2. Penerimaan response
# =============================================================================
def test_response_numbers_mapped_without_loss() -> None:
    """Seluruh angka pada contoh resmi sampai ke pemanggil apa adanya."""
    expected = fx.example_entry(0)
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    response, _ = _call_recommend(handler)
    prediction = response.prediction

    assert response.schema_version == "1.0.0", response.schema_version
    assert prediction.predicted_total_expense_7d == expected["predicted_total_expense_7d"]
    assert prediction.lower_bound == expected["lower_bound"]
    assert prediction.upper_bound == expected["upper_bound"]
    assert prediction.tolerance == expected["tolerance"]
    assert prediction.recent_weekly_pace == expected["recent_weekly_pace"]
    assert prediction.deviation_pct == expected["deviation_pct"]
    assert prediction.level == expected["level"]
    assert prediction.history_days == expected["history_days"]
    print(
        f"OK angka: proyeksi={prediction.predicted_total_expense_7d}, "
        f"rentang=[{prediction.lower_bound}, {prediction.upper_bound}]"
    )


def test_response_bounds_are_ordered() -> None:
    """``lower_bound <= prediksi <= upper_bound`` harus selalu benar."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    response, _ = _call_recommend(handler)
    prediction = response.prediction

    assert prediction.has_prediction, prediction.status
    assert prediction.lower_bound <= prediction.predicted_total_expense_7d, (
        prediction.lower_bound,
        prediction.predicted_total_expense_7d,
    )
    assert prediction.predicted_total_expense_7d <= prediction.upper_bound, (
        prediction.predicted_total_expense_7d,
        prediction.upper_bound,
    )
    print(
        f"OK urutan rentang: {prediction.lower_bound} <= "
        f"{prediction.predicted_total_expense_7d} <= {prediction.upper_bound}"
    )


def test_response_dates_parsed_to_date() -> None:
    """``as_of``/``window_*`` menjadi objek ``date``, bukan string mentah."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    response, _ = _call_recommend(handler)
    prediction = response.prediction

    assert isinstance(prediction.as_of, date), type(prediction.as_of)
    assert prediction.as_of == AS_OF, prediction.as_of
    assert isinstance(prediction.window_start, date), type(prediction.window_start)
    assert isinstance(prediction.window_end, date), type(prediction.window_end)
    assert prediction.window_start > prediction.as_of, "jendela harus setelah as_of"
    print(
        f"OK tanggal: as_of={prediction.as_of}, "
        f"window=[{prediction.window_start}, {prediction.window_end}]"
    )


def test_response_model_and_rules_blocks_forwarded() -> None:
    """Blok ``model`` dan ``rules`` terbawa untuk menjelaskan status & label."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)
    expected_model = fx.example_model_block()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    response, _ = _call_recommend(handler)

    assert response.model_info["name"] == expected_model["name"]
    assert response.model_info["status"] == expected_model["status"]
    assert response.model_info["ml_beats_baseline"] is expected_model["ml_beats_baseline"]
    assert response.rules["version"] == "1.0.0", response.rules
    assert response.rules["recent_window_days"] == 28, response.rules
    assert response.rules["level_rule"], "aturan label harus terbaca"
    print(
        f"OK blok model/rules: {response.model_info['name']}, "
        f"rules v{response.rules['version']}"
    )


def test_response_usage_warning_surfaced() -> None:
    """``usage_warning`` wajib terbaca — keputusan D3 pada sisi ML."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    response, _ = _call_recommend(handler)
    prediction = response.prediction

    assert prediction.model_status, "model_status tidak boleh kosong"
    assert prediction.usage_warning, "usage_warning tidak boleh hilang"
    assert "toleransi" in prediction.usage_warning.lower(), prediction.usage_warning
    print(f"OK peringatan: {prediction.usage_warning[:60]}...")


def test_predict_endpoint_also_supported() -> None:
    """``/predict`` (subset kontrak) tetap dapat dipanggil dan dipetakan."""
    body = fx.predict_body(student=STUDENT, as_of=AS_OF)
    recorder: list[dict] = []

    restore = fx.install_transport(
        fx.make_transport(status_code=200, body=body, recorder=recorder)
    )
    try:
        response = ml_client.predict(
            student=STUDENT, transactions=_transactions(), as_of=AS_OF
        )
    finally:
        restore()

    assert recorder[0]["path"] == "/predict", recorder[0]["path"]
    prediction = response.prediction
    assert prediction.target_column == "total_expense", prediction.target_column
    assert prediction.predicted_total_expense_7d is not None
    # Field khusus rekomendasi memang tidak dikirim /predict.
    assert prediction.level is None, prediction.level
    assert response.rules == {}, response.rules
    print("OK /predict: target_column dan angka inti terpetakan")


if __name__ == "__main__":
    test_request_targets_recommend_endpoint()
    test_request_body_shape()
    test_request_sends_json_content_type()
    test_request_transactions_within_as_of()
    test_response_numbers_mapped_without_loss()
    test_response_bounds_are_ordered()
    test_response_dates_parsed_to_date()
    test_response_model_and_rules_blocks_forwarded()
    test_response_usage_warning_surfaced()
    test_predict_endpoint_also_supported()
    print("\nSEMUA UJI REQUEST/RESPONSE LULUS")
