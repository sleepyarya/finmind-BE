"""Regression test untuk kontrak ``category_predictions`` pada endpoint budget.

Latar belakang: ``_build_category_breakdown`` menyimpan **objek**
``{month, total_actual, total_projected, breakdown, by_category}`` ke kolom
``category_predictions``, sementara ``BudgetPredictionOut`` sempat dideklarasikan
sebagai ``list[dict[str, Any]]``. Akibatnya Pydantic menolak setiap baris yang
sudah ada dan ``GET/POST/PUT /api/budgets*`` membalas HTTP 500.

Berkas ini mengunci tiga hal:

1. Kontrak respons: ``category_predictions`` adalah objek, dan daftar per
   kategori tersedia di kunci ``breakdown`` (tidak ada data yang hilang).
2. Tidak ada endpoint budget yang membalas 5xx Ã¢â‚¬â€ baik untuk baris baru maupun
   baris lama berbentuk ``list``/``NULL`` yang tersimpan sebelum perbaikan.
3. Data JSON di database tidak diubah oleh serialisasi.

``DATABASE_URL`` harus diset **sebelum** ``app.database`` diimpor.

Jalankan: ``python -m tests.test_budget_api_contract``
"""

import os
import tempfile
import warnings

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_budget_api_contract.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
# ML tetap nonaktif: tes ini menguji kontrak respons, bukan proyeksi.
os.environ["ML_SERVICE_ENABLED"] = "false"

# Starlette menandai pemakaian httpx pada TestClient sebagai deprecated. Itu
# peringatan pustaka pihak ketiga, bukan masalah kode aplikasi; dibungkam agar
# log suite tetap bersih.
warnings.filterwarnings(
    "ignore", message=".*Using `httpx` with `starlette.testclient`.*"
)

from datetime import date, timedelta  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.budget_prediction import BudgetPrediction  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User  # noqa: E402
from app.schemas.budget import BudgetPredictionOut  # noqa: E402
from app.security import create_access_token, hash_password  # noqa: E402

MONTH = "2026-12"


def _reset_db() -> None:
    from app import models  # noqa: F401  (register all models)

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def _make_user(db, nim: str = "2210512101") -> User:
    user = User(
        nim=nim,
        nama="Rani",
        password_hash=hash_password("rahasia123"),
        role="mahasiswa",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _seed_expenses(db, user: User) -> None:
    """Beberapa pengeluaran bulan ini agar rincian kategori tidak kosong."""
    first_day = date.today().replace(day=1)
    for kategori, nominal in (
        ("Makanan & Minuman", 45000.0),
        ("Transportasi", 18000.0),
        ("Kos & Utilitas", 900000.0),
    ):
        db.add(
            Transaction(
                user_id=user.id,
                kategori=kategori,
                nominal=nominal,
                tanggal=max(first_day, date.today() - timedelta(days=1)),
                jenis=TransactionType.PENGELUARAN.value,
            )
        )
    db.commit()


def _client_for(user: User) -> TestClient:
    token = create_access_token(subject=user.nim, role=user.role, user_id=user.id)
    client = TestClient(app, raise_server_exceptions=False)
    client.headers.update({"Authorization": f"Bearer {token}"})
    return client


def _assert_payload(payload: dict, context: str) -> None:
    """Bentuk kontrak yang harus dipenuhi setiap respons budget."""
    value = payload.get("category_predictions")
    assert isinstance(value, dict), (
        f"{context}: category_predictions harus objek, bukan {type(value).__name__}"
    )
    # Kunci turunan tetap tersedia sehingga tidak ada data yang hilang.
    for key in ("breakdown", "by_category", "month", "total_actual", "total_projected"):
        assert key in value, f"{context}: kunci '{key}' hilang dari category_predictions"
    assert isinstance(value["breakdown"], list), f"{context}: breakdown harus list"
    assert isinstance(value["by_category"], dict), f"{context}: by_category harus objek"


# ---------------------------------------------------------------------------
# 1. Skema: deklarasi tipe sesuai bentuk data yang disimpan
# ---------------------------------------------------------------------------


def test_schema_declares_dict() -> None:
    """``BudgetPredictionOut.category_predictions`` harus ``dict[str, Any]``."""
    import typing

    annotation = BudgetPredictionOut.model_fields["category_predictions"].annotation
    origin = typing.get_origin(annotation)
    assert origin is dict, (
        "category_predictions harus dict[str, Any] agar sesuai bentuk yang "
        f"disimpan; ditemukan {annotation}"
    )
    print(f"OK skema mendeklarasikan {annotation}")


# ---------------------------------------------------------------------------
# 2. Endpoint budget tidak boleh 5xx
# ---------------------------------------------------------------------------


def test_get_budgets_list_not_500() -> None:
    """``GET /api/budgets`` mengembalikan 200 dan kontrak yang benar."""
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        response = client.get("/api/budgets")
        assert response.status_code == 200, (
            f"GET /api/budgets -> {response.status_code}: {response.text[:400]}"
        )
        body = response.json()
        assert isinstance(body, list), "respons daftar harus berupa list"
        for item in body:
            _assert_payload(item, "GET /api/budgets")
        print(f"OK GET /api/budgets -> 200 ({len(body)} baris)")
    finally:
        db.close()


def test_get_budget_by_month_not_500() -> None:
    """``GET /api/budgets/{periode_bulan}`` mengembalikan 200."""
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        response = client.get(f"/api/budgets/{MONTH}")
        assert response.status_code == 200, (
            f"GET /api/budgets/{MONTH} -> {response.status_code}: {response.text[:400]}"
        )
        _assert_payload(response.json(), f"GET /api/budgets/{MONTH}")
        print(f"OK GET /api/budgets/{MONTH} -> 200")
    finally:
        db.close()


def test_post_budget_not_500() -> None:
    """``POST /api/budgets`` mengembalikan 200 (bukan 500)."""
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        response = client.post(
            "/api/budgets",
            json={"periode_bulan": MONTH, "monthly_budget": 1_500_000},
        )
        assert response.status_code == 200, (
            f"POST /api/budgets -> {response.status_code}: {response.text[:400]}"
        )
        payload = response.json()
        _assert_payload(payload, "POST /api/budgets")
        assert float(payload["monthly_budget"]) == 1_500_000.0
        print("OK POST /api/budgets -> 200")
    finally:
        db.close()


def test_put_budget_not_500() -> None:
    """``PUT /api/budgets/{periode_bulan}`` mengembalikan 200 (bukan 500)."""
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        # Buat dulu agar PUT memperbarui baris yang sudah ada.
        created = client.post(
            "/api/budgets",
            json={"periode_bulan": MONTH, "monthly_budget": 1_000_000},
        )
        assert created.status_code == 200, created.text[:400]

        response = client.put(
            f"/api/budgets/{MONTH}", json={"monthly_budget": 2_250_000}
        )
        assert response.status_code == 200, (
            f"PUT /api/budgets/{MONTH} -> {response.status_code}: {response.text[:400]}"
        )
        payload = response.json()
        _assert_payload(payload, f"PUT /api/budgets/{MONTH}")
        assert float(payload["monthly_budget"]) == 2_250_000.0
        print(f"OK PUT /api/budgets/{MONTH} -> 200")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Baris lama berbentuk lain tidak boleh menjatuhkan endpoint
# ---------------------------------------------------------------------------


def _set_category_predictions(user_id: int, value) -> int:
    """Paksa isi kolom JSON menjadi bentuk warisan (list / NULL)."""
    db = SessionLocal()
    try:
        row = (
            db.query(BudgetPrediction)
            .filter(BudgetPrediction.user_id == user_id)
            .order_by(BudgetPrediction.periode_bulan.desc())
            .first()
        )
        assert row is not None, "baris budget belum ada; jalankan POST lebih dulu"
        row.category_predictions = value
        db.commit()
        return row.id
    finally:
        db.close()


def test_legacy_list_payload_does_not_500() -> None:
    """Baris yang terlanjur tersimpan sebagai list tetap dapat dibaca (200).

    Catatan: ``GET /api/budgets/{bulan}`` melakukan sinkronisasi, sehingga kolom
    ``category_predictions`` memang ditulis ulang dengan rincian terbaru. Yang
    diuji di sini adalah **endpoint tidak gagal** ketika membaca baris berbentuk
    list, bukan pelestarian isi lamanya.
    """
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        created = client.post(
            "/api/budgets",
            json={"periode_bulan": MONTH, "monthly_budget": 1_200_000},
        )
        assert created.status_code == 200, created.text[:400]

        # Simulasikan data lama: kolom berisi daftar saja.
        legacy_list = [
            {"kategori": "Makanan & Minuman", "actual_expense": 45000.0,
             "predicted_expense": 50000.0, "share_percent": 4.7}
        ]
        _set_category_predictions(user.id, legacy_list)

        response = client.get(f"/api/budgets/{MONTH}")
        assert response.status_code == 200, (
            f"baris berbentuk list membuat endpoint gagal: {response.text[:400]}"
        )
        _assert_payload(response.json(), "GET (baris list warisan)")
        print("OK baris berbentuk list -> 200")
    finally:
        db.close()


def test_legacy_list_normalized_without_sync() -> None:
    """Validasi skema: list warisan dinormalkan ke ``{'breakdown': [...]}``.

    Diuji langsung pada skema agar tidak bergantung pada sinkronisasi endpoint,
    sekaligus membuktikan isi daftar tidak hilang saat dinormalkan.
    """
    legacy_list = [{"kategori": "Transportasi", "actual_expense": 18000.0}]
    row = BudgetPrediction(
        id=1,
        user_id=1,
        periode_bulan=MONTH,
        monthly_budget=1_000_000.0,
        current_expense=18_000.0,
        ml_predicted_expense=18_000.0,
        projected_7d_expense=None,
        real_remaining_budget=982_000.0,
        projected_end_balance=982_000.0,
        risk_status="safe",
        prediction_state="never",
        category_predictions=legacy_list,
    )
    payload = BudgetPredictionOut.model_validate(row)
    assert payload.category_predictions == {"breakdown": legacy_list}, (
        "list warisan harus dibungkus menjadi {'breakdown': [...]} tanpa "
        f"mengubah isinya; ditemukan {payload.category_predictions}"
    )
    # Kolom di database tidak ikut diubah oleh serialisasi.
    assert row.category_predictions == legacy_list
    print("OK list warisan dinormalkan tanpa mengubah isi maupun kolom")



def test_null_payload_does_not_500() -> None:
    """Baris dengan ``category_predictions`` NULL tetap dapat dibaca (200).

    ``GET /api/budgets/{bulan}`` melakukan sinkronisasi sehingga kolomnya
    ditulis ulang; yang diuji adalah endpoint tidak gagal saat membaca NULL.
    Normalisasi NULL -> ``{}`` diuji terpisah pada level skema di bawah.
    """
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        created = client.post(
            "/api/budgets",
            json={"periode_bulan": MONTH, "monthly_budget": 800_000},
        )
        assert created.status_code == 200, created.text[:400]
        _set_category_predictions(user.id, None)

        response = client.get(f"/api/budgets/{MONTH}")
        assert response.status_code == 200, (
            f"baris NULL membuat endpoint gagal: {response.text[:400]}"
        )
        _assert_payload(response.json(), "GET (baris NULL warisan)")
        print("OK baris category_predictions NULL -> 200")
    finally:
        db.close()


def test_null_normalized_to_empty_object() -> None:
    """Validasi skema: ``None`` dinormalkan menjadi objek kosong."""
    row = BudgetPrediction(
        id=2,
        user_id=1,
        periode_bulan=MONTH,
        monthly_budget=800_000.0,
        current_expense=0.0,
        ml_predicted_expense=0.0,
        real_remaining_budget=800_000.0,
        projected_end_balance=800_000.0,
        risk_status="safe",
        prediction_state="never",
        category_predictions=None,
    )
    payload = BudgetPredictionOut.model_validate(row)
    assert payload.category_predictions == {}, (
        f"None harus dinormalkan menjadi {{}}; ditemukan {payload.category_predictions}"
    )
    print("OK category_predictions None -> {}")



def test_serialization_does_not_mutate_stored_json() -> None:
    """Serialisasi tidak boleh mengubah isi JSON di database."""
    _reset_db()
    db = SessionLocal()
    try:
        user = _make_user(db)
        _seed_expenses(db, user)
        client = _client_for(user)

        created = client.post(
            "/api/budgets",
            json={"periode_bulan": MONTH, "monthly_budget": 1_400_000},
        )
        assert created.status_code == 200, created.text[:400]

        def _stored():
            session = SessionLocal()
            try:
                row = (
                    session.query(BudgetPrediction)
                    .filter(BudgetPrediction.user_id == user.id)
                    .order_by(BudgetPrediction.periode_bulan.desc())
                    .first()
                )
                return dict(row.category_predictions or {})
            finally:
                session.close()

        before = _stored()
        assert before, "category_predictions seharusnya terisi setelah POST"

        assert client.get(f"/api/budgets/{MONTH}").status_code == 200
        assert client.get("/api/budgets").status_code == 200

        after = _stored()
        assert before == after, (
            "isi JSON di database berubah oleh serialisasi:\n"
            f"  sebelum={before}\n  sesudah={after}"
        )
        print("OK isi JSON di database tidak berubah oleh serialisasi")
    finally:
        db.close()


def main() -> int:
    tests = [
        test_schema_declares_dict,
        test_get_budgets_list_not_500,
        test_get_budget_by_month_not_500,
        test_post_budget_not_500,
        test_put_budget_not_500,
        test_legacy_list_payload_does_not_500,
        test_legacy_list_normalized_without_sync,
        test_null_payload_does_not_500,
        test_null_normalized_to_empty_object,
        test_serialization_does_not_mutate_stored_json,
    ]
    for test in tests:
        test()
    print(f"\n{len(tests)} tes kontrak endpoint budget lulus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
