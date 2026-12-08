"""Uji kesesuaian **format data transaksi** dengan kontrak FinMind-ML.

Yang diperiksa adalah apa yang benar-benar keluar dari adapter Backend lalu
dikirim lewat HTTP, bukan objek tiruan buatan uji. Tiga hal yang paling mudah
salah dan paling mahal akibatnya:

1. **Jumlah kolom.** ``TransactionIn`` memakai ``extra="forbid"``, jadi satu
   kolom tambahan (mis. ``id`` atau ``jenis``) membuat seluruh permintaan
   ditolak ``422``.
2. **Satuan nominal.** Dataset latih ML memakai Rupiah penuh; pembagian 1000
   akan lolos tanpa galat tetapi menghasilkan prediksi yang jauh terlalu kecil.
3. **Domain kategori.** Hanya tujuh nilai resmi yang diterima; nama kategori
   Indonesia harus sudah dipetakan sebelum dikirim.

Jalankan: ``python -m tests.integration.test_transaction_format``
"""

import json
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_integration_format.db"
)

from app.services.category_mapping import ML_CATEGORIES, map_category  # noqa: E402
from app.services.ml_adapter import (  # noqa: E402
    MLAdapterError,
    build_ml_payload,
    to_ml_transaction,
)
from app.services.ml_client import ML_TRANSACTION_COLUMNS  # noqa: E402


class _User:
    """Pengguna tiruan: hanya ``nim`` yang dibaca adapter."""

    def __init__(self, nim: str, nama: str = "Budi") -> None:
        self.nim = nim
        self.nama = nama


class _Tx:
    """Transaksi tiruan dengan atribut yang sama seperti model ORM."""

    def __init__(
        self,
        tx_id: int,
        tanggal: date,
        kategori: str,
        nominal: float,
        user: "_User | None" = None,
    ) -> None:
        self.id = tx_id
        self.tanggal = tanggal
        self.kategori = kategori
        self.nominal = nominal
        self.jenis = "pengeluaran"
        self.user = user


def _history(nim: str, as_of: date, count: int = 45) -> list[_Tx]:
    """Riwayat pengeluaran yang menutupi seluruh kategori Backend."""
    user = _User(nim)
    categories = [
        "Makanan & Minuman",
        "Transportasi",
        "Kos & Utilitas",
        "Akademik & Buku",
        "Hiburan & Gaya Hidup",
        "Kesehatan",
        "Lainnya",
        "Kategori Buatan Sendiri",
    ]
    return [
        _Tx(
            tx_id=index + 1,
            tanggal=as_of - timedelta(days=index),
            kategori=categories[index % len(categories)],
            nominal=float(10_000 + index * 1_000),
            user=user,
        )
        for index in range(count)
    ]


# =============================================================================
# 1. Bentuk transaksi kiriman
# =============================================================================
def test_transaction_columns_match_contract() -> None:
    """Setiap transaksi tepat empat kolom, sama dengan ``ML_TRANSACTION_COLUMNS``."""
    as_of = date(2026, 11, 29)
    row = to_ml_transaction(_history("2210512001", as_of, 1)[0])

    assert set(row) == set(ML_TRANSACTION_COLUMNS), (
        f"kolom tidak sesuai kontrak: {sorted(row)} vs {sorted(ML_TRANSACTION_COLUMNS)}"
    )
    # ``extra="forbid"`` di sisi ML: kolom internal ORM tidak boleh ikut.
    for forbidden in ("id", "user_id", "jenis", "catatan", "created_at", "category_id"):
        assert forbidden not in row, f"kolom internal '{forbidden}' ikut terkirim"
    print(f"OK kolom transaksi = {sorted(row)}")


def test_transaction_value_types() -> None:
    """Tipe nilai sesuai ``TransactionIn``: date ISO, str, str, float."""
    as_of = date(2026, 11, 29)
    row = to_ml_transaction(_history("2210512001", as_of, 1)[0])

    assert isinstance(row["date"], str), type(row["date"])
    assert len(row["date"]) == 10 and row["date"].count("-") == 2, row["date"]
    # Format harus benar-benar dapat dibaca ``datetime.date`` di sisi ML.
    assert date.fromisoformat(row["date"]) == as_of, row["date"]

    assert isinstance(row["student"], str) and row["student"].strip(), row["student"]
    assert isinstance(row["category"], str) and row["category"], row["category"]
    assert isinstance(row["amount"], float), type(row["amount"])
    assert row["amount"] > 0, row["amount"]
    print(f"OK tipe nilai: date={row['date']}, amount={type(row['amount']).__name__}")


def test_no_amount_unit_conversion() -> None:
    """Nominal dikirim sebagai Rupiah penuh — tidak dibagi 1000 atau dibulatkan."""
    as_of = date(2026, 11, 29)
    transaction = _Tx(1, as_of, "Kos & Utilitas", 1_250_000.75, _User("2210512001"))

    row = to_ml_transaction(transaction)
    assert row["amount"] == 1_250_000.75, row["amount"]
    print(f"OK satuan: 1250000.75 dikirim apa adanya ({row['amount']})")


def test_student_is_nim_not_name() -> None:
    """``student`` memakai NIM (unik), bukan nama (bisa sama)."""
    as_of = date(2026, 11, 29)
    user = _User("2210512001", nama="Budi")
    transaction = _Tx(1, as_of, "Transportasi", 15_000.0, user)

    row = to_ml_transaction(transaction)
    assert row["student"] == "2210512001", row["student"]
    assert row["student"] != user.nama, "nama tidak boleh dipakai sebagai identitas"
    print("OK identitas: nim dipakai sebagai 'student'")


# =============================================================================
# 2. Pemetaan kategori
# =============================================================================
def test_categories_are_within_ml_domain() -> None:
    """Seluruh kategori hasil pemetaan berada di tujuh kategori resmi."""
    as_of = date(2026, 11, 29)
    bundle = build_ml_payload(
        _User("2210512001"), _history("2210512001", as_of), as_of=as_of
    )

    sent = {row["category"] for row in bundle.transactions}
    outside = sent - set(ML_CATEGORIES)
    assert not outside, f"kategori di luar domain ML: {outside}"
    print(f"OK domain kategori: {len(sent)} nilai, semuanya resmi")


def test_category_mapping_preserves_every_transaction() -> None:
    """Pemetaan kategori tidak boleh membuang transaksi apa pun."""
    as_of = date(2026, 11, 29)
    history = _history("2210512001", as_of)
    bundle = build_ml_payload(_User("2210512001"), history, as_of=as_of)

    assert bundle.audit.transaction_count == len(history), (
        bundle.audit.transaction_count,
        len(history),
    )
    assert bundle.audit.amounts_match, bundle.audit
    assert bundle.audit.payload_total == round(sum(t.nominal for t in history), 2)
    print(
        f"OK integritas: {bundle.audit.transaction_count} transaksi, "
        f"total {bundle.audit.payload_total}"
    )


def test_unknown_category_falls_back_without_data_loss() -> None:
    """Kategori tak dikenal jatuh ke penampung, nominalnya tetap terhitung."""
    as_of = date(2026, 11, 29)
    user = _User("2210512001")
    transaction = _Tx(1, as_of, "Zzz Tidak Dikenal Sama Sekali", 77_000.0, user)

    row = to_ml_transaction(transaction)
    assert row["category"] in ML_CATEGORIES, row["category"]
    assert row["amount"] == 77_000.0, row["amount"]

    bundle = build_ml_payload(user, [transaction], as_of=as_of)
    assert bundle.audit.fallback_categories, "kategori penampung harus tercatat"
    assert bundle.audit.payload_total == 77_000.0, bundle.audit
    print(
        f"OK fallback: '{row['category']}' dipakai, "
        f"nominal tetap {bundle.audit.payload_total}"
    )


def test_backend_seed_categories_all_mapped() -> None:
    """Setiap kategori bawaan ``app/seeder.py`` punya padanan yang sah."""
    seeded = [
        "Makanan & Minuman",
        "Transportasi",
        "Kos & Utilitas",
        "Akademik & Buku",
        "Hiburan & Gaya Hidup",
        "Kesehatan",
        "Lainnya",
    ]
    for name in seeded:
        mapped = map_category(name)
        assert mapped in ML_CATEGORIES, f"{name} -> {mapped} (di luar domain)"
    print(f"OK {len(seeded)} kategori bawaan terpetakan seluruhnya")


# =============================================================================
# 3. Nilai yang ditolak ML harus ditolak lebih awal
# =============================================================================
def test_negative_amount_rejected_locally() -> None:
    """Nominal negatif ditolak adapter, bukan menunggu ``422`` dari ML."""
    as_of = date(2026, 11, 29)
    transaction = _Tx(1, as_of, "Makanan & Minuman", -5_000.0, _User("2210512001"))

    try:
        to_ml_transaction(transaction)
    except MLAdapterError as error:
        assert "negatif" in str(error).lower(), error
        print(f"OK nominal negatif ditolak lokal: {error}")
        return
    raise AssertionError("nominal negatif seharusnya ditolak adapter")


def test_empty_history_never_sent() -> None:
    """Riwayat kosong tidak dikirim, agar ML tidak membaca CSV bawaannya."""
    try:
        build_ml_payload(_User("2210512001"), [], as_of=date(2026, 11, 29))
    except MLAdapterError as error:
        print(f"OK riwayat kosong ditolak sebelum dikirim: {error}")
        return
    raise AssertionError("riwayat kosong seharusnya ditolak sebelum dikirim")


def test_payload_survives_json_round_trip() -> None:
    """Payload harus dapat di-``json.dumps`` tanpa kehilangan tipe."""
    as_of = date(2026, 11, 29)
    bundle = build_ml_payload(
        _User("2210512001"), _history("2210512001", as_of), as_of=as_of
    )
    payload = {
        "student": bundle.student,
        "transactions": bundle.transactions,
        "as_of": as_of.isoformat(),
    }

    decoded = json.loads(json.dumps(payload))
    assert decoded["student"] == bundle.student
    assert len(decoded["transactions"]) == len(bundle.transactions)
    assert decoded["transactions"][0]["amount"] == bundle.transactions[0]["amount"]
    # Tanggal menjadi string, bukan objek date — persis yang diterima ML.
    assert isinstance(decoded["transactions"][0]["date"], str)
    print("OK payload tahan json.dumps/loads tanpa perubahan nilai")


if __name__ == "__main__":
    test_transaction_columns_match_contract()
    test_transaction_value_types()
    test_no_amount_unit_conversion()
    test_student_is_nim_not_name()
    test_categories_are_within_ml_domain()
    test_category_mapping_preserves_every_transaction()
    test_unknown_category_falls_back_without_data_loss()
    test_backend_seed_categories_all_mapped()
    test_negative_amount_rejected_locally()
    test_empty_history_never_sent()
    test_payload_survives_json_round_trip()
    print("\nSEMUA UJI FORMAT TRANSAKSI LULUS")
