"""Uji cepat adapter ML tanpa database maupun jaringan.

Jalankan: ``python -m tests.test_ml_adapter``
"""

from datetime import date, timedelta
from types import SimpleNamespace

from app.services.ml_adapter import MLAdapterError, build_ml_payload, to_ml_transaction


def _tx(day: date, category: str, nominal: float, user=None, tx_id: int = 1):
    return SimpleNamespace(
        id=tx_id,
        tanggal=day,
        kategori=category,
        nominal=nominal,
        user=user,
    )


def test_identity_and_shape() -> None:
    user = SimpleNamespace(nim="2210512001", nama="Budi")
    today = date(2026, 11, 29)
    row = to_ml_transaction(_tx(today, "Makanan & Minuman", 25000.0, user))

    assert row == {
        "date": "2026-11-29",
        "student": "2210512001",
        "category": "Food",
        "amount": 25000.0,
    }, row
    assert set(row) == {"date", "student", "category", "amount"}
    print("OK identity/shape: nim dipakai sebagai student, 4 kolom saja")


def test_amount_sums_preserved() -> None:
    """Uji wajib: total nominal yang dikirim == total di database."""
    user = SimpleNamespace(nim="2210512002", nama="Sari")
    today = date(2026, 11, 29)
    transactions = [
        _tx(today - timedelta(days=i), kategori, nominal, user, tx_id=i + 1)
        for i, (kategori, nominal) in enumerate(
            [
                ("Makanan & Minuman", 15000.0),
                ("Transportasi", 8000.0),
                ("Kos & Utilitas", 1200000.0),
                ("Akademik & Buku", 45000.0),
                ("Lainnya", 5000.0),
                ("Kategori Karangan", 12000.0),
            ]
        )
    ]

    bundle = build_ml_payload(user, transactions, as_of=today)
    db_total = round(sum(t.nominal for t in transactions), 2)

    assert bundle.audit.amounts_match, bundle.audit
    assert bundle.audit.payload_total == db_total, (bundle.audit, db_total)
    assert bundle.audit.transaction_count == len(transactions)
    assert all(row["category"] in {
        "Food", "Transport", "Clothing", "Utilities",
        "Entertainment", "Medical", "Stationery",
    } for row in bundle.transactions)
    print(f"OK integrity: payload_total == db_total == {db_total}")


def test_window_clipping() -> None:
    user = SimpleNamespace(nim="2210512003", nama="Andi")
    today = date(2026, 11, 29)
    old = _tx(today - timedelta(days=400), "Makanan & Minuman", 999.0, user)
    new = _tx(today - timedelta(days=3), "Makanan & Minuman", 100.0, user, tx_id=2)

    bundle = build_ml_payload(user, [old, new], as_of=today)
    assert bundle.audit.transaction_count == 1
    assert bundle.audit.payload_total == 100.0
    assert bundle.audit.clamped_total, "transaksi lama harus terdeteksi terpotong"
    print("OK window: transaksi >180 hari dipotong dan dilaporkan")


def test_empty_history_rejected() -> None:
    user = SimpleNamespace(nim="2210512004", nama="Rina")
    try:
        build_ml_payload(user, [], as_of=date(2026, 11, 29))
    except MLAdapterError as error:
        print(f"OK empty history ditolak: {error}")
        return
    raise AssertionError("riwayat kosong seharusnya ditolak")


if __name__ == "__main__":
    test_identity_and_shape()
    test_amount_sums_preserved()
    test_window_clipping()
    test_empty_history_rejected()
    print("\nSEMUA UJI ADAPTER LULUS")
