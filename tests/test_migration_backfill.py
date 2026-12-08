"""Regression test untuk SQL migrasi ``001_add_prediction_freshness.sql``.

Yang diuji bukan PostgreSQL itu sendiri (tidak tersedia di lingkungan ini),
melainkan **semantik klasifikasi backfill** yang ada di dalam berkas migrasi:

1. Kriteria bukti snapshot tidak boleh memakai ``ml_predicted_expense`` atau
   ``model_status``.
2. Setiap skenario backfill menghasilkan state yang benar:
   - placeholder (``ml_predicted_expense == current_expense``,
     ``projected_7d_expense`` NULL) -> ``never``
   - ``projected_7d_expense = 0`` (model menjawab, nilainya nol) -> ``stale``
   - snapshot lama dengan ``model_status = 'ML_DISABLED'`` -> ``stale``
   - pengeluaran positif tanpa bukti snapshot -> ``never``
3. Tidak ada baris lama yang otomatis menjadi ``fresh``.
4. Kolom uang tidak berubah sama sekali.

Predikat ``WHERE`` diambil langsung dari berkas SQL (bukan disalin manual),
lalu dieksekusi terhadap tabel sementara lewat SQLite. Dengan begitu tes ini
gagal bila SQL migrasi diubah tanpa memperbarui aturannya.

Jalankan: ``python -m tests.test_migration_backfill``
"""

import os
import re
import tempfile
from pathlib import Path

_DB = os.path.join(tempfile.gettempdir(), "finmind_migration_backfill.db")
if os.path.exists(_DB):
    os.remove(_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_DB}"

from sqlalchemy import text  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402

MIGRATION = (
    Path(__file__).resolve().parents[1] / "migrations" / "001_add_prediction_freshness.sql"
)

#: Kolom yang boleh dipakai sebagai bukti snapshot (turunan model).
EVIDENCE_COLUMNS = ("projected_7d_expense", "lower_bound", "upper_bound", "tolerance")

#: Kolom yang TIDAK boleh dipakai sebagai bukti tunggal.
FORBIDDEN_EVIDENCE = ("ml_predicted_expense", "model_status")


def _migration_sql() -> str:
    return MIGRATION.read_text(encoding="utf-8")


def _backfill_predicate() -> str:
    """Ambil predikat ``WHERE`` dari UPDATE backfill -> 'stale'.

    Mengembalikan bagian di dalam tanda kurung setelah
    ``prediction_state IS NULL AND`` untuk blok UPDATE yang menetapkan 'stale'.
    """
    sql = _migration_sql()
    match = re.search(
        r"UPDATE\s+budgets_predictions\s+SET\s+prediction_state\s*=\s*'stale'\s+"
        r"WHERE\s+prediction_state\s+IS\s+NULL\s+AND\s*\((.+?)\);",
        sql,
        re.IGNORECASE | re.DOTALL,
    )
    assert match, "UPDATE backfill 'stale' tidak ditemukan di berkas migrasi"
    body = re.sub(r"--[^\n]*", "", match.group(1))
    return " ".join(body.split())


def _create_legacy_table(db) -> None:
    """Tabel tiruan bentuk PRA-migrasi (tanpa kolom kesegaran)."""
    Base.metadata.create_all(bind=engine)  # tabel users (target FK)
    db.execute(text("DROP TABLE IF EXISTS budgets_predictions"))
    db.execute(
        text(
            """
            CREATE TABLE budgets_predictions (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id               INTEGER,
                periode_bulan         VARCHAR(7) NOT NULL,
                monthly_budget        NUMERIC(14,2) NOT NULL DEFAULT 0,
                current_expense       NUMERIC(14,2) NOT NULL DEFAULT 0,
                ml_predicted_expense  NUMERIC(14,2) NOT NULL DEFAULT 0,
                projected_7d_expense  NUMERIC(14,2),
                lower_bound           NUMERIC(14,2),
                upper_bound           NUMERIC(14,2),
                tolerance             NUMERIC(14,2),
                model_status          VARCHAR(30),
                real_remaining_budget NUMERIC(14,2) NOT NULL DEFAULT 0,
                projected_end_balance NUMERIC(14,2) NOT NULL DEFAULT 0,
                risk_status           VARCHAR(20) NOT NULL DEFAULT 'safe'
            )
            """
        )
    )
    db.commit()


def _insert_legacy(db, **cols) -> int:
    """Sisipkan satu baris bentuk lama, kembalikan id-nya."""
    defaults = {
        "user_id": 1,
        "periode_bulan": "2026-11",
        "monthly_budget": 2_000_000.0,
        "current_expense": 0.0,
        "ml_predicted_expense": 0.0,
        "projected_7d_expense": None,
        "lower_bound": None,
        "upper_bound": None,
        "tolerance": None,
        "model_status": None,
        "real_remaining_budget": 2_000_000.0,
        "projected_end_balance": 2_000_000.0,
        "risk_status": "safe",
    }
    defaults.update(cols)
    names = ", ".join(defaults)
    binds = ", ".join(f":{name}" for name in defaults)
    db.execute(
        text(f"INSERT INTO budgets_predictions ({names}) VALUES ({binds})"), defaults
    )
    db.commit()
    return db.execute(text("SELECT MAX(id) FROM budgets_predictions")).scalar_one()


def _apply_add_columns(db) -> None:
    """Jalankan bagian A migrasi (ADD COLUMN) dalam dialek SQLite."""
    for ddl in (
        "ALTER TABLE budgets_predictions ADD COLUMN prediction_state VARCHAR(10)",
        "ALTER TABLE budgets_predictions ADD COLUMN prediction_basis_expense NUMERIC(14,2)",
        "ALTER TABLE budgets_predictions ADD COLUMN prediction_basis_budget NUMERIC(14,2)",
        "ALTER TABLE budgets_predictions ADD COLUMN prediction_synced_at TIMESTAMP",
    ):
        db.execute(text(ddl))
    db.commit()


def _run_backfill(db) -> None:
    """Jalankan dua UPDATE backfill persis seperti migrasi (dialek SQLite)."""
    predicate = _backfill_predicate()
    db.execute(
        text(
            "UPDATE budgets_predictions SET prediction_state = 'stale' "
            f"WHERE prediction_state IS NULL AND ({predicate})"
        )
    )
    db.execute(
        text(
            "UPDATE budgets_predictions SET prediction_state = 'never' "
            "WHERE prediction_state IS NULL"
        )
    )
    db.commit()


def _state(db, row_id: int) -> str:
    return db.execute(
        text("SELECT prediction_state FROM budgets_predictions WHERE id = :i"),
        {"i": row_id},
    ).scalar_one()


def _money_snapshot(db) -> tuple:
    """Checksum seluruh kolom uang, membuktikan tidak ada yang berubah."""
    return db.execute(
        text(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(monthly_budget), 0),
                   COALESCE(SUM(current_expense), 0),
                   COALESCE(SUM(ml_predicted_expense), 0),
                   COALESCE(SUM(projected_7d_expense), 0),
                   COALESCE(SUM(lower_bound), 0),
                   COALESCE(SUM(upper_bound), 0),
                   COALESCE(SUM(tolerance), 0),
                   COALESCE(SUM(real_remaining_budget), 0),
                   COALESCE(SUM(projected_end_balance), 0)
            FROM budgets_predictions
            """
        )
    ).one()


# ---------------------------------------------------------------------------
# 1. Kriteria bukti di berkas SQL
# ---------------------------------------------------------------------------


def test_predicate_uses_model_derived_columns() -> None:
    """Predikat hanya boleh memakai kolom turunan model."""
    predicate = _backfill_predicate()
    for column in EVIDENCE_COLUMNS:
        assert column in predicate, f"kriteria bukti kehilangan kolom {column}"
    print("OK predikat memakai seluruh kolom bukti turunan model")


def test_predicate_rejects_forbidden_columns() -> None:
    """``ml_predicted_expense`` dan ``model_status`` tidak boleh jadi bukti."""
    predicate = _backfill_predicate()
    for column in FORBIDDEN_EVIDENCE:
        assert column not in predicate, (
            f"{column} tidak boleh dipakai sebagai bukti snapshot: "
            "kolom itu terisi pada baris placeholder"
        )
    print("OK predikat tidak memakai ml_predicted_expense / model_status")


def test_no_backfill_assigns_fresh() -> None:
    """Tidak ada UPDATE backfill yang menetapkan 'fresh'."""
    sql = _migration_sql()
    updates = re.findall(
        r"UPDATE\s+budgets_predictions\s+SET\s+(.+?)\s+WHERE",
        sql,
        re.IGNORECASE | re.DOTALL,
    )
    assert updates, "tidak ada UPDATE backfill yang ditemukan"
    for block in updates:
        assert "'fresh'" not in block.lower(), "backfill tidak boleh menghasilkan 'fresh'"
    print(f"OK {len(updates)} UPDATE backfill tidak pernah menetapkan 'fresh'")


# ---------------------------------------------------------------------------
# 2. Skenario klasifikasi backfill
# ---------------------------------------------------------------------------


def test_placeholder_row_becomes_never() -> None:
    """Baris tanpa prediksi ML: ml_pred == current_expense, 7d NULL -> never."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        row = _insert_legacy(
            db,
            current_expense=35000.0,
            ml_predicted_expense=35000.0,  # menyalin realisasi
            projected_7d_expense=None,
            model_status="ML_DISABLED",
        )
        _apply_add_columns(db)
        _run_backfill(db)
        assert _state(db, row) == "never", (
            "baris placeholder tidak boleh dianggap punya snapshot meski "
            "ml_predicted_expense > 0"
        )
        print("OK placeholder (ml_pred == current_expense) -> never")
    finally:
        db.close()


def test_zero_projected_7d_is_evidence() -> None:
    """``projected_7d_expense = 0`` adalah keluaran model -> tetap bukti."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        row = _insert_legacy(
            db,
            current_expense=100000.0,
            ml_predicted_expense=100000.0,
            projected_7d_expense=0.0,  # model menjawab: nol, bukan NULL
            model_status="OK",
        )
        _apply_add_columns(db)
        _run_backfill(db)
        assert _state(db, row) == "stale", (
            "projected_7d_expense = 0 harus dikenali sebagai snapshot "
            "(NOT NULL berarti model menjawab)"
        )
        print("OK projected_7d_expense = 0 -> stale")
    finally:
        db.close()


def test_snapshot_with_ml_disabled_status_becomes_stale() -> None:
    """Snapshot utuh yang statusnya ditimpa 'ML_DISABLED' -> tetap stale."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        row = _insert_legacy(
            db,
            current_expense=500000.0,
            ml_predicted_expense=2835000.0,
            projected_7d_expense=700000.0,
            lower_bound=650000.0,
            upper_bound=760000.0,
            tolerance=127223.14,
            model_status="ML_DISABLED",  # ditimpa kode versi lama
        )
        _apply_add_columns(db)
        _run_backfill(db)
        assert _state(db, row) == "stale", (
            "bukti snapshot tersedia; label model_status tidak boleh meniadakannya"
        )
        print("OK snapshot + model_status='ML_DISABLED' -> stale")
    finally:
        db.close()


def test_positive_expense_without_evidence_is_never() -> None:
    """Pengeluaran positif tanpa bukti snapshot tidak boleh jadi stale."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        row = _insert_legacy(
            db,
            current_expense=1_750_000.0,  # pengeluaran besar
            ml_predicted_expense=1_750_000.0,
            projected_7d_expense=None,
            lower_bound=None,
            upper_bound=None,
            tolerance=None,
            model_status="ML_DISABLED",
        )
        _apply_add_columns(db)
        _run_backfill(db)
        assert _state(db, row) == "never", "pengeluaran positif bukan bukti snapshot"
        print("OK pengeluaran positif tanpa bukti -> never")
    finally:
        db.close()


def test_partial_bounds_are_evidence() -> None:
    """Satu kolom bukti saja (mis. hanya lower_bound) sudah cukup."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        row = _insert_legacy(
            db,
            current_expense=200000.0,
            ml_predicted_expense=900000.0,
            projected_7d_expense=None,
            lower_bound=850000.0,  # satu-satunya bukti
            model_status=None,
        )
        _apply_add_columns(db)
        _run_backfill(db)
        assert _state(db, row) == "stale"
        print("OK bukti parsial (hanya lower_bound) -> stale")
    finally:
        db.close()


def test_no_row_becomes_fresh() -> None:
    """Seluruh kombinasi tidak boleh menghasilkan 'fresh'."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        ids = [
            _insert_legacy(db, current_expense=0.0, ml_predicted_expense=0.0),
            _insert_legacy(db, current_expense=50000.0, ml_predicted_expense=50000.0),
            _insert_legacy(db, current_expense=50000.0, projected_7d_expense=10000.0),
            _insert_legacy(db, model_status="OK"),
        ]
        _apply_add_columns(db)
        _run_backfill(db)
        states = [_state(db, i) for i in ids]
        assert "fresh" not in states, f"tidak boleh ada baris lama yang fresh: {states}"
        assert all(s in ("never", "stale") for s in states), states
        print(f"OK tidak ada 'fresh' pada backfill: {states}")
    finally:
        db.close()


def test_money_columns_unchanged() -> None:
    """Backfill hanya menyentuh prediction_state, bukan kolom uang."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        for _ in range(4):
            _insert_legacy(
                db,
                current_expense=35000.0,
                ml_predicted_expense=2835000.0,
                projected_7d_expense=700000.0,
                lower_bound=650000.0,
                upper_bound=760000.0,
                tolerance=127223.14,
            )
        _apply_add_columns(db)
        before = _money_snapshot(db)
        _run_backfill(db)
        after = _money_snapshot(db)
        assert before == after, (
            "kolom uang berubah oleh backfill:\n"
            f"  sebelum={before}\n  sesudah={after}"
        )
        print("OK seluruh kolom uang identik sebelum/sesudah backfill")
    finally:
        db.close()


def test_backfill_is_idempotent() -> None:
    """Menjalankan backfill dua kali tidak mengubah hasil."""
    db = SessionLocal()
    try:
        _create_legacy_table(db)
        ids = [
            _insert_legacy(db, current_expense=35000.0, ml_predicted_expense=35000.0),
            _insert_legacy(db, current_expense=50000.0, projected_7d_expense=0.0),
        ]
        _apply_add_columns(db)
        _run_backfill(db)
        first = [_state(db, i) for i in ids]
        _run_backfill(db)
        second = [_state(db, i) for i in ids]
        assert first == second, f"backfill tidak idempoten: {first} -> {second}"
        print(f"OK backfill idempoten: {first}")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Sifat berkas migrasi
# ---------------------------------------------------------------------------


def _migration_statements() -> str:
    """Isi berkas migrasi tanpa komentar ``--`` (agar urutan SQL teruji, bukan prosa)."""
    sql = _migration_sql()
    return "\n".join(re.sub(r"--[^\n]*", "", line) for line in sql.splitlines())


def test_required_sections_present() -> None:
    """Bagian A-E wajib ada agar urutan ADD->BACKFILL->NOT NULL->CHECK terjaga."""
    sql = _migration_sql()
    for marker in (
        "ADD COLUMN IF NOT EXISTS prediction_state",
        "SET NOT NULL",
        "ck_budgets_prediction_state",
        "ck_budgets_never_has_no_snapshot",
        "ROLLBACK",
    ):
        assert marker in sql, f"berkas migrasi kehilangan penanda: {marker}"

    # Urutan diuji pada pernyataan SQL saja: komentar bagian atas menyebut
    # "SET NOT NULL" sebagai prosa, sehingga tidak boleh ikut dihitung.
    statements = _migration_statements()
    add_at = statements.index("ADD COLUMN IF NOT EXISTS prediction_state")
    not_null_at = statements.index("ALTER COLUMN prediction_state SET NOT NULL")
    check_at = statements.index("ADD CONSTRAINT ck_budgets_prediction_state")
    assert add_at < not_null_at, "ADD COLUMN harus sebelum SET NOT NULL"
    assert not_null_at < check_at, "SET NOT NULL harus sebelum CHECK constraint"
    print("OK bagian A-E lengkap dan urutannya benar")


def test_add_column_is_idempotent_syntax() -> None:
    """Setiap ADD COLUMN aktif memakai IF NOT EXISTS (aman dijalankan ulang)."""
    # Hanya pernyataan aktif yang diuji. Catatan SQLite di bagian bawah berkas
    # memang memakai ADD COLUMN tanpa IF NOT EXISTS (SQLite tidak mendukungnya)
    # dan seluruhnya dikomentari.
    sql = _migration_statements()
    adds = re.findall(
        r"ALTER\s+TABLE\s+budgets_predictions\s+ADD\s+COLUMN\s+(.+?);",
        sql,
        re.IGNORECASE,
    )
    assert adds, "tidak ada pernyataan ADD COLUMN aktif"
    for add in adds:
        assert "IF NOT EXISTS" in add.upper(), f"ADD COLUMN tanpa IF NOT EXISTS: {add}"
    print(f"OK {len(adds)} ADD COLUMN aktif semuanya IF NOT EXISTS")


def test_rollback_covers_all_added_columns() -> None:
    """Rollback menyebut seluruh kolom yang ditambahkan."""
    sql = _migration_sql()
    rollback = sql[sql.index("E. ROLLBACK"):]
    for column in (
        "prediction_state",
        "prediction_basis_expense",
        "prediction_basis_budget",
        "prediction_synced_at",
    ):
        assert column in rollback, f"rollback tidak menyebut {column}"
    assert "DROP CONSTRAINT IF EXISTS ck_budgets_prediction_state" in rollback
    print("OK rollback mencakup seluruh kolom & constraint")


def main() -> int:
    tests = [
        test_predicate_uses_model_derived_columns,
        test_predicate_rejects_forbidden_columns,
        test_no_backfill_assigns_fresh,
        test_placeholder_row_becomes_never,
        test_zero_projected_7d_is_evidence,
        test_snapshot_with_ml_disabled_status_becomes_stale,
        test_positive_expense_without_evidence_is_never,
        test_partial_bounds_are_evidence,
        test_no_row_becomes_fresh,
        test_money_columns_unchanged,
        test_backfill_is_idempotent,
        test_required_sections_present,
        test_add_column_is_idempotent_syntax,
        test_rollback_covers_all_added_columns,
    ]
    for test in tests:
        test()
    print(f"\n{len(tests)} tes migrasi lulus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
