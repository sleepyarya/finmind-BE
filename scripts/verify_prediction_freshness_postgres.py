"""Verifikasi migrasi ``001_add_prediction_freshness.sql`` pada PostgreSQL asli.

Kenapa skrip terpisah dari ``tests/``
------------------------------------
Suite di ``tests/`` sengaja hanya memakai SQLite agar dapat dijalankan di mana
saja. Skrip ini adalah kebalikannya: ia **wajib** PostgreSQL sungguhan, karena
yang diuji justru hal-hal yang tidak dimiliki SQLite â€” ``ADD COLUMN IF NOT
EXISTS``, ``DO $$ ... pg_constraint``, ``CHECK`` lewat ``ALTER TABLE``,
``NUMERIC(14,2)``, dan ``TIMESTAMPTZ``.

Prinsip isolasi
---------------
1. Skrip **menolak** berjalan bila URL menunjuk ke database FinMind, ke host
   non-lokal, atau ke port yang dipakai aplikasi (5432).
2. Skrip membuat **schema baru** dengan nama acak, menyetel ``search_path`` ke
   schema itu, lalu membuat tabel ``budgets_predictions`` di dalamnya. Jadi
   ``ALTER TABLE budgets_predictions`` tanpa schema-qualification di berkas
   migrasi diarahkan ke tabel uji, bukan ke ``public.budgets_predictions``.
3. Berkas migrasi diperiksa lebih dulu: bila ditemukan identifier
   schema-qualified (``public.budgets_predictions``), skrip **berhenti** dan
   melaporkannya â€” isolasi lewat ``search_path`` tidak lagi dapat dipercaya.
4. Setelah selesai, schema di-``DROP ... CASCADE`` dan keberadaannya
   diverifikasi hilang. ``public`` diverifikasi tidak tersentuh.
5. ``ROLLBACK`` tetap diuji, tetapi **bukan** sebagai pengganti isolasi: ia
   diuji sebagai perilaku tersendiri (bagian I).

SQL yang dijalankan adalah **isi berkas migrasi apa adanya** â€” bukan
implementasi ulang di Python.

Pemakaian
---------
    set FINMIND_TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:55432/postgres
    python scripts/verify_prediction_freshness_postgres.py

Keluar 0 bila seluruh pemeriksaan lulus, 1 bila ada kegagalan, dan 2 bila
prasyarat (URL/izin isolasi) tidak terpenuhi â€” pada kasus terakhir tidak ada
satu pun DDL yang dijalankan.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "migrations" / "001_add_prediction_freshness.sql"

#: Port yang dipakai aplikasi FinMind (dari ``.env``); klaster uji harus beda.
APP_DB_PORTS = {5432}

#: Host yang dianggap lokal. Selain ini, pengujian dihentikan.
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

#: Nama database yang tidak boleh dipakai sebagai target uji.
FORBIDDEN_DB_NAMES = {"finmind"}

NEW_COLUMNS = (
    "prediction_state",
    "prediction_basis_expense",
    "prediction_basis_budget",
    "prediction_synced_at",
)

EVIDENCE_COLUMNS = ("projected_7d_expense", "lower_bound", "upper_bound", "tolerance")

#: Seluruh kolom uang yang wajib identik sebelum/sesudah migrasi.
MONEY_COLUMNS = (
    "monthly_budget",
    "current_expense",
    "ml_predicted_expense",
    "projected_7d_expense",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "real_remaining_budget",
    "projected_end_balance",
)


class PrasyaratGagal(RuntimeError):
    """URL/izin tidak memenuhi syarat; tidak ada DDL yang dijalankan."""


# ---------------------------------------------------------------------------
# Penjaga isolasi
# ---------------------------------------------------------------------------


def _parse_url(url: str) -> dict:
    pattern = re.compile(
        r"^(?P<scheme>postgres(?:ql)?(?:\+psycopg2)?)://"
        r"(?:(?P<user>[^:@/]+)(?::(?P<password>[^@/]*))?@)?"
        r"(?P<host>[^:/?]+)(?::(?P<port>\d+))?"
        r"/(?P<dbname>[^?]+)"
    )
    match = pattern.match(url.strip())
    if not match:
        raise PrasyaratGagal(f"URL tidak dapat diurai: {url!r}")
    data = match.groupdict()
    data["port"] = int(data["port"] or 5432)
    return data


def pastikan_isolasi(url: str) -> dict:
    """Tolak URL yang berisiko menyentuh database FinMind sungguhan."""
    info = _parse_url(url)

    if not info["scheme"].startswith("postgres"):
        raise PrasyaratGagal(f"hanya PostgreSQL yang didukung, bukan {info['scheme']}")
    if info["host"] not in LOCAL_HOSTS:
        raise PrasyaratGagal(
            f"host {info['host']!r} bukan lokal. Uji hanya boleh ke klaster lokal "
            f"({sorted(LOCAL_HOSTS)}) agar database FinMind tidak tersentuh."
        )
    if info["port"] in APP_DB_PORTS:
        raise PrasyaratGagal(
            f"port {info['port']} adalah port aplikasi FinMind. Pakai klaster uji "
            "terpisah (mis. 55432)."
        )
    if info["dbname"].lower() in FORBIDDEN_DB_NAMES:
        raise PrasyaratGagal(
            f"database {info['dbname']!r} adalah database FinMind; pengujian dihentikan."
        )
    return info


# ---------------------------------------------------------------------------
# Pembacaan berkas migrasi
# ---------------------------------------------------------------------------


def baca_migrasi() -> str:
    if not MIGRATION.exists():
        raise PrasyaratGagal(f"berkas migrasi tidak ditemukan: {MIGRATION}")
    return MIGRATION.read_text(encoding="utf-8")


def tanpa_komentar(sql: str) -> str:
    """Buang komentar ``--`` agar yang diperiksa pernyataan SQL, bukan prosa."""
    return "\n".join(re.sub(r"--[^\n]*", "", line) for line in sql.splitlines())


def periksa_identifier_qualified(sql: str) -> None:
    """Hentikan pengujian bila migrasi memakai identifier schema-qualified.

    Bila SQL menulis ``public.budgets_predictions``, menyetel ``search_path``
    tidak lagi mengisolasi pengujian, sehingga tabel asli berisiko tersentuh.
    """
    aktif = tanpa_komentar(sql)
    temuan = re.findall(
        r"\b(?:public|pg_catalog)\s*\.\s*budgets_predictions\b", aktif, re.IGNORECASE
    )
    if temuan:
        raise PrasyaratGagal(
            "berkas migrasi memakai identifier schema-qualified "
            f"({sorted(set(temuan))}). Isolasi via search_path tidak dapat "
            "dijamin; pengujian dihentikan sebelum menjalankan DDL apa pun."
        )


def ambil_pernyataan(sql: str) -> list[str]:
    """Pecah berkas migrasi menjadi pernyataan yang dapat dieksekusi.

    Komentar dibuang lebih dulu. Blok ``DO $$ ... $$`` dipertahankan utuh
    karena titik koma di dalamnya bukan pemisah pernyataan.
    """
    aktif = tanpa_komentar(sql)
    hasil: list[str] = []
    buffer: list[str] = []
    dalam_do = False

    for baris in aktif.splitlines():
        if not baris.strip():
            continue
        if not dalam_do and re.search(r"\bDO\s*\$\$", baris, re.IGNORECASE):
            dalam_do = True
        buffer.append(baris)
        if dalam_do:
            if re.search(r"\$\$\s*;", baris):
                dalam_do = False
                hasil.append("\n".join(buffer).strip())
                buffer = []
            continue
        if baris.rstrip().endswith(";"):
            hasil.append("\n".join(buffer).strip())
            buffer = []

    if buffer:
        sisa = "\n".join(buffer).strip()
        if sisa:
            raise PrasyaratGagal(f"pernyataan migrasi tidak diakhiri ';': {sisa!r}")
    return hasil


def pernyataan_rollback(sql: str) -> list[str]:
    """Ambil pernyataan rollback dari bagian E (di berkas semuanya dikomentari).

    Pengambilan berhenti di batas bagian E: setelahnya ada catatan SQLite yang
    memakai dialek berbeda (``ADD COLUMN ... DATETIME``) dan bila ikut terbaca
    akan mengaburkan hasil uji rollback PostgreSQL.
    """
    mulai = sql.index("E. ROLLBACK")
    batas = sql.find("Catatan SQLite", mulai)
    bagian = sql[mulai : batas if batas != -1 else len(sql)]
    hasil = []
    for baris in bagian.splitlines():
        bersih = re.sub(r"^\s*--\s?", "", baris).strip()
        if bersih.upper().startswith(("ALTER TABLE", "DROP")):
            hasil.append(bersih.rstrip(";"))
    return hasil


# ---------------------------------------------------------------------------
# Pelaporan
# ---------------------------------------------------------------------------

_lulus = 0
_gagal: list[str] = []


def cek(nama: str, syarat: bool, detail: str = "") -> bool:
    """Catat satu pemeriksaan. Kegagalan tidak menghentikan sisa pemeriksaan."""
    global _lulus
    if syarat:
        _lulus += 1
        print(f"  [OK]   {nama}" + (f" â€” {detail}" if detail else ""))
        return True
    _gagal.append(nama + (f" â€” {detail}" if detail else ""))
    print(f"  [GAGAL] {nama}" + (f" â€” {detail}" if detail else ""))
    return False


def judul(teks: str) -> None:
    print()
    print(teks)
    print("-" * len(teks))


# ---------------------------------------------------------------------------
# Fixture: tabel bentuk PRA-migrasi
# ---------------------------------------------------------------------------

DDL_LEGACY = """
CREATE TABLE budgets_predictions (
    id                    SERIAL PRIMARY KEY,
    user_id               INTEGER NOT NULL,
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
    risk_status           VARCHAR(20) NOT NULL DEFAULT 'safe',
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""

KOLOM_LEGACY = (
    "user_id",
    "periode_bulan",
    "monthly_budget",
    "current_expense",
    "ml_predicted_expense",
    "projected_7d_expense",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "model_status",
    "real_remaining_budget",
    "projected_end_balance",
    "risk_status",
)

#: Skenario backfill. ``harapan`` = state yang WAJIB dihasilkan migrasi.
#: Semua skenario diambil dari ``tests/test_migration_backfill.py``.
SKENARIO = (
    {
        "nama": "placeholder: ml_pred == current_expense, 7d NULL",
        "kolom": dict(
            current_expense=Decimal("35000.00"),
            ml_predicted_expense=Decimal("35000.00"),
            model_status="ML_DISABLED",
        ),
        "harapan": "never",
    },
    {
        "nama": "snapshot: projected_7d_expense = 0 (model menjawab nol)",
        "kolom": dict(
            current_expense=Decimal("100000.00"),
            ml_predicted_expense=Decimal("100000.00"),
            projected_7d_expense=Decimal("0.00"),
            model_status="OK",
        ),
        "harapan": "stale",
    },
    {
        "nama": "snapshot utuh, model_status ditimpa 'ML_DISABLED'",
        "kolom": dict(
            current_expense=Decimal("500000.00"),
            ml_predicted_expense=Decimal("2835000.00"),
            projected_7d_expense=Decimal("700000.00"),
            lower_bound=Decimal("650000.00"),
            upper_bound=Decimal("760000.00"),
            tolerance=Decimal("127223.14"),
            model_status="ML_DISABLED",
        ),
        "harapan": "stale",
    },
    {
        "nama": "pengeluaran positif tanpa bukti snapshot",
        "kolom": dict(
            current_expense=Decimal("1750000.00"),
            ml_predicted_expense=Decimal("1750000.00"),
            model_status="ML_DISABLED",
        ),
        "harapan": "never",
    },
    {
        "nama": "bukti parsial: hanya lower_bound",
        "kolom": dict(
            current_expense=Decimal("200000.00"),
            ml_predicted_expense=Decimal("900000.00"),
            lower_bound=Decimal("850000.00"),
        ),
        "harapan": "stale",
    },
    {
        "nama": "bukti parsial: hanya upper_bound",
        "kolom": dict(
            current_expense=Decimal("200000.00"),
            ml_predicted_expense=Decimal("900000.00"),
            upper_bound=Decimal("950000.00"),
        ),
        "harapan": "stale",
    },
    {
        "nama": "bukti parsial: hanya tolerance",
        "kolom": dict(
            current_expense=Decimal("200000.00"),
            ml_predicted_expense=Decimal("900000.00"),
            tolerance=Decimal("50000.00"),
        ),
        "harapan": "stale",
    },
    {
        "nama": "model_status 'OK' tanpa angka turunan model",
        "kolom": dict(
            current_expense=Decimal("80000.00"),
            ml_predicted_expense=Decimal("80000.00"),
            model_status="OK",
        ),
        "harapan": "never",
    },
    {
        "nama": "baris kosong sepenuhnya",
        "kolom": dict(),
        "harapan": "never",
    },
    {
        "nama": "snapshot lengkap tanpa model_status",
        "kolom": dict(
            current_expense=Decimal("400000.00"),
            ml_predicted_expense=Decimal("1200000.00"),
            projected_7d_expense=Decimal("250000.00"),
            lower_bound=Decimal("200000.00"),
            upper_bound=Decimal("300000.00"),
            tolerance=Decimal("50000.00"),
        ),
        "harapan": "stale",
    },
)


# ---------------------------------------------------------------------------
# Langkah pengujian
# ---------------------------------------------------------------------------


def siapkan_skema(conn, skema: str) -> None:
    """Buat schema uji + tabel bentuk lama, arahkan search_path ke sana."""
    with conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA "{skema}"')
        cur.execute(f'SET search_path TO "{skema}"')
        cur.execute(DDL_LEGACY)
    conn.commit()


def isi_fixture(conn) -> list[tuple[int, str, str]]:
    """Sisipkan semua skenario; kembalikan (id, nama, harapan)."""
    hasil = []
    kolom = ", ".join(KOLOM_LEGACY)
    placeholder = ", ".join(["%s"] * len(KOLOM_LEGACY))
    with conn.cursor() as cur:
        for i, skenario in enumerate(SKENARIO, start=1):
            nilai = {
                "user_id": 1,
                "periode_bulan": f"2026-{i:02d}" if i <= 12 else "2026-12",
                "monthly_budget": Decimal("2000000.00"),
                "current_expense": Decimal("0.00"),
                "ml_predicted_expense": Decimal("0.00"),
                "real_remaining_budget": Decimal("2000000.00"),
                "projected_end_balance": Decimal("2000000.00"),
                "risk_status": "safe",
            }
            nilai.update(skenario["kolom"])
            cur.execute(
                f"INSERT INTO budgets_predictions ({kolom}) VALUES ({placeholder}) "
                "RETURNING id",
                [nilai.get(k) for k in KOLOM_LEGACY],
            )
            hasil.append((cur.fetchone()[0], skenario["nama"], skenario["harapan"]))
    conn.commit()
    return hasil


def checksum_uang(conn) -> tuple:
    """Sidik jari seluruh kolom uang + jumlah baris."""
    ekspresi = ", ".join(f"COALESCE(SUM({k}), 0)" for k in MONEY_COLUMNS)
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*), {ekspresi} FROM budgets_predictions")
        baris = cur.fetchone()
    return tuple(Decimal(str(v)) for v in baris)


def jalankan_migrasi(conn, pernyataan: list[str]) -> tuple[int, str | None]:
    """Jalankan pernyataan migrasi apa adanya. Kembalikan (jumlah, error)."""
    dijalankan = 0
    with conn.cursor() as cur:
        for sql in pernyataan:
            try:
                cur.execute(sql)
                dijalankan += 1
            except Exception as exc:  # noqa: BLE001 - dilaporkan, bukan ditelan
                conn.rollback()
                return dijalankan, f"{type(exc).__name__}: {exc}"
    conn.commit()
    return dijalankan, None


def ambil_state(conn) -> dict[int, str]:
    with conn.cursor() as cur:
        cur.execute("SELECT id, prediction_state FROM budgets_predictions ORDER BY id")
        return dict(cur.fetchall())


def skalar(conn, sql: str, params=None):
    with conn.cursor() as cur:
        cur.execute(sql, params or ())
        return cur.fetchone()[0]


def periksa_d1_d7(conn, fixture) -> None:
    """Jalankan padanan D1-D7 dan tafsirkan hasilnya sebagai lulus/gagal."""
    judul("D1-D7: query verifikasi dari berkas migrasi")

    # D1. Distribusi state.
    with conn.cursor() as cur:
        cur.execute(
            "SELECT prediction_state, COUNT(*) FROM budgets_predictions "
            "GROUP BY prediction_state ORDER BY prediction_state"
        )
        distribusi = cur.fetchall()
    jumlah = dict(distribusi)
    cek(
        "D1 semua baris terisi state",
        sum(jumlah.values()) == len(fixture),
        f"distribusi={jumlah}",
    )
    cek(
        "D1 tidak ada baris 'fresh' pada migrasi pertama",
        jumlah.get("fresh", 0) == 0,
        f"fresh={jumlah.get('fresh', 0)}",
    )

    # D2. Tidak ada state NULL.
    null_state = skalar(conn, "SELECT COUNT(*) FROM budgets_predictions WHERE prediction_state IS NULL")
    cek("D2 tidak ada prediction_state NULL", null_state == 0, f"state_null={null_state}")

    # D3. Nilai di luar enum.
    invalid = skalar(
        conn,
        "SELECT COUNT(*) FROM budgets_predictions "
        "WHERE prediction_state NOT IN ('never', 'fresh', 'stale')",
    )
    cek("D3 tidak ada nilai di luar enum", invalid == 0, f"state_invalid={invalid}")

    # D4. Konsistensi bukti backfill (dua arah).
    stale_tanpa_bukti = skalar(
        conn,
        "SELECT COUNT(*) FROM budgets_predictions "
        "WHERE prediction_state = 'stale' "
        "AND projected_7d_expense IS NULL AND lower_bound IS NULL "
        "AND upper_bound IS NULL AND tolerance IS NULL",
    )
    cek(
        "D4a 'stale' selalu punya bukti",
        stale_tanpa_bukti == 0,
        f"stale_tapi_tanpa_bukti={stale_tanpa_bukti}",
    )
    never_punya_bukti = skalar(
        conn,
        "SELECT COUNT(*) FROM budgets_predictions "
        "WHERE prediction_state = 'never' "
        "AND (projected_7d_expense IS NOT NULL OR lower_bound IS NOT NULL "
        "OR upper_bound IS NOT NULL OR tolerance IS NOT NULL)",
    )
    cek(
        "D4b 'never' tidak punya bukti",
        never_punya_bukti == 0,
        f"never_tapi_punya_bukti={never_punya_bukti}",
    )

    # D5. 'fresh' hanya sah bila basis lengkap.
    fresh_tanpa_basis = skalar(
        conn,
        "SELECT COUNT(*) FROM budgets_predictions "
        "WHERE prediction_state = 'fresh' "
        "AND (prediction_basis_expense IS NULL "
        "OR prediction_basis_budget IS NULL OR prediction_synced_at IS NULL)",
    )
    cek("D5 tidak ada 'fresh' tanpa basis", fresh_tanpa_basis == 0, f"fresh_tanpa_basis={fresh_tanpa_basis}")

    # D7. Struktur kolom (D6 diuji terpisah lewat checksum uang).
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name, data_type, is_nullable, column_default "
            "FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'budgets_predictions' "
            "AND column_name = ANY(%s) ORDER BY column_name",
            (list(NEW_COLUMNS),),
        )
        kolom = {r[0]: r for r in cur.fetchall()}
    cek("D7 keempat kolom baru ada", set(kolom) == set(NEW_COLUMNS), f"ditemukan={sorted(kolom)}")
    if "prediction_state" in kolom:
        _, tipe, nullable, default = kolom["prediction_state"]
        cek("D7 prediction_state VARCHAR(10) NOT NULL", tipe == "character varying" and nullable == "NO", f"{tipe}/{nullable}")
        cek("D7 default prediction_state = 'never'", "never" in (default or ""), f"default={default}")
    if "prediction_synced_at" in kolom:
        cek(
            "D7 prediction_synced_at bertipe TIMESTAMPTZ",
            kolom["prediction_synced_at"][1] == "timestamp with time zone",
            kolom["prediction_synced_at"][1],
        )
    for nama in ("prediction_basis_expense", "prediction_basis_budget"):
        if nama in kolom:
            cek(
                f"D7 {nama} NUMERIC(14,2) nullable",
                kolom[nama][1] == "numeric" and kolom[nama][2] == "YES",
                f"{kolom[nama][1]}/{kolom[nama][2]}",
            )


def periksa_constraint(conn, id_pertama: int) -> None:
    """CHECK constraint harus menolak nilai di luar enum, dan NOT NULL menolak NULL."""
    judul("Constraint: CHECK & NOT NULL benar-benar menolak")

    with conn.cursor() as cur:
        cur.execute(
            "SELECT conname FROM pg_constraint "
            "WHERE conrelid = 'budgets_predictions'::regclass AND contype = 'c' "
            "ORDER BY conname"
        )
        nama_constraint = [r[0] for r in cur.fetchall()]
    cek(
        "CHECK ck_budgets_prediction_state terpasang",
        "ck_budgets_prediction_state" in nama_constraint,
        f"constraint={nama_constraint}",
    )
    cek(
        "CHECK ck_budgets_never_has_no_snapshot terpasang",
        "ck_budgets_never_has_no_snapshot" in nama_constraint,
        f"constraint={nama_constraint}",
    )

    # Nilai tidak valid harus ditolak database.
    for nilai_buruk in ("unknown", "NEVER", "Fresh", "", "fresh "):
        ditolak = False
        pesan = ""
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE budgets_predictions SET prediction_state = %s WHERE id = %s",
                    (nilai_buruk, id_pertama),
                )
            conn.commit()
        except Exception as exc:  # noqa: BLE001 - penolakan = hasil yang diharapkan
            conn.rollback()
            ditolak = True
            pesan = type(exc).__name__
            cek_diperiksa = getattr(exc, "pgcode", None)
            pesan += f"/{cek_diperiksa}"
        cek(
            f"CHECK menolak prediction_state = {nilai_buruk!r}",
            ditolak,
            pesan or "DITERIMA (seharusnya ditolak)",
        )

    # Tiga nilai sah harus diterima.
    for nilai_sah in ("never", "fresh", "stale"):
        diterima = True
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE budgets_predictions SET prediction_state = %s, "
                    "prediction_synced_at = CASE WHEN %s = 'never' THEN NULL ELSE now() END, "
                    "prediction_basis_expense = CASE WHEN %s = 'fresh' THEN 1 ELSE prediction_basis_expense END, "
                    "prediction_basis_budget = CASE WHEN %s = 'fresh' THEN 1 ELSE prediction_basis_budget END "
                    "WHERE id = %s",
                    (nilai_sah, nilai_sah, nilai_sah, nilai_sah, id_pertama),
                )
            conn.commit()
        except Exception as exc:  # noqa: BLE001
            conn.rollback()
            diterima = False
            cek(
                f"CHECK menerima prediction_state = {nilai_sah!r}",
                False,
                f"{type(exc).__name__}: {exc}",
            )
        if diterima:
            cek(f"CHECK menerima prediction_state = {nilai_sah!r}", True)

    # Kembalikan baris ke nilai hasil migrasi.
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_state = 'never', "
            "prediction_synced_at = NULL, prediction_basis_expense = NULL, "
            "prediction_basis_budget = NULL WHERE id = %s",
            (id_pertama,),
        )
    conn.commit()

    # NOT NULL harus menolak NULL.
    ditolak = False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE budgets_predictions SET prediction_state = NULL WHERE id = %s",
                (id_pertama,),
            )
        conn.commit()
    except Exception as exc:  # noqa: BLE001
        conn.rollback()
        ditolak = True
        pesan = f"{type(exc).__name__}/{getattr(exc, 'pgcode', None)}"
    cek("NOT NULL menolak prediction_state = NULL", ditolak, pesan if ditolak else "DITERIMA")

    # DEFAULT harus mengisi 'never' saat kolom tidak disebut.
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO budgets_predictions (user_id, periode_bulan) "
            "VALUES (99, '2027-01') RETURNING id, prediction_state, prediction_synced_at"
        )
        id_default, state_default, synced_default = cur.fetchone()
    conn.commit()
    cek(
        "DEFAULT mengisi prediction_state = 'never' pada INSERT tanpa kolom itu",
        state_default == "never",
        f"state={state_default!r}",
    )
    cek(
        "DEFAULT prediction_synced_at tetap NULL",
        synced_default is None,
        f"synced_at={synced_default!r}",
    )
    # Baris 'never' dengan snapshot harus ditolak constraint kedua.
    ditolak = False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE budgets_predictions SET prediction_synced_at = now() WHERE id = %s",
                (id_default,),
            )
        conn.commit()
    except Exception as exc:  # noqa: BLE001
        conn.rollback()
        ditolak = True
        pesan = f"{type(exc).__name__}/{getattr(exc, 'pgcode', None)}"
    cek(
        "CHECK menolak 'never' yang punya prediction_synced_at",
        ditolak,
        pesan if ditolak else "DITERIMA (seharusnya ditolak)",
    )
    with conn.cursor() as cur:
        cur.execute("DELETE FROM budgets_predictions WHERE id = %s", (id_default,))
    conn.commit()


def periksa_tipe_data(conn, id_baris: int) -> None:
    """NUMERIC harus menyimpan presisi 2 desimal; TIMESTAMPTZ harus round-trip."""
    judul("NUMERIC(14,2) & TIMESTAMPTZ: simpan dan baca kembali")

    uji = Decimal("127223.14")
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_basis_expense = %s, "
            "prediction_basis_budget = %s WHERE id = %s",
            (uji, Decimal("2000000.00"), id_baris),
        )
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT prediction_basis_expense, prediction_basis_budget, "
            "pg_typeof(prediction_basis_expense)::text "
            "FROM budgets_predictions WHERE id = %s",
            (id_baris,),
        )
        dibaca, anggaran, tipe = cur.fetchone()
    cek("NUMERIC menyimpan nilai apa adanya", dibaca == uji, f"tulis={uji} baca={dibaca}")
    cek("NUMERIC mengembalikan Decimal, bukan float", isinstance(dibaca, Decimal), type(dibaca).__name__)
    cek("NUMERIC bertipe 'numeric'", tipe == "numeric", tipe)

    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_basis_expense = %s WHERE id = %s",
            (Decimal("1234.5678"), id_baris),
        )
    conn.commit()
    hasil_bulat = skalar(
        conn, "SELECT prediction_basis_expense FROM budgets_predictions WHERE id = %s", (id_baris,)
    )
    cek(
        "NUMERIC(14,2) membulatkan ke 2 desimal",
        hasil_bulat == Decimal("1234.57"),
        f"1234.5678 -> {hasil_bulat}",
    )

    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_basis_expense = %s WHERE id = %s",
            (Decimal("999999999999.99"), id_baris),
        )
    conn.commit()
    batas = skalar(
        conn, "SELECT prediction_basis_expense FROM budgets_predictions WHERE id = %s", (id_baris,)
    )
    cek("NUMERIC(14,2) menampung nilai maksimum", batas == Decimal("999999999999.99"), str(batas))

    ditolak = False
    pesan = ""
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE budgets_predictions SET prediction_basis_expense = %s WHERE id = %s",
                (Decimal("99999999999999.99"), id_baris),
            )
        conn.commit()
    except Exception as exc:  # noqa: BLE001
        conn.rollback()
        ditolak = True
        pesan = f"{type(exc).__name__}/{getattr(exc, 'pgcode', None)}"
    cek("NUMERIC(14,2) menolak overflow", ditolak, pesan if ditolak else "DITERIMA")

    # --- TIMESTAMPTZ -----------------------------------------------------
    waktu = datetime(2026, 12, 2, 9, 30, 15, 123456, tzinfo=timezone.utc)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_synced_at = %s, "
            "prediction_state = 'fresh', prediction_basis_expense = 1, "
            "prediction_basis_budget = 1 WHERE id = %s",
            (waktu, id_baris),
        )
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT prediction_synced_at, pg_typeof(prediction_synced_at)::text "
            "FROM budgets_predictions WHERE id = %s",
            (id_baris,),
        )
        waktu_baca, tipe_waktu = cur.fetchone()
    cek(
        "TIMESTAMPTZ round-trip identik (termasuk mikrodetik)",
        waktu_baca == waktu,
        f"tulis={waktu.isoformat()} baca={waktu_baca.isoformat() if waktu_baca else None}",
    )
    cek(
        "TIMESTAMPTZ mengembalikan objek ber-tzinfo",
        waktu_baca.tzinfo is not None,
        str(waktu_baca.tzinfo),
    )
    cek(
        "TIMESTAMPTZ bertipe 'timestamp with time zone'",
        tipe_waktu == "timestamp with time zone",
        tipe_waktu,
    )

    # Zona waktu berbeda harus menunjuk instan yang sama.
    wib = timezone(timedelta(hours=7))
    waktu_wib = waktu.astimezone(wib)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_synced_at = %s WHERE id = %s",
            (waktu_wib, id_baris),
        )
    conn.commit()
    sama = skalar(
        conn,
        "SELECT prediction_synced_at = %s FROM budgets_predictions WHERE id = %s",
        (waktu, id_baris),
    )
    cek(
        "TIMESTAMPTZ menyimpan instan, bukan offset",
        sama is True,
        f"{waktu_wib.isoformat()} == {waktu.isoformat()}",
    )

    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_synced_at = now() WHERE id = %s",
            (id_baris,),
        )
    conn.commit()
    selisih = skalar(
        conn,
        "SELECT ABS(EXTRACT(EPOCH FROM (now() - prediction_synced_at))) "
        "FROM budgets_predictions WHERE id = %s",
        (id_baris,),
    )
    cek(
        "now() tersimpan dan dekat dengan waktu server",
        float(selisih) < 60,
        f"selisih={float(selisih):.3f}s",
    )

    # Kembalikan ke bentuk hasil migrasi.
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE budgets_predictions SET prediction_state = 'never', "
            "prediction_synced_at = NULL, prediction_basis_expense = NULL, "
            "prediction_basis_budget = NULL WHERE id = %s",
            (id_baris,),
        )
    conn.commit()


def periksa_rollback(conn, rollback: list[str]) -> None:
    """Uji pernyataan rollback bagian E benar-benar mengembalikan skema."""
    judul("ROLLBACK (bagian E): kolom & constraint hilang, data lama utuh")

    cek("pernyataan rollback ditemukan di berkas", len(rollback) >= 6, f"{len(rollback)} pernyataan")

    uang_sebelum = checksum_uang(conn)
    gagal = None
    with conn.cursor() as cur:
        for sql in rollback:
            try:
                cur.execute(sql)
            except Exception as exc:  # noqa: BLE001
                gagal = f"{type(exc).__name__}: {exc}"
                break
    if gagal:
        conn.rollback()
        cek("semua pernyataan rollback dapat dijalankan", False, gagal)
        return
    conn.commit()
    cek("semua pernyataan rollback dapat dijalankan", True)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'budgets_predictions'"
        )
        kolom_tersisa = {r[0] for r in cur.fetchall()}
    cek(
        "keempat kolom kesegaran hilang setelah rollback",
        not (set(NEW_COLUMNS) & kolom_tersisa),
        f"tersisa={sorted(set(NEW_COLUMNS) & kolom_tersisa)}",
    )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT conname FROM pg_constraint "
            "WHERE conrelid = 'budgets_predictions'::regclass AND contype = 'c'"
        )
        constraint_tersisa = {r[0] for r in cur.fetchall()}
    cek(
        "kedua CHECK constraint hilang setelah rollback",
        not (
            {"ck_budgets_prediction_state", "ck_budgets_never_has_no_snapshot"}
            & constraint_tersisa
        ),
        f"tersisa={sorted(constraint_tersisa)}",
    )

    uang_sesudah = checksum_uang(conn)
    cek(
        "kolom uang identik sebelum/sesudah rollback",
        uang_sebelum == uang_sesudah,
        f"{uang_sebelum[0]} baris",
    )

    gagal_ulang = None
    with conn.cursor() as cur:
        for sql in rollback:
            try:
                cur.execute(sql)
            except Exception as exc:  # noqa: BLE001
                gagal_ulang = f"{type(exc).__name__}: {exc}"
                break
    if gagal_ulang:
        conn.rollback()
        cek("rollback idempoten (aman dijalankan ulang)", False, gagal_ulang)
    else:
        conn.commit()
        cek("rollback idempoten (aman dijalankan ulang)", True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _petunjuk_prasyarat() -> None:
    print("=" * 74)
    print("FINMIND_TEST_DATABASE_URL belum diset â€” pengujian TIDAK dijalankan.")
    print("=" * 74)
    print()
    print("Skrip ini memerlukan PostgreSQL sungguhan yang terisolasi.")
    print("Klaster uji dapat disediakan tanpa hak root lewat WSL:")
    print()
    print("    wsl -d Ubuntu -- bash scripts/postgres_test_cluster.sh install")
    print()
    print("Lalu (PowerShell):")
    print("    $env:FINMIND_TEST_DATABASE_URL =")
    print("      'postgresql://postgres@127.0.0.1:55432/postgres'")
    print("    python scripts/verify_prediction_freshness_postgres.py")
    print()
    print("CATATAN: hasil SQLite TIDAK membuktikan kompatibilitas PostgreSQL.")


def _public_ada(conn) -> bool:
    """Apakah ``public.budgets_predictions`` ada (bukti tabel asli tak tersentuh)."""
    return (
        skalar(
            conn,
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name = 'budgets_predictions'",
        )
        > 0
    )


def _bagian_utama(conn, info: dict, skema: str, pernyataan: list[str], rollback: list[str]) -> None:
    """Seluruh pemeriksaan, dijalankan di dalam schema uji."""
    judul("Lingkungan")
    versi = skalar(conn, "SELECT version()")
    cek("PostgreSQL terhubung", True, versi.split(" on ")[0])
    cek(
        "target bukan port aplikasi FinMind",
        info["port"] not in APP_DB_PORTS,
        f"{info['host']}:{info['port']}/{info['dbname']}",
    )
    cek(
        "migrasi bebas identifier schema-qualified",
        True,
        "search_path sah dipakai untuk isolasi",
    )
    cek("pernyataan migrasi terurai", len(pernyataan) > 0, f"{len(pernyataan)} pernyataan")

    judul("Isolasi: schema sekali-pakai")
    siapkan_skema(conn, skema)
    cek(
        "search_path diarahkan ke schema uji",
        skalar(conn, "SELECT current_schema()") == skema,
        skema,
    )
    cek(
        "budgets_predictions milik schema uji, bukan public",
        skalar(
            conn,
            "SELECT table_schema FROM information_schema.tables "
            "WHERE table_name = 'budgets_predictions' "
            "AND table_schema = current_schema()",
        )
        == skema,
        skema,
    )
    cek(
        "public.budgets_predictions tidak ada di klaster uji",
        not _public_ada(conn),
        "klaster terpisah, tabel public kosong",
    )

    fixture = isi_fixture(conn)
    cek("fixture tersisip", len(fixture) == len(SKENARIO), f"{len(fixture)} baris")
    uang_sebelum = checksum_uang(conn)

    judul("Menjalankan berkas migrasi apa adanya")
    jumlah, error = jalankan_migrasi(conn, pernyataan)
    cek(
        "seluruh pernyataan migrasi berhasil",
        error is None,
        error or f"{jumlah}/{len(pernyataan)} pernyataan",
    )
    if error:
        return

    judul("Backfill: setiap skenario menghasilkan state yang benar")
    state = ambil_state(conn)
    for baris_id, nama, harapan in fixture:
        didapat = state.get(baris_id)
        cek(f"{nama} -> {harapan}", didapat == harapan, f"didapat={didapat!r}")
    cek(
        "tidak ada baris lama yang menjadi 'fresh'",
        "fresh" not in state.values(),
        f"state={sorted(set(state.values()))}",
    )

    judul("D6: kolom uang tidak berubah")
    cek(
        "checksum seluruh kolom uang identik",
        uang_sebelum == checksum_uang(conn),
        f"{uang_sebelum[0]} baris, {len(MONEY_COLUMNS)} kolom",
    )

    judul("Kolom baru: tidak ada yang NULL setelah migrasi")
    null_state = skalar(
        conn, "SELECT COUNT(*) FROM budgets_predictions WHERE prediction_state IS NULL"
    )
    cek("prediction_state tidak NULL", null_state == 0, f"null={null_state}")
    basis_null = skalar(
        conn,
        "SELECT COUNT(*) FROM budgets_predictions WHERE prediction_basis_expense IS NULL",
    )
    cek(
        "prediction_basis_* tetap NULL untuk baris lama (disengaja)",
        basis_null == len(state),
        f"null={basis_null} dari {len(state)}",
    )

    periksa_d1_d7(conn, fixture)
    periksa_constraint(conn, fixture[0][0])
    periksa_tipe_data(conn, fixture[0][0])

    judul("Idempotensi: migrasi dijalankan ulang")
    uang_ulang = checksum_uang(conn)
    state_ulang = ambil_state(conn)
    jumlah2, error2 = jalankan_migrasi(conn, pernyataan)
    cek(
        "migrasi kedua berhasil tanpa error",
        error2 is None,
        error2 or f"{jumlah2}/{len(pernyataan)} pernyataan",
    )
    cek(
        "state tidak berubah oleh migrasi kedua",
        ambil_state(conn) == state_ulang,
        "identik",
    )
    cek(
        "kolom uang tidak berubah oleh migrasi kedua",
        checksum_uang(conn) == uang_ulang,
        "identik",
    )

    periksa_rollback(conn, rollback)


def _bersihkan(conn, skema: str) -> None:
    """Hapus schema uji dan buktikan tidak ada yang tertinggal."""
    judul("Pembersihan: tidak ada perubahan permanen")
    try:
        with conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{skema}" CASCADE')
        cek(f"schema uji '{skema}' di-DROP CASCADE", True)
    except Exception as exc:  # noqa: BLE001
        cek(f"schema uji '{skema}' di-DROP CASCADE", False, str(exc))

    cek(
        "schema uji benar-benar hilang",
        skalar(
            conn,
            "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name = %s",
            (skema,),
        )
        == 0,
        skema,
    )
    cek(
        "tidak ada tabel tertinggal di schema uji",
        skalar(
            conn,
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = %s",
            (skema,),
        )
        == 0,
        skema,
    )
    cek("public.budgets_predictions tetap tidak ada", not _public_ada(conn))
    conn.close()


def main() -> int:
    url = os.environ.get("FINMIND_TEST_DATABASE_URL", "").strip()
    if not url:
        _petunjuk_prasyarat()
        return 2

    try:
        info = pastikan_isolasi(url)
        sql = baca_migrasi()
        periksa_identifier_qualified(sql)
        pernyataan = ambil_pernyataan(sql)
        rollback = pernyataan_rollback(sql)
    except PrasyaratGagal as exc:
        print(f"[BERHENTI] {exc}")
        print("Tidak ada DDL yang dijalankan.")
        return 2

    try:
        import psycopg2
        from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
    except ImportError:
        print("[BERHENTI] psycopg2 tidak terpasang (pip install psycopg2-binary).")
        return 2

    # Nama schema acak: setiap jalan mendapat ruang yang benar-benar bersih.
    skema = "finmind_vfy_" + uuid.uuid4().hex[:12]

    koneksi_args = dict(
        host=info["host"],
        port=info["port"],
        user=info["user"],
        dbname=info["dbname"],
    )
    if info["password"]:
        koneksi_args["password"] = info["password"]

    print("=" * 74)
    print("Verifikasi migrasi prediction_freshness pada PostgreSQL")
    print("=" * 74)

    conn = psycopg2.connect(**koneksi_args)
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    try:
        _bagian_utama(conn, info, skema, pernyataan, rollback)
    finally:
        _bersihkan(conn, skema)

    print()
    print("=" * 74)
    if _gagal:
        print(f"HASIL: {len(_gagal)} GAGAL, {_lulus} lulus")
        for item in _gagal:
            print(f"  - {item}")
        print("=" * 74)
        return 1
    print(f"HASIL: SEMUA LULUS ({_lulus} pemeriksaan)")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
