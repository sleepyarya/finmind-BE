"""Jalankan seluruh suite uji di proses terpisah, satu per satu.

Dipisah karena setiap suite menyetel ``DATABASE_URL``/``ML_SERVICE_*`` pada
level modul: menjalankannya dalam satu proses membuat ``app.database`` dan
``app.config`` hanya terbaca sekali, dan kunci SQLite lama dapat menggantung
suite berikutnya.

Jalankan: ``python tests/run_all.py``

Log ditulis **bertahap** ke ``tests/last_run.log``. Pada lingkungan dengan
terminal yang memotong keluaran, berkas tetap berisi jejak suite yang sudah
selesai meskipun proses induk dihentikan di tengah jalan.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUITES = (
    "tests.test_ml_adapter",
    "tests.test_ml_contract",
    "tests.test_ml_failures",
    "tests.test_finance_sync_ml",
    "tests.test_template_render",
    "tests.test_schema_contract",
    # Mengunci penghapusan implementasi ML lokal (Random Forest + K-Means).
    "tests.test_legacy_ml_removed",
    # Mengunci persistensi prediksi: snapshot (estimasi, saldo proyeksi, risiko)
    # tidak boleh tertimpa oleh jalur tulis transaksi/anggaran.
    "tests.test_prediction_persistence",
    # Mengunci status kesegaran prediksi (never/fresh/stale) beserta basisnya,
    # termasuk pemisahan risiko realisasi vs risiko snapshot prediksi.
    "tests.test_prediction_freshness",
    # Mengunci kontrak ``category_predictions`` pada GET/POST/PUT /api/budgets*:
    # kolomnya JSON berisi objek, jadi skema tidak boleh menuntut list (dulu 500).
    "tests.test_budget_api_contract",
    # Mengunci semantik backfill migrasi kesegaran prediksi: bukti snapshot hanya
    # dari kolom turunan model, dan tidak ada baris lama yang menjadi 'fresh'.
    "tests.test_migration_backfill",
    # Mengunci Dashboard Web: admin memakai snapshot prediksi apa adanya (bukan
    # ``max(realisasi, prediksi)``), angka mahasiswa == admin, risiko realisasi
    # terpisah dari risiko prediksi, badge never/fresh/stale, dan render tetap
    # utuh saat ML nonaktif.
    "tests.test_dashboard_web",
    # Mengunci Tahap 3.1: basis tanggal proyeksi akhir bulan memakai ``as_of``
    # dari FinMind-ML (bukan ``date.today()``), dan ``risk_counts`` admin
    # memakai risiko AKTUAL dengan bucket ``unrated`` terpisah dari
    # ``prediction_state_counts``.
    "tests.test_projection_basis_and_risk_counts",
    # Uji integrasi dua repo: sambungan Backend ↔ FinMind-ML.
    "tests.integration.test_transaction_format",
    "tests.integration.test_request_response",
    "tests.integration.test_integration_failures",
    "tests.integration.test_integration_contract",
)

#: Basis data sementara yang dipakai ``test_finance_sync_ml``.
FINANCE_DB = Path(tempfile.gettempdir()) / "finmind_ml_integration.db"

#: Batas waktu per suite. Suite yang menggantung (mis. kunci SQLite basi)
#: dilaporkan gagal, bukan membiarkan seluruh proses berjalan tanpa akhir.
PER_SUITE_TIMEOUT = 180

LOG_PATH = ROOT / "tests" / "last_run.log"


def main() -> int:
    base_env = dict(os.environ)
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONPATH"] = str(ROOT)

    failures: list[str] = []
    output_log: list[str] = []

    def record(line: str) -> None:
        """Tambahkan baris ke layar dan ke berkas log secara langsung."""
        print(line, flush=True)
        output_log.append(line)
        LOG_PATH.write_text("\n".join(output_log) + "\n", encoding="utf-8")

    LOG_PATH.write_text("", encoding="utf-8")

    for index, suite in enumerate(SUITES):
        # Setiap suite mendapat berkas SQLite sendiri: anak tidak dapat mewarisi
        # (dan menggenggam) kunci dari suite sebelumnya.
        env = dict(base_env)
        env["DATABASE_URL"] = (
            f"sqlite:///{Path(tempfile.gettempdir()) / f'finmind_run_{index}.db'}"
        )
        env.pop("ML_SERVICE_BASE_URL", None)

        if suite == "tests.test_finance_sync_ml":
            FINANCE_DB.unlink(missing_ok=True)

        try:
            result = subprocess.run(
                [sys.executable, "-m", suite],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=PER_SUITE_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            record(f"[TIMEOUT >{PER_SUITE_TIMEOUT}s] {suite}")
            failures.append(suite)
            continue

        status = "LULUS" if result.returncode == 0 else f"GAGAL (rc={result.returncode})"
        record(f"[{status}] {suite}")
        stdout = (result.stdout or "").rstrip()
        if stdout:
            record(stdout)
        if result.returncode != 0:
            failures.append(suite)
            stderr = (result.stderr or "").rstrip()
            if stderr:
                record(stderr)

    record("")
    if failures:
        record("SUITE GAGAL: " + ", ".join(failures))
    else:
        record("SEMUA SUITE LULUS")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
