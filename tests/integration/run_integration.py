"""Jalankan seluruh suite uji integrasi Backend ↔ FinMind-ML.

Sama seperti ``tests/run_all.py``, setiap suite dijalankan di **proses terpisah**
karena masing-masing menyetel ``DATABASE_URL``/``ML_SERVICE_*`` pada level modul
dan ``app.database`` hanya membaca konfigurasi sekali saat diimpor.

Bedanya, runner ini menyiapkan ``FINMIND_ML_REPO`` lebih dulu agar uji kontrak
dapat membaca ``api/schemas.py`` dan ``outputs/metrics/recommendation_example.json``
milik repo ML.

Jalankan::

    python tests/integration/run_integration.py

Bila repo ML tidak berada di lokasi yang dapat ditebak::

    FINMIND_ML_REPO="D:/path/findmind-ml" python tests/integration/run_integration.py

Keluaran juga ditulis ke ``tests/integration/last_run.log`` secara bertahap.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUITES = (
    "tests.integration.test_transaction_format",
    "tests.integration.test_request_response",
    "tests.integration.test_integration_failures",
    "tests.integration.test_integration_contract",
)

#: Batas waktu per suite; suite yang menggantung dilaporkan gagal.
PER_SUITE_TIMEOUT = 240

LOG_PATH = Path(__file__).resolve().parent / "last_run.log"


def _ml_repo_status() -> str:
    """Temukan repo ML untuk ditulis pada log (tanpa menggagalkan runner)."""
    try:
        from tests.integration import ml_fixtures

        return str(ml_fixtures.ML_REPO) if ml_fixtures.ML_REPO else "TIDAK DITEMUKAN"
    except Exception as error:  # noqa: BLE001 - hanya untuk log
        return f"GAGAL DIBACA: {error}"


def main() -> int:
    base_env = dict(os.environ)
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONPATH"] = str(ROOT)
    base_env.pop("ML_SERVICE_BASE_URL", None)

    failures: list[str] = []
    lines: list[str] = []

    def record(line: str) -> None:
        """Tambahkan baris ke layar dan berkas log secara langsung."""
        print(line, flush=True)
        lines.append(line)
        LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    LOG_PATH.write_text("", encoding="utf-8")
    record(f"Repo FinMind-ML: {_ml_repo_status()}")
    record("")

    for index, suite in enumerate(SUITES):
        env = dict(base_env)
        env["DATABASE_URL"] = (
            f"sqlite:///{Path(tempfile.gettempdir()) / f'finmind_it_{index}.db'}"
        )
        env["ML_SERVICE_ENABLED"] = "true"
        env["ML_SERVICE_MAX_RETRIES"] = "0"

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
        record("SUITE INTEGRASI GAGAL: " + ", ".join(failures))
    else:
        record("SEMUA SUITE INTEGRASI LULUS")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
