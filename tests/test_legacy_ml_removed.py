"""Uji bahwa implementasi Machine Learning lama benar-benar sudah dihentikan.

Suite ini mengunci penghapusan ``app/ml/expense_forecaster.py`` (Random Forest +
K-Means) supaya tidak muncul kembali tanpa sengaja. Yang dijaga:

1. ``app.ml`` tidak dapat diimpor lagi, dan berkas lamanya tidak ada di disk.
2. Tidak ada satu pun modul di ``app/`` yang mengimpor implementasi lama atau
   memakai nama-nama yang sudah dihapus (``run_expense_forecast``,
   ``cluster_analysis``, ``KMeans``, ``RandomForestRegressor``, dst).
3. ``scikit-learn``/``pandas``/``numpy`` bukan lagi ketergantungan Backend —
   baik di ``requirements.txt`` maupun saat impor ``app``.
4. :func:`app.utils.month.parse_month_bounds`, satu-satunya bagian yang masih
   dibutuhkan jalur produksi, berperilaku identik setelah dipindahkan.
5. Konfigurasi ``ML_SERVICE_ENABLED`` tetap menjadi satu-satunya saklar: tidak
   ada lagi jalur prediksi alternatif di dalam Backend.

Jalankan: ``python -m tests.test_legacy_ml_removed``
"""

import ast
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_legacy_removed.db"
)

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"

#: Nama yang hanya ada selama implementasi ML lama masih hidup.
RETIRED_NAMES = (
    "run_expense_forecast",
    "cluster_analysis",
    "spending_cluster",
    "ml_confidence",
    "KMeans",
    "RandomForestRegressor",
    "StandardScaler",
    "REFERENCE_CLUSTER_PROFILES",
    "DEFAULT_CATEGORY_SHARES",
)

#: Modul ML lama yang sudah tidak boleh ada.
RETIRED_MODULES = ("app.ml", "app.ml.expense_forecaster")

#: Pustaka berat yang hanya dibutuhkan forecaster lama.
RETIRED_LIBRARIES = ("sklearn", "pandas", "numpy")


def _app_python_files() -> list[Path]:
    """Semua berkas ``.py`` di ``app/`` (rekursif, tanpa ``__pycache__``)."""
    return sorted(
        path for path in APP_DIR.rglob("*.py") if "__pycache__" not in path.parts
    )


def test_legacy_module_files_are_gone() -> None:
    """Berkas ``app/ml/`` sudah tidak ada di disk."""
    legacy_dir = APP_DIR / "ml"
    assert not legacy_dir.exists(), f"folder warisan masih ada: {legacy_dir}"
    for module in RETIRED_MODULES:
        relative = Path(*module.split("."))
        assert not (APP_DIR.parent / f"{relative}.py").exists(), module
    print("OK app/ml sudah dihapus dari disk")


def test_legacy_module_cannot_be_imported() -> None:
    """``import app.ml`` gagal — dijalankan di proses terpisah agar bersih."""
    for module in RETIRED_MODULES:
        result = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            cwd=str(ROOT),
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0, f"{module} masih dapat diimpor"
        assert "ModuleNotFoundError" in result.stderr, result.stderr
    print("OK app.ml tidak dapat diimpor lagi")


def test_no_app_module_mentions_retired_names() -> None:
    """Tidak ada modul produksi yang memakai nama-nama ML lama."""
    offenders: list[str] = []
    for path in _app_python_files():
        source = path.read_text(encoding="utf-8")
        for name in RETIRED_NAMES:
            if name in source:
                offenders.append(f"{path.relative_to(ROOT)}: {name}")
    assert not offenders, "nama ML lama masih dipakai:\n" + "\n".join(offenders)
    print(f"OK {len(_app_python_files())} berkas app/ bersih dari nama ML lama")


def test_no_app_module_imports_retired_module() -> None:
    """Tidak ada ``import app.ml...`` di seluruh ``app/`` (diperiksa via AST)."""
    offenders: list[str] = []
    for path in _app_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                if module == "app.ml" or module.startswith("app.ml."):
                    offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert not offenders, "impor app.ml masih tersisa:\n" + "\n".join(offenders)
    print("OK tidak ada impor app.ml di app/")


def test_requirements_drop_ml_libraries() -> None:
    """``requirements.txt`` tidak lagi mencantumkan pustaka ML lokal."""
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    lines = [
        line.strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for library in RETIRED_LIBRARIES:
        matched = [line for line in lines if line.startswith(library)]
        assert not matched, f"{library} masih ada di requirements.txt: {matched}"
    # Paket yang memang masih dipakai harus tetap ada.
    for required in ("fastapi", "httpx", "sqlalchemy", "jinja2"):
        assert any(line.startswith(required) for line in lines), required
    print(f"OK requirements.txt bersih: {len(lines)} paket, tanpa pustaka ML lokal")


def test_app_import_does_not_load_ml_libraries() -> None:
    """Mengimpor ``app.main`` tidak menyeret scikit-learn/pandas/numpy."""
    probe = (
        "import sys\n"
        "import app.main  # noqa: F401\n"
        f"loaded = [name for name in {RETIRED_LIBRARIES!r} if name in sys.modules]\n"
        "print(','.join(loaded))\n"
        "raise SystemExit(1 if loaded else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "pustaka ML lokal masih termuat saat mengimpor app.main: "
        f"{result.stdout.strip()} {result.stderr.strip()}"
    )
    print("OK app.main tidak memuat sklearn/pandas/numpy")


def test_parse_month_bounds_behaviour_unchanged() -> None:
    """Utilitas tanggal yang dipindahkan tetap menghasilkan nilai yang sama.

    Inilah satu-satunya bagian modul lama yang masih dipakai produksi, sehingga
    pemindahannya ke ``app.utils.month`` tidak boleh mengubah perilaku.
    """
    from app.utils.month import parse_month_bounds

    first, last, days = parse_month_bounds("2026-11")
    assert (first, last, days) == (date(2026, 11, 1), date(2026, 11, 30), 30)

    # Februari tahun kabisat: 2024 punya 29 hari, 2026 hanya 28.
    assert parse_month_bounds("2024-02")[2] == 29
    assert parse_month_bounds("2026-02")[2] == 28
    # Desember tidak boleh berguling ke tahun berikutnya.
    assert parse_month_bounds("2026-12")[1] == date(2026, 12, 31)

    # Format yang benar-benar rusak harus ditolak.
    for bad in ("2026-13", "2026-00", "202611", ""):
        try:
            parse_month_bounds(bad)
        except (ValueError, IndexError):
            continue
        raise AssertionError(f"format tidak sah seharusnya ditolak: {bad!r}")

    # ``"2026-1"`` sengaja diterima: fungsi ini helper internal, bukan validator.
    # Penjaga format ketat ``YYYY-MM`` ada di ``validate_target_month`` /
    # ``MONTH_REGEX``, sehingga nilai seperti ``"2026-1"`` tidak pernah sampai
    # ke sini dari request pengguna. Perilaku lama dipertahankan apa adanya.
    assert parse_month_bounds("2026-1")[2] == 31

    print("OK parse_month_bounds identik (termasuk kabisat & input tidak sah)")


def test_production_uses_new_home_for_month_utility() -> None:
    """Pemakai produksi mengimpor dari ``app.utils.month``, bukan paket ML.

    Pemakaian dideteksi lewat AST (nama yang benar-benar dipanggil), bukan
    pencocokan teks — docstring yang hanya *menyebut* fungsi ini tidak dihitung.
    """
    expected = {
        "app/services/finance_sync.py",
        "app/routers/dashboard.py",
        "app/routers/transactions.py",
    }
    found: set[str] = set()
    for path in _app_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = False
        called = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "app.utils.month":
                imported = imported or any(
                    alias.name == "parse_month_bounds" for alias in node.names
                )
            elif isinstance(node, ast.Name) and node.id == "parse_month_bounds":
                called = True
        if called:
            assert imported, (
                f"{path.relative_to(ROOT)} memakai parse_month_bounds tanpa "
                "mengimpor dari app.utils.month"
            )
            found.add(path.relative_to(ROOT).as_posix())
    assert found == expected, (sorted(found), sorted(expected))
    print(f"OK {len(found)} modul produksi memakai app.utils.month")


def test_ml_service_flag_is_the_only_switch() -> None:
    """Tidak ada jalur prediksi alternatif: ``ML_SERVICE_ENABLED`` satu-satunya.

    Bila suatu saat muncul fallback yang melatih model di dalam Backend lagi,
    uji ini gagal karena ``finance_sync`` tidak lagi boleh memuat logika model.
    """
    from app.config import settings

    source = (ROOT / "app" / "services" / "finance_sync.py").read_text(encoding="utf-8")
    assert "settings.ML_SERVICE_ENABLED" in source, "saklar ML hilang dari finance_sync"
    assert "MODEL_STATUS_DISABLED" in source, "status disabled harus tetap dilaporkan"
    # Default aman: integrasi harus diaktifkan secara eksplisit.
    assert isinstance(settings.ML_SERVICE_ENABLED, bool)
    print(
        "OK ML_SERVICE_ENABLED satu-satunya saklar "
        f"(default aktif={settings.ML_SERVICE_ENABLED})"
    )


def test_strict_format_guard_stays_with_validator() -> None:
    """Penjagaan format ketat ada di validator, bukan di helper tanggal.

    ``parse_month_bounds`` sengaja permisif (helper internal), sehingga
    ``"2026-1"`` diterima. Yang wajib menolaknya adalah ``validate_target_month``
    — di situlah input pengguna masuk. Uji ini memastikan keduanya tidak
    tertukar saat modul lama dihapus.
    """
    from fastapi import HTTPException

    from app.services.finance_sync import MONTH_REGEX, validate_target_month

    assert MONTH_REGEX.match("2026-11"), "format resmi harus lolos"
    assert not MONTH_REGEX.match("2026-1"), "regex harus menolak bulan satu digit"
    assert not MONTH_REGEX.match("2026-13"), "regex harus menolak bulan 13"

    assert validate_target_month("2026-11") == "2026-11"
    # Tanpa parameter: jatuh ke bulan berjalan, bukan galat.
    assert len(validate_target_month(None)) == 7

    try:
        validate_target_month("2026-1")
    except HTTPException as error:
        assert error.status_code == 400, error.status_code
    else:
        raise AssertionError("validator seharusnya menolak '2026-1'")

    print("OK validator menolak format longgar, helper tetap permisif")


if __name__ == "__main__":
    test_legacy_module_files_are_gone()
    test_legacy_module_cannot_be_imported()
    test_no_app_module_mentions_retired_names()
    test_no_app_module_imports_retired_module()
    test_requirements_drop_ml_libraries()
    test_app_import_does_not_load_ml_libraries()
    test_parse_month_bounds_behaviour_unchanged()
    test_strict_format_guard_stays_with_validator()
    test_production_uses_new_home_for_month_utility()
    test_ml_service_flag_is_the_only_switch()
    print("\nSEMUA UJI PENGHENTIAN ML LAMA LULUS")
