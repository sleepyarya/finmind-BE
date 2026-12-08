"""Perkakas bersama untuk uji integrasi Backend ↔ FinMind-ML.

Modul ini **hanya** menyiapkan bahan: lokasi repo ML, contoh respons resmi,
pembentuk body ``/health``/``/predict``/``/recommend``, dan transport HTTP yang
merekam permintaan. Tidak ada satu pun ``assert`` di sini supaya setiap suite
tetap membaca sebagai daftar pemeriksaan.

Prinsip yang dipegang: contoh respons dibaca dari repo ML, bukan ditulis ulang
di dalam uji. Salinan lokal akan cepat basi dan justru menyembunyikan
perubahan kontrak yang seharusnya menggagalkan uji.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

# =============================================================================
# Lokasi repo ML
# =============================================================================
def _candidate_repo_paths() -> Iterator[Path]:
    """Tebak lokasi repo FinMind-ML dari beberapa kemungkinan susunan folder.

    Urutan sengaja: variabel lingkungan lebih dulu (dipakai CI), lalu susunan
    yang lazim di mesin pengembang, terakhir penelusuran ke atas dari folder uji.
    """
    override = os.getenv("FINMIND_ML_REPO")
    if override:
        yield Path(override)

    override_example = os.getenv("FINMIND_ML_EXAMPLE")
    if override_example:
        # .../outputs/metrics/recommendation_example.json -> akar repo
        yield Path(override_example).resolve().parents[2]

    here = Path(__file__).resolve()
    # tests/integration/ml_fixtures.py -> akar repo Backend
    backend_root = here.parents[2]

    # Susunan repo: <induk>/backend/finmind-BE dan <induk>/Perbaikan/findmind-ml
    for parent in backend_root.parents:
        yield parent / "Perbaikan" / "findmind-ml"
        yield parent / "findmind-ml"

    # Terakhir: sejajar dengan repo Backend.
    yield backend_root.parent / "findmind-ml"
    yield backend_root / "findmind-ml"


def is_ml_repo(path: Path) -> bool:
    """True bila ``path`` terlihat seperti repo FinMind-ML yang lengkap."""
    try:
        return (
            (path / "api" / "schemas.py").is_file()
            and (path / "outputs" / "metrics" / "recommendation_example.json").is_file()
        )
    except OSError:
        return False


def find_ml_repo() -> Optional[Path]:
    """Kembalikan akar repo FinMind-ML yang benar-benar ada, atau ``None``."""
    for candidate in _candidate_repo_paths():
        if is_ml_repo(candidate):
            return candidate.resolve()
    return None


#: Akar repo ML, atau ``None`` bila tidak ditemukan.
ML_REPO: Optional[Path] = find_ml_repo()

#: Jalur contoh respons resmi.
EXAMPLE_PATH: Optional[Path] = (
    ML_REPO / "outputs" / "metrics" / "recommendation_example.json"
    if ML_REPO
    else None
)

#: Jalur skema kontrak milik ML (``extra="forbid"`` dan 22 kunci).
SCHEMAS_PATH: Optional[Path] = ML_REPO / "api" / "schemas.py" if ML_REPO else None


class MLRepoMissing(RuntimeError):
    """Repo FinMind-ML tidak ditemukan sehingga uji kontrak tidak bermakna."""


def require_ml_repo() -> Path:
    """Pastikan repo ML tersedia sebelum uji kontrak dijalankan.

    Uji kontrak yang dilewati diam-diam lebih berbahaya daripada uji yang gagal:
    ia memberi kesan kontrak sudah diperiksa padahal tidak.
    """
    if ML_REPO is None:
        raise MLRepoMissing(
            "Repo FinMind-ML tidak ditemukan. Uji kontrak memerlukan "
            "outputs/metrics/recommendation_example.json dan api/schemas.py. "
            "Set FINMIND_ML_REPO ke akar repo ML."
        )
    return ML_REPO


# =============================================================================
# Contoh respons resmi
# =============================================================================
def load_example() -> dict[str, Any]:
    """Baca ``recommendation_example.json`` milik ML sebagai dokumen utuh."""
    path = EXAMPLE_PATH
    if path is None or not path.is_file():
        raise MLRepoMissing(
            "recommendation_example.json tidak ditemukan. "
            "Set FINMIND_ML_REPO ke akar repo FinMind-ML."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def example_model_block() -> dict[str, Any]:
    """Blok ``model`` resmi — dipakai juga oleh ``/health``."""
    return copy.deepcopy(load_example()["model"])


def example_entry(index: int = 0) -> dict[str, Any]:
    """Satu entri ``recommendations[]`` resmi (default: mahasiswa pertama)."""
    return copy.deepcopy(load_example()["recommendations"][index])


def health_body(**overrides: Any) -> dict[str, Any]:
    """Body ``GET /health`` sesuai ``api/main.py:health``.

    ``health`` mengembalikan ``status``, ``schema_version``, dan ``model``.
    Blok ``model`` berasal dari ``describe_artifact`` lewat
    ``recommendation.describe_model``, sehingga bentuknya identik dengan blok
    ``model`` pada respons rekomendasi.
    """
    body: dict[str, Any] = {
        "status": "ok",
        "schema_version": load_example()["schema_version"],
        "model": example_model_block(),
    }
    body.update(overrides)
    return body


# =============================================================================
# Pembentuk body respons
# =============================================================================
def recommend_body(
    entry: Optional[dict[str, Any]] = None,
    *,
    student: Optional[str] = None,
    as_of: Optional[date] = None,
) -> dict[str, Any]:
    """Dokumen respons ``POST /recommend`` berbentuk kontrak resmi.

    ``api/main.py`` selalu mengembalikan tepat satu entri (``n_students=1``).
    Bila ``student``/``as_of`` diberikan, entri disesuaikan agar menyerupai
    jawaban nyata untuk permintaan tersebut.
    """
    document = load_example()
    chosen = (
        copy.deepcopy(entry) if entry is not None
        else copy.deepcopy(document["recommendations"][0])
    )

    if student is not None:
        chosen["student"] = student
    if as_of is not None:
        chosen["as_of"] = as_of.isoformat()
        chosen["window_start"] = (as_of + timedelta(days=1)).isoformat()
        chosen["window_end"] = (as_of + timedelta(days=7)).isoformat()

    document["recommendations"] = [chosen]
    document["input"] = {
        "transactions": "payload klien",
        "method": chosen["method"],
        "as_of": chosen["as_of"],
        "n_students": 1,
    }
    return document


#: Kunci entri ``/predict``; subset ``/recommend`` tanpa field rekomendasi.
PREDICT_ENTRY_KEYS = (
    "student",
    "as_of",
    "window_start",
    "window_end",
    "horizon_days",
    "method",
    "model_name",
    "predicted_total_expense_7d",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "model_status",
    "usage_warning",
    "clipped",
    "status",
    "history_days",
)


def predict_body(
    entry: Optional[dict[str, Any]] = None,
    *,
    student: Optional[str] = None,
    as_of: Optional[date] = None,
    target_column: str = "total_expense",
) -> dict[str, Any]:
    """Dokumen respons ``POST /predict``.

    ``/predict`` adalah **subset** ``/recommend``: tanpa ``rules``, tanpa
    ``recent_weekly_pace``/``deviation_*``/``level``/``notes``, tetapi menambah
    ``target_column``. Bentuk ini disalin dari ``api/main.py:predict``.
    """
    source = entry if entry is not None else example_entry()
    document = load_example()

    prediction = {key: source.get(key) for key in PREDICT_ENTRY_KEYS}
    prediction["target_column"] = target_column

    if student is not None:
        prediction["student"] = student
    if as_of is not None:
        prediction["as_of"] = as_of.isoformat()
        prediction["window_start"] = (as_of + timedelta(days=1)).isoformat()
        prediction["window_end"] = (as_of + timedelta(days=7)).isoformat()

    return {
        "schema_version": document["schema_version"],
        "model": document["model"],
        "input": {
            "transactions": "payload klien",
            "method": prediction["method"],
            "as_of": prediction["as_of"],
            "n_students": 1,
        },
        "predictions": [prediction],
    }


def insufficient_history_entry(
    *,
    student: str = "2210512001",
    history_days: int = 12,
    tolerance: Optional[float] = None,
    model_status: Optional[str] = None,
    usage_warning: Optional[str] = None,
) -> dict[str, Any]:
    """Entri berstatus ``INSUFFICIENT_HISTORY`` sesuai ``rejected_entry``.

    Bentuknya disalin dari ``recommendation.rejected_entry``: ``as_of`` dan
    ``window_*`` berupa **string kosong** (bukan ``null``), sedangkan
    ``predicted_total_expense_7d``/``lower_bound``/``upper_bound`` bernilai
    ``null``. Klien wajib menormalkan string kosong itu menjadi ``None`` —
    jika tidak, ``date.fromisoformat("")`` akan melempar ``ValueError``.
    """
    model = example_model_block()
    return {
        "student": student,
        "as_of": "",
        "window_start": "",
        "window_end": "",
        "horizon_days": 7,
        "method": "ml",
        "model_name": model["name"],
        "predicted_total_expense_7d": None,
        "lower_bound": None,
        "upper_bound": None,
        "tolerance": model["tolerance_nominal"] if tolerance is None else tolerance,
        "recent_window_days": 28,
        "recent_weekly_pace": None,
        "deviation_nominal": None,
        "deviation_pct": None,
        "level": None,
        "model_status": model_status or model["status"],
        "usage_warning": (
            model["usage_warning"] if usage_warning is None else usage_warning
        ),
        "clipped": False,
        "notes": [],
        "status": "INSUFFICIENT_HISTORY",
        "history_days": history_days,
    }


def insufficient_history_body(
    *, student: str = "2210512001", history_days: int = 12
) -> dict[str, Any]:
    """Dokumen ``/recommend`` lengkap untuk mahasiswa yang riwayatnya kurang."""
    document = load_example()
    document["recommendations"] = [
        insufficient_history_entry(student=student, history_days=history_days)
    ]
    document["input"] = {
        "transactions": "payload klien",
        "method": "ml",
        "as_of": "tanggal terakhir tiap mahasiswa",
        "n_students": 1,
    }
    return document


# =============================================================================
# Transport perekam
# =============================================================================
def make_transport(
    handler: Optional[Callable[[Any], Any]] = None,
    *,
    status_code: int = 200,
    body: Optional[Any] = None,
    recorder: Optional[list[dict[str, Any]]] = None,
) -> Callable[[Any], Any]:
    """Buat handler ``httpx.MockTransport`` yang merekam permintaan.

    Dua cara pakai:

    - ``make_transport(handler=...)`` — handler penuh, dipakai bila uji perlu
      menjawab berbeda per permintaan (mis. ``/health`` vs ``/recommend``).
    - ``make_transport(status_code=..., body=...)`` — jawaban seragam.

    ``recorder`` diisi ringkasan setiap permintaan sehingga uji dapat memeriksa
    apa yang **benar-benar** dikirim ke ML, bukan hanya apa yang dikembalikan.
    """
    import httpx

    log: list[dict[str, Any]] = recorder if recorder is not None else []

    def _record(request: Any) -> dict[str, Any]:
        raw = request.content.decode("utf-8") if request.content else ""
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = None
        log.append(
            {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "content": raw,
                "json": parsed,
                "headers": dict(request.headers),
            }
        )
        return log[-1]

    if handler is None:

        def _default_handler(request: Any) -> Any:
            _record(request)
            if body is None and status_code == 200:
                return httpx.Response(200, json=recommend_body(student="2210512001"))
            if isinstance(body, str):
                return httpx.Response(status_code, text=body)
            return httpx.Response(status_code, json=body)

        return _default_handler

    def _wrapped(request: Any) -> Any:
        _record(request)
        return handler(request)

    return _wrapped


def install_transport(handler: Callable[[Any], Any]) -> Callable[[], None]:
    """Pasang transport tiruan pada ``ml_client``; kembalikan pemulihnya.

    ``ml_client`` membuat ``httpx.Client`` baru di setiap permintaan, jadi yang
    ditambal adalah kelasnya — bukan instance. Pemulih wajib dipanggil agar
    suite berikutnya tidak mewarisi handler palsu.
    """
    import httpx

    from app.services import ml_client

    original = ml_client.httpx.Client

    class _RecordingClient(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    ml_client.httpx.Client = _RecordingClient

    def restore() -> None:
        ml_client.httpx.Client = original

    return restore


# =============================================================================
# Data transaksi kiriman
# =============================================================================
def canonical_payload_transactions(
    student: str = "2210512001", as_of: Optional[date] = None
) -> list[dict[str, Any]]:
    """Transaksi Backend yang sudah dipetakan, siap dibandingkan ke kontrak ML.

    Nilainya sengaja memakai Rupiah penuh (bukan skala 0–1.000 seperti dataset
    latih) untuk memastikan tidak ada pembagian satuan yang tak diinginkan.
    """
    reference = as_of or date.today()
    return [
        {
            "date": (reference - timedelta(days=offset)).isoformat(),
            "student": student,
            "category": category,
            "amount": amount,
        }
        for offset, category, amount in (
            (1, "Food", 25000.0),
            (3, "Transport", 15000.0),
            (6, "Utilities", 900000.0),
            (9, "Stationery", 60000.0),
            (12, "Entertainment", 20000.0),
            (20, "Medical", 42000.0),
        )
    ]


def days_within_as_of(rows: list[dict[str, Any]], as_of: date) -> bool:
    """True bila seluruh tanggal transaksi tidak melewati ``as_of``."""
    for row in rows:
        try:
            if date.fromisoformat(str(row["date"])) > as_of:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True
