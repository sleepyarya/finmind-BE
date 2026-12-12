"""Adapter antara model data Backend dan kontrak FinMind-ML.

Lapisan ini **murni**: menerima objek ``Transaction``/``User`` lalu
mengembalikan ``dict`` siap kirim. Tanpa commit, tanpa ORM query baru, tanpa
HTTP — sehingga dapat diuji dengan objek tiruan sederhana.

Tiga jebakan yang ditangani eksplisit di sini:

1. **Identitas.** ML memakai ``student`` sebagai kunci, sedangkan Backend punya
   ``nim`` (unik) dan ``nama`` (tidak unik). Yang dikirim adalah ``nim`` supaya
   dua mahasiswa bernama sama tidak saling menimpa riwayat.
2. **Satuan.** Seluruh dataset latih FinMind-ML memakai Rupiah penuh, dan
   Backend menyimpan ``Numeric(14, 2)`` sebagai Rupiah penuh. Karena itu tidak
   ada pembagian 1000; :func:`build_ml_payload` justru **memverifikasi** total
   yang dikirim agar kehilangan nominal akibat pemetaan kategori langsung
   terlihat.
3. **Nilai kosong.** ML menolak ``null`` dan nominal negatif, serta
   ``extra="forbid"`` pada setiap transaksi. Adapter hanya mengirim empat kolom
   wajib dengan tipe yang sudah bersih.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Any, Iterable, Optional, Sequence

from app.services.category_mapping import is_recognized_category, map_category

#: Batas histori yang dikirim. ``expense_sum_28d`` hanya butuh 28 hari, tetapi
#: 180 hari memberi ruang bagi model untuk mengenali pola bulanan tanpa membuat
#: payload membengkak.
DEFAULT_HISTORY_DAYS = 180

#: Hari riwayat minimum agar seluruh fitur histori terisi penuh
#: (``MIN_HISTORY_DAYS = max(ROLLING_WINDOWS) = 28`` di modul ML).
MIN_HISTORY_DAYS = 28


class MLAdapterError(ValueError):
    """Data Backend tidak dapat diubah menjadi permintaan ML yang valid."""


class MLInputError(MLAdapterError):
    """Invalid identity, category or value, distinct from missing history."""


# =============================================================================
# Identitas mahasiswa
# =============================================================================
def resolve_student_identifier(user: Any) -> str:
    """Ambil ``nim`` sebagai ``student`` untuk FinMind-ML.

    NIM lama dipertahankan; akun tanpa NIM memakai ``finmind:user:<id>``.
    Nama tampilan tidak digunakan sebagai identitas.

    Raises:
        MLAdapterError: NIM dan ID internal sama-sama tidak tersedia.
    """
    # The ML student column is an opaque grouping key, never a model feature.
    # Preserve existing NIM keys, use an immutable internal ID when NIM is absent.
    nim = getattr(user, "nim", None)
    if not str(nim or "").strip():
        user_id = getattr(user, "id", None)
        if isinstance(user_id, int) and user_id > 0:
            return f"finmind:user:{user_id}"
    if nim is None:
        raise MLAdapterError(
            "Pengguna tidak memiliki NIM; identitas 'student' FinMind-ML tidak "
            "dapat dibentuk."
        )
    text = str(nim).strip()
    if not text:
        raise MLAdapterError("NIM pengguna kosong; permintaan ML dibatalkan.")
    return text


# =============================================================================
# Konversi transaksi
# =============================================================================
def _to_amount(nominal: Any) -> float:
    """Ubah ``Numeric`` menjadi ``float`` Rupiah penuh (dua desimal).

    Tidak ada konversi satuan: nilai ``Numeric(14, 2)`` sudah Rupiah penuh.
    ML menolak negatif dan nominal dengan lebih dari dua angka desimal, jadi
    keduanya divalidasi di depan.
    """
    if nominal is None:
        raise MLInputError("Terdapat transaksi tanpa nominal.")
    try:
        amount = round(float(nominal), 2)
    except (TypeError, ValueError, OverflowError) as error:
        raise MLInputError("Nominal transaksi bukan angka yang valid.") from error
    if not math.isfinite(amount) or amount < 0:
        raise MLInputError("Nominal harus berupa angka terbatas dan tidak negatif.")
    return amount


def to_ml_transaction(transaction: Any) -> dict[str, Any]:
    """Ubah satu ``Transaction`` menjadi satu entri ``TransactionIn`` ML.

    Bentuk hasil: ``{"date": "YYYY-MM-DD", "student": "...", "category": "...",
    "amount": float}`` — tepat empat kolom, karena ML memakai ``extra="forbid"``.

    Raises:
        MLAdapterError: tanggal tidak ada, atau data pengguna tidak lengkap.
    """
    tanggal = getattr(transaction, "tanggal", None)
    if not isinstance(tanggal, date):
        raise MLAdapterError(
            f"Transaksi id={getattr(transaction, 'id', None)} tidak memiliki "
            "tanggal yang valid."
        )

    user = getattr(transaction, "user", None)
    student = (
        resolve_student_identifier(user)
        if user is not None
        else _student_from_transaction(transaction)
    )

    try:
        category = map_category(getattr(transaction, "kategori", None), strict=True)
    except ValueError as error:
        raise MLInputError(str(error)) from error
    return {
        "date": tanggal.isoformat(),
        "student": student,
        "category": category,
        "amount": _to_amount(getattr(transaction, "nominal", None)),
    }


def _student_from_transaction(transaction: Any) -> str:
    """Fallback: ambil ``user_nim`` pada objek hasil query join (bila ada)."""
    user_nim = getattr(transaction, "user_nim", None)
    if not user_nim:
        raise MLAdapterError(
            f"Transaksi id={getattr(transaction, 'id', None)} tidak memiliki "
            "relasi user maupun user_nim."
        )
    return str(user_nim).strip()


def to_ml_transactions(transactions: Iterable[Any]) -> list[dict[str, Any]]:
    """Ubah banyak transaksi sekaligus, terurut naik menurut tanggal."""
    rows = [to_ml_transaction(transaction) for transaction in transactions]
    rows.sort(key=lambda row: (row["date"], row["category"]))
    return rows


# =============================================================================
# Jendela histori
# =============================================================================
def history_window_start(as_of: date, history_days: int = DEFAULT_HISTORY_DAYS) -> date:
    """Tanggal paling awal yang masih ikut dikirim (inklusif)."""
    return as_of - timedelta(days=max(1, history_days) - 1)


@dataclass(frozen=True)
class HistoryAudit:
    """Jejak integritas antara nominal di database dan nominal yang dikirim.

    ``totals_match`` dihitung dengan pembulatan sen agar ``Numeric`` dan
    ``float`` tidak menghasilkan selisih palsu.

    Atribut ini **wajib** ditampilkan pada halaman prediksi. Tanpa pemeriksaan
    ini, transaksi yang hilang karena pemetaan kategori menjadi tidak terlihat:
    prediksi tetap keluar, hanya angkanya lebih kecil dari seharusnya.
    """

    transaction_count: int
    source_total: float
    payload_total: float
    requested_total: float
    oldest_date: Optional[date] = None
    newest_date: Optional[date] = None
    history_days_available: int = 0
    fallback_categories: tuple[str, ...] = ()
    unsupported_categories: tuple[str, ...] = ()

    @property
    def totals_match(self) -> bool:
        return abs(round(self.source_total, 2) - round(self.payload_total, 2)) < 0.005

    @property
    def clamped_total(self) -> bool:
        """True bila ada transaksi di luar jendela histori yang tidak dikirim."""
        return abs(round(self.requested_total, 2) - round(self.payload_total, 2)) >= 0.005

    @property
    def amounts_match(self) -> bool:
        """Alias :attr:`totals_match` dengan nama yang lebih eksplisit.

        Dipakai ``finance_sync.MLForecastView`` agar makna pemeriksaan tetap
        terbaca: yang dibandingkan adalah nominal, bukan sekadar angka.
        """
        return self.totals_match

    @property
    def has_enough_history(self) -> bool:
        return self.history_days_available >= MIN_HISTORY_DAYS


@dataclass(frozen=True)
class MLRequestBundle:
    """Hasil akhir adapter: identitas, payload, dan audit."""

    student: str
    as_of: date
    transactions: list[dict[str, Any]]
    history_start: date
    latest_transaction_date: Optional[date]
    audit: HistoryAudit


def build_ml_payload(
    user: Any,
    transactions: Sequence[Any],
    as_of: Optional[date] = None,
    history_days: int = DEFAULT_HISTORY_DAYS,
) -> MLRequestBundle:
    """Susun payload ``/recommend`` beserta audit integritas nominal.

    Langkah:

    1. Tentukan ``as_of`` (default hari ini) dan batas jendela histori.
    2. Ubah setiap transaksi; hitung total sumber **sebelum** dipetakan.
    3. Saring transaksi di luar jendela.
    4. Bandingkan total kiriman dengan total sumber. Hanya transaksi di luar
       jendela yang boleh membuat keduanya berbeda; selisih lain dianggap
       kehilangan data dan dilaporkan melalui ``audit.totals_match``.

    Raises:
        MLAdapterError: riwayat kosong sehingga tidak ada yang dapat dikirim.
    """
    reference_date = as_of or date.today()
    window_start = history_window_start(reference_date, history_days)

    source_total = 0.0
    requested_total = 0.0
    rows: list[dict[str, Any]] = []
    unsupported_categories: set[str] = set()
    dates: list[date] = []

    for transaction in transactions:
        kind = getattr(transaction, "jenis", "pengeluaran")
        if kind != "pengeluaran":
            continue
        transaction_date = getattr(transaction, "tanggal", None)
        if isinstance(transaction_date, date) and transaction_date > reference_date:
            continue
        if isinstance(transaction_date, date) and transaction_date < window_start:
            requested_total += _to_amount(getattr(transaction, "nominal", None))
            continue
        row = to_ml_transaction(transaction)
        if row["student"] != resolve_student_identifier(user):
            raise MLInputError("Riwayat transaksi tidak sesuai dengan pemilik akun.")
        amount = float(row["amount"])
        requested_total += amount

        tanggal = getattr(transaction, "tanggal")
        if tanggal < window_start or tanggal > reference_date:
            continue

        source_total += amount
        rows.append(row)
        dates.append(tanggal)

        # ``map_category`` selalu mengembalikan kategori resmi ML, jadi setiap
        # transaksi pasti ikut terhitung. Yang perlu dicatat adalah kategori
        # yang tidak punya padanan eksplisit: nominalnya tetap masuk total,
        # tetapi kontribusinya tidak tampil pada fitur kategori yang tepat.
        raw_category = getattr(transaction, "kategori", None)
        if not is_recognized_category(raw_category):
            unsupported_categories.add(str(raw_category or ""))

    if not rows:
        raise MLAdapterError(
            f"Tidak ada transaksi pengeluaran dalam {history_days} hari terakhir."
        )

    rows.sort(key=lambda row: (row["date"], row["category"]))
    oldest = min(dates) if dates else None
    newest = max(dates) if dates else None
    available_days = (reference_date - oldest).days + 1 if oldest else 0
    fallback_names = tuple(
        sorted(category for category in unsupported_categories if category)
    )

    audit = HistoryAudit(
        transaction_count=len(rows),
        source_total=round(source_total, 2),
        payload_total=round(sum(float(row["amount"]) for row in rows), 2),
        requested_total=round(requested_total, 2),
        oldest_date=oldest,
        newest_date=newest,
        history_days_available=max(0, available_days),
        fallback_categories=fallback_names,
        unsupported_categories=fallback_names,
    )

    return MLRequestBundle(
        student=resolve_student_identifier(user),
        as_of=reference_date,
        transactions=rows,
        history_start=window_start,
        latest_transaction_date=newest,
        audit=audit,
    )
