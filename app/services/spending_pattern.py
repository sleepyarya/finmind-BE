"""Analisis Pola Konsumsi berbasis statistik deskriptif dan aturan ambang tetap.

Modul ini **bukan** Machine Learning dan **tidak** memakai K-Means. Tidak ada
centroid, tidak ada iterasi, tidak ada silhouette, dan tidak ada pemanggilan ke
FinMind-ML. Seluruh angka berasal dari tabel ``transactions`` dan dapat
diverifikasi ulang secara manual.

Prinsip yang dijaga ketat di sini:

1. **Pengeluaran saja.** Setiap query memfilter
   ``Transaction.jenis == TransactionType.PENGELUARAN.value``. Pemasukan hanya
   dipakai sebagai pembanding ``expense_share_of_income``, tidak pernah
   dijumlahkan ke total pengeluaran.
2. **Batas tanggal eksplisit.** ``tanggal >= first_day`` dan
   ``tanggal <= last_day`` selalu diterapkan, sehingga transaksi bulan lain
   tidak bocor ke periode target.
3. **Milik pengguna.** Setiap query memfilter ``Transaction.user_id``.
4. **Tidak mengarang angka.** Tanpa data, seluruh statistik bernilai 0/``None``
   dan hanya indikator ``NO_DATA`` yang dikirim -- tidak ada pola palsu.
5. **Pemisahan perhitungan dari I/O.** Fungsi ``build_*`` menerima daftar
   transaksi yang sudah diambil, sehingga dapat diuji tanpa database.

Ambang nominal memakai batas tetap (bukan kuantil) agar dapat diuji tepat di
batasnya dan angkanya konsisten antar pengguna.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional, Sequence

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.transaction import Transaction, TransactionType
from app.utils.month import parse_month_bounds

#: Jumlah transaksi minimal agar pola dianggap layak disimpulkan. Di bawah ini
#: UI diminta menampilkan keadaan "data belum cukup", bukan grafik yang
#: sebenarnya hanya menggambarkan satu-dua transaksi.
MIN_SAMPLE_FOR_PATTERN = 10

#: Jumlah transaksi minimal agar deteksi anomali IQR bermakna. Kuartil dari
#: sampel di bawah ~10 titik sangat tidak stabil: satu nilai ekstrem saja dapat
#: menarik Q3 sehingga anomali justru lolos dari pagar.
MIN_SAMPLE_FOR_OUTLIERS = 10

#: Batas jumlah anomali yang dikirim agar respons tetap ringkas.
MAX_OUTLIERS = 5

#: Ambang aturan indikator. Ditulis sebagai konstanta agar nilainya dapat
#: dirujuk ulang oleh test dan tidak tersebar sebagai angka ajaib.
DOMINANT_CATEGORY_SHARE_PERCENT = 40.0
HIGH_FREQUENCY_SMALL_COUNT_SHARE_PERCENT = 60.0
LARGE_TICKET_SHARE_PERCENT = 35.0
WEEKEND_BASELINE_SHARE_PERCENT = (2.0 / 7.0) * 100.0
WEEKEND_SPIKE_MULTIPLIER = 1.25
MOMENTUM_SIGNIFICANT_PERCENT = 15.0

#: Label hari (ISO: 1 = Senin).
WEEKDAY_LABELS = ("Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min")

#: Nama pengganti untuk transaksi lama yang kolom kategorinya kosong.
UNCATEGORIZED_LABEL = "Tanpa Kategori"

METHOD_NAME = "rule_based_descriptive_statistics"
METHOD_NOTE = (
    "Analisis statistik deskriptif dan aturan ambang tetap atas transaksi "
    "pengeluaran Anda. Tidak memakai model Machine Learning maupun "
    "klasterisasi K-Means: tidak ada centroid, iterasi, atau skor silhouette."
)


@dataclass(frozen=True)
class SpendingBucket:
    """Satu rentang nominal dengan batas inklusif.

    ``max_nominal = None`` berarti tanpa batas atas. Batas bawah dan atas
    inklusif serta tidak tumpang tindih: tepat ``25.000`` masuk ``mikro``,
    sedangkan ``25.001`` sudah masuk ``menengah``.
    """

    key: str
    label: str
    min_nominal: float
    max_nominal: Optional[float]

    def contains(self, nominal: float) -> bool:
        if nominal < self.min_nominal:
            return False
        if self.max_nominal is None:
            return True
        return nominal <= self.max_nominal

    def as_definition(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "min_nominal": self.min_nominal,
            "max_nominal": self.max_nominal,
        }


#: Urutan bucket dipakai untuk tampilan sekaligus pengujian batas.
SPENDING_BUCKETS: tuple[SpendingBucket, ...] = (
    SpendingBucket(
        key="mikro",
        label="Nominal Kecil",
        min_nominal=0.0,
        max_nominal=25_000.0,
    ),
    SpendingBucket(
        key="menengah",
        label="Nominal Menengah",
        min_nominal=25_000.0,
        max_nominal=100_000.0,
    ),
    SpendingBucket(
        key="besar",
        label="Nominal Besar",
        min_nominal=100_000.0,
        max_nominal=None,
    ),
)


class InvalidPeriodError(ValueError):
    """Periode ``YYYY-MM`` tidak dapat diurai menjadi rentang tanggal.

    Dilempar oleh :func:`resolve_period` dan diterjemahkan router menjadi HTTP
    400, sehingga tidak pernah berakhir sebagai 500.
    """


@dataclass(frozen=True)
class PeriodWindow:
    """Rentang tanggal efektif untuk analisis."""

    target_month: str
    first_day: date
    last_day: date
    days_in_month: int
    days_elapsed: int
    is_current_month: bool

    @property
    def previous_month(self) -> str:
        """Periode ``YYYY-MM`` bulan sebelumnya."""
        if self.first_day.month == 1:
            return f"{self.first_day.year - 1:04d}-12"
        return f"{self.first_day.year:04d}-{self.first_day.month - 1:02d}"

    @property
    def weeks_elapsed(self) -> float:
        """Jumlah minggu berjalan; penyebut ``frequency_per_week``."""
        return max(self.days_elapsed / 7.0, 1.0)


def resolve_period(target_month: str, today: Optional[date] = None) -> PeriodWindow:
    """Bangun :class:`PeriodWindow` dari ``YYYY-MM``.

    ``days_elapsed`` adalah hari yang **sudah berjalan** pada periode: untuk
    bulan berjalan dipotong sampai ``today``, untuk bulan lampau sama dengan
    jumlah hari dalam bulan. Periode di masa depan menghasilkan ``0`` sehingga
    ``avg_per_day`` tidak mengarang pembagi.

    :raises InvalidPeriodError: bila format atau nilai bulan tidak valid.
    """
    cleaned = (target_month or "").strip()
    try:
        first_day, last_day, days_in_month = parse_month_bounds(cleaned)
    except (ValueError, TypeError) as error:  # format salah / bulan di luar 1-12
        raise InvalidPeriodError(
            f"Periode '{target_month}' tidak valid. "
            "Gunakan format YYYY-MM (contoh: 2026-11)."
        ) from error

    reference = today or date.today()
    current_key = (reference.year, reference.month)
    period_key = (first_day.year, first_day.month)

    if current_key == period_key:
        days_elapsed = min(reference.day, days_in_month)
    elif current_key > period_key:
        days_elapsed = days_in_month
    else:
        # Periode di masa depan: belum ada hari yang berjalan.
        days_elapsed = 0

    return PeriodWindow(
        target_month=f"{first_day.year:04d}-{first_day.month:02d}",
        first_day=first_day,
        last_day=last_day,
        days_in_month=days_in_month,
        days_elapsed=days_elapsed,
        is_current_month=current_key == period_key,
    )


# ---------------------------------------------------------------------------
# Helper statistik murni (tanpa database) -- mudah diuji langsung
# ---------------------------------------------------------------------------
def _median(values: Sequence[float]) -> float:
    """Median; ``0.0`` untuk deret kosong (bukan ``NaN`` yang tak bisa di-JSON)."""
    if not values:
        return 0.0
    return float(statistics.median(values))


def _std_dev(values: Sequence[float]) -> float:
    """Simpangan baku sampel (``n-1``); ``0.0`` bila kurang dari dua nilai."""
    if len(values) < 2:
        return 0.0
    return float(statistics.stdev(values))


def _share(part: float, whole: float) -> float:
    """Persentase ``part`` terhadap ``whole``; ``0.0`` bila ``whole`` nol."""
    if whole <= 0:
        return 0.0
    return (part / whole) * 100.0


def _ratio(part: float, whole: float) -> Optional[float]:
    """Rasio 0-1; ``None`` bila ``whole`` nol (tidak ada dasar pembanding)."""
    if whole <= 0:
        return None
    return part / whole


def _rupiah(value: float) -> str:
    """Format angka menjadi teks Rupiah tanpa desimal, mis. ``Rp1.250.000``."""
    return f"Rp{round(value):,}".replace(",", ".")


def _category_of(transaction: Transaction) -> str:
    """Nama kategori yang aman ditampilkan (kolom ``kategori`` boleh kosong)."""
    raw = (transaction.kategori or "").strip()
    return raw or UNCATEGORIZED_LABEL


def _bucket_of(nominal: float) -> SpendingBucket:
    """Bucket pertama yang memuat ``nominal``.

    Nominal negatif tidak mungkin ada karena model menjamin ``nominal > 0``;
    bila tetap muncul, nilainya masuk bucket pertama agar tidak ada transaksi
    yang hilang dari perhitungan.
    """
    for bucket in SPENDING_BUCKETS:
        if bucket.contains(nominal):
            return bucket
    return SPENDING_BUCKETS[-1]


# ---------------------------------------------------------------------------
# Agregasi: ringkasan
# ---------------------------------------------------------------------------
def aggregate_summary(
    expenses: Sequence[Transaction],
    *,
    total_income: float,
    window: PeriodWindow,
) -> dict[str, Any]:
    """Hitung ringkasan statistik dari transaksi pengeluaran periode ini.

    ``total_income`` hanya dipakai untuk ``expense_share_of_income`` dan tidak
    pernah ditambahkan ke ``total_expense``.
    """
    nominals = [float(transaction.nominal) for transaction in expenses]
    total_expense = float(sum(nominals))
    count = len(nominals)

    active_days = len({transaction.tanggal for transaction in expenses})
    # Pembagi hari berjalan minimal 1 agar tidak pernah membagi nol, termasuk
    # untuk periode di masa depan (days_elapsed = 0).
    elapsed_divisor = max(window.days_elapsed, 1)
    share_of_income = _ratio(total_expense, float(total_income))

    return {
        "total_expense": round(total_expense, 2),
        "transaction_count": count,
        "avg_per_transaction": round(total_expense / count, 2) if count else 0.0,
        "median_transaction": round(_median(nominals), 2),
        "max_transaction": round(max(nominals), 2) if nominals else 0.0,
        "min_transaction": round(min(nominals), 2) if nominals else 0.0,
        "std_dev_transaction": round(_std_dev(nominals), 2),
        "active_days": active_days,
        "avg_per_active_day": (
            round(total_expense / active_days, 2) if active_days else 0.0
        ),
        "avg_per_day": round(total_expense / elapsed_divisor, 2),
        "total_income": round(float(total_income), 2),
        "expense_share_of_income": (
            None if share_of_income is None else round(share_of_income, 4)
        ),
    }


# ---------------------------------------------------------------------------
# Agregasi: distribusi kategori
# ---------------------------------------------------------------------------
def build_category_distribution(
    expenses: Sequence[Transaction],
) -> list[dict[str, Any]]:
    """Distribusi total, persentase, dan frekuensi per kategori.

    Diurutkan dari total terbesar; kategori dengan total sama diurutkan menurut
    nama agar hasil deterministik antar pemanggilan.
    """
    total_expense = float(sum(float(item.nominal) for item in expenses))

    grouped: dict[str, list[float]] = {}
    for transaction in expenses:
        grouped.setdefault(_category_of(transaction), []).append(
            float(transaction.nominal)
        )

    rows: list[dict[str, Any]] = []
    for kategori, nominals in grouped.items():
        subtotal = float(sum(nominals))
        rows.append(
            {
                "kategori": kategori,
                "total": round(subtotal, 2),
                "share_percent": round(_share(subtotal, total_expense), 2),
                "transaction_count": len(nominals),
                "avg_nominal": round(subtotal / len(nominals), 2),
                "max_nominal": round(max(nominals), 2),
            }
        )

    rows.sort(key=lambda row: (-row["total"], row["kategori"]))
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows


# ---------------------------------------------------------------------------
# Agregasi: bucket nominal
# ---------------------------------------------------------------------------
def build_amount_buckets(
    expenses: Sequence[Transaction], window: PeriodWindow
) -> list[dict[str, Any]]:
    """Statistik per rentang nominal, selalu tiga baris walau ada yang kosong.

    Baris kosong tetap dikirim (``count = 0``) supaya klien dapat menggambar
    ketiga kelompok tanpa menebak mana yang tidak ada datanya.
    """
    total_expense = float(sum(float(item.nominal) for item in expenses))
    total_count = len(expenses)

    per_bucket: dict[str, list[Transaction]] = {
        bucket.key: [] for bucket in SPENDING_BUCKETS
    }
    for transaction in expenses:
        per_bucket[_bucket_of(float(transaction.nominal)).key].append(transaction)

    rows: list[dict[str, Any]] = []
    for bucket in SPENDING_BUCKETS:
        members = per_bucket[bucket.key]
        subtotal = float(sum(float(item.nominal) for item in members))

        # Kategori teratas di dalam bucket ini (maksimal tiga).
        category_totals: dict[str, float] = {}
        for transaction in members:
            name = _category_of(transaction)
            category_totals[name] = category_totals.get(name, 0.0) + float(
                transaction.nominal
            )
        top_categories = [
            name
            for name, _ in sorted(
                category_totals.items(), key=lambda pair: (-pair[1], pair[0])
            )[:3]
        ]

        row: dict[str, Any] = bucket.as_definition()
        row.update(
            {
                "count": len(members),
                "total": round(subtotal, 2),
                "share_percent": round(_share(len(members), total_count), 2),
                "total_share_percent": round(_share(subtotal, total_expense), 2),
                "avg_nominal": (
                    round(subtotal / len(members), 2) if members else 0.0
                ),
                "frequency_per_week": round(len(members) / window.weeks_elapsed, 2),
                "sample_kategori": top_categories,
            }
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Agregasi: pola waktu
# ---------------------------------------------------------------------------
def build_temporal_pattern(
    expenses: Sequence[Transaction], window: PeriodWindow
) -> dict[str, Any]:
    """Pola waktu: per hari sepekan, per minggu kalender, per tanggal, weekend.

    ``per_weekday`` **selalu** berisi tujuh entri (Senin-Minggu) termasuk hari
    tanpa transaksi, agar klien dapat menggambar grafik batang tanpa lubang.
    """
    weekday_totals: dict[int, list[float]] = {day: [] for day in range(1, 8)}
    week_totals: dict[int, list[float]] = {}
    daily: dict[date, list[float]] = {}

    for transaction in expenses:
        nominal = float(transaction.nominal)
        weekday_totals[transaction.tanggal.isoweekday()].append(nominal)

        week_index = ((transaction.tanggal.day - 1) // 7) + 1
        week_totals.setdefault(week_index, []).append(nominal)

        daily.setdefault(transaction.tanggal, []).append(nominal)

    per_weekday: list[dict[str, Any]] = []
    for day in range(1, 8):
        nominals = weekday_totals[day]
        subtotal = float(sum(nominals))
        per_weekday.append(
            {
                "weekday": day,
                "label": WEEKDAY_LABELS[day - 1],
                "total": round(subtotal, 2),
                "count": len(nominals),
                "avg": round(subtotal / len(nominals), 2) if nominals else 0.0,
            }
        )

    per_week_of_month: list[dict[str, Any]] = []
    for week in sorted(week_totals):
        nominals = week_totals[week]
        start_day = (week - 1) * 7 + 1
        per_week_of_month.append(
            {
                "week": week,
                "start_day": start_day,
                "end_day": min(start_day + 6, window.days_in_month),
                "total": round(float(sum(nominals)), 2),
                "count": len(nominals),
            }
        )

    per_day = [
        {
            "date": day.isoformat(),
            "total": round(float(sum(daily[day])), 2),
            "count": len(daily[day]),
        }
        for day in sorted(daily)
    ]

    # Akhir pekan = Sabtu (6) dan Minggu (7).
    weekend_total = float(sum(weekday_totals[6]) + sum(weekday_totals[7]))
    weekday_total = float(
        sum(
            sum(weekday_totals[day]) for day in range(1, 6)
        )
    )
    all_total = weekend_total + weekday_total

    busiest: Optional[dict[str, Any]] = None
    if expenses:
        # max() mempertahankan entri pertama pada nilai sama -> hari terawal.
        busiest = max(per_weekday, key=lambda row: (row["total"], -row["weekday"]))

    return {
        "per_weekday": per_weekday,
        "per_week_of_month": per_week_of_month,
        "per_day": per_day,
        "weekend_vs_weekday": {
            "weekend_total": round(weekend_total, 2),
            "weekday_total": round(weekday_total, 2),
            "weekend_share_percent": round(_share(weekend_total, all_total), 2),
        },
        "busiest_weekday": busiest,
    }


# ---------------------------------------------------------------------------
# Momentum: perbandingan dengan periode sebelumnya
# ---------------------------------------------------------------------------
def build_momentum(
    current_total: float, previous_total: float, previous_month: str
) -> dict[str, Any]:
    """Bandingkan total periode ini dengan bulan sebelumnya.

    Bila ``previous_total`` nol, ``change_percent`` bernilai ``None`` dan
    ``direction`` ``unknown``. Sengaja tidak diisi 100% atau 0%: keduanya akan
    mengarang pembanding yang tidak ada.
    """
    change_nominal = current_total - previous_total

    if previous_total <= 0:
        percent: Optional[float] = None
        direction = "unknown"
    else:
        percent = round(_share(change_nominal, previous_total), 2)
        if abs(percent) < 0.01:
            direction = "flat"
        elif percent > 0:
            direction = "up"
        else:
            direction = "down"

    return {
        "previous_month": previous_month,
        "previous_total": round(float(previous_total), 2),
        "change_nominal": round(change_nominal, 2),
        "change_percent": percent,
        "direction": direction,
    }


# ---------------------------------------------------------------------------
# Deteksi anomali (IQR) -- bukan clustering
# ---------------------------------------------------------------------------
def detect_outliers(
    expenses: Sequence[Transaction],
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Cari transaksi dengan nominal jauh di atas sebaran memakai pagar IQR.

    Ambang: ``Q3 + 1.5 * IQR``. Bila ``IQR = 0`` (mis. semua nominal sama),
    seluruh data dianggap wajar sehingga daftar kosong -- bukan semua transaksi
    ditandai anomali.

    Mengembalikan ``(baris_anomali, catatan)``; ``catatan`` menjelaskan mengapa
    daftar kosong sehingga UI tidak menampilkan "tidak ada anomali" secara
    menyesatkan saat sampelnya memang belum layak dianalisis.
    """
    count = len(expenses)
    if count < MIN_SAMPLE_FOR_OUTLIERS:
        return [], (
            f"Deteksi anomali memerlukan minimal {MIN_SAMPLE_FOR_OUTLIERS} "
            f"transaksi; periode ini hanya {count}."
        )

    nominals = sorted(float(item.nominal) for item in expenses)
    q1, _, q3 = statistics.quantiles(nominals, n=4, method="inclusive")
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    median = _median(nominals)

    # Sengaja tidak berhenti saat ``IQR == 0``. Bila mayoritas nominal identik,
    # IQR memang nol, tetapi nilai yang jauh lebih besar tetap harus terdeteksi:
    # dengan pagar ``Q3 + 1.5 * IQR`` batasnya menjadi ``Q3``, sehingga nilai
    # ekstrem tetap tertangkap. Berhenti lebih awal justru menyembunyikan
    # anomali yang paling nyata (mis. sembilan transaksi Rp10.000 dan satu
    # transaksi Rp5.000.000).
    flagged = [
        transaction
        for transaction in expenses
        if float(transaction.nominal) > upper_fence
    ]
    # Yang paling ekstrem lebih dulu; id dipakai agar urutan stabil.
    flagged.sort(key=lambda item: (-float(item.nominal), item.id))

    rows = [
        {
            "transaction_id": transaction.id,
            "tanggal": transaction.tanggal.isoformat(),
            "kategori": _category_of(transaction),
            "nominal": round(float(transaction.nominal), 2),
            "ratio_to_median": (
                round(float(transaction.nominal) / median, 2) if median > 0 else 0.0
            ),
        }
        for transaction in flagged[:MAX_OUTLIERS]
    ]

    if not rows:
        return [], (
            f"Tidak ada transaksi di atas batas wajar {_rupiah(upper_fence)} "
            "(Q3 + 1,5 x IQR)."
        )
    return rows, None


# ---------------------------------------------------------------------------
# Insight otomatis berbasis aturan
# ---------------------------------------------------------------------------
def evaluate_indicators(
    *,
    summary: dict[str, Any],
    categories: Sequence[dict[str, Any]],
    buckets: Sequence[dict[str, Any]],
    temporal: dict[str, Any],
    momentum: dict[str, Any],
    window: PeriodWindow,
) -> list[dict[str, Any]]:
    """Terjemahkan angka hasil perhitungan menjadi insight terstruktur.

    Setiap ``description`` menyebut nilai aktual periode ini, sehingga tidak ada
    kalimat yang bisa muncul tanpa didukung data. Urutan indikator dibuat tetap
    (kategori, perilaku, tren, keterbatasan) agar UI tidak berkedip antar
    pemanggilan.
    """
    indicators: list[dict[str, Any]] = []

    def add(
        code: str,
        severity: str,
        title: str,
        description: str,
        metric_value: Optional[float] = None,
        metric_unit: Optional[str] = None,
    ) -> None:
        indicators.append(
            {
                "code": code,
                "severity": severity,
                "title": title,
                "description": description,
                "metric_value": (
                    None if metric_value is None else round(metric_value, 2)
                ),
                "metric_unit": metric_unit,
            }
        )

    count = int(summary["transaction_count"])
    total_expense = float(summary["total_expense"])

    if count == 0:
        # Tanpa data: satu-satunya insight yang jujur. Tidak ada angka palsu.
        add(
            "NO_DATA",
            "info",
            "Belum ada transaksi pengeluaran",
            (
                f"Tidak ada transaksi pengeluaran tercatat pada "
                f"{window.target_month}. Analisis pola belum dapat dijalankan; "
                "catat pengeluaran terlebih dahulu."
            ),
            metric_value=0.0,
            metric_unit="count",
        )
        return indicators

    top = categories[0] if categories else None
    if top is not None:
        share = float(top["share_percent"])
        # "Mendominasi" berarti benar-benar melewati ambang. Tepat di ambang
        # (mis. 40.00%) masih dilaporkan sebagai kategori terbesar saja, agar
        # labelnya tidak berubah hanya karena pembulatan.
        if share > DOMINANT_CATEGORY_SHARE_PERCENT:
            add(
                "DOMINANT_CATEGORY",
                "attention",
                f"{top['kategori']} mendominasi pengeluaran",
                (
                    f"{top['kategori']} menyerap {share:.2f}% dari total "
                    f"pengeluaran ({_rupiah(top['total'])} dari "
                    f"{_rupiah(total_expense)}) melalui "
                    f"{top['transaction_count']} transaksi."
                ),
                metric_value=share,
                metric_unit="percent",
            )
        else:
            add(
                "TOP_CATEGORY",
                "info",
                f"Pengeluaran terbesar: {top['kategori']}",
                (
                    f"{top['kategori']} adalah kategori terbesar dengan "
                    f"{_rupiah(top['total'])} ({share:.2f}% dari total) dari "
                    f"{top['transaction_count']} transaksi."
                ),
                metric_value=share,
                metric_unit="percent",
            )

    # --- Frekuensi transaksi kecil -----------------------------------------
    mikro = next((row for row in buckets if row["key"] == "mikro"), None)
    if mikro is not None and count >= 3:
        count_share = float(mikro["share_percent"])
        if count_share >= HIGH_FREQUENCY_SMALL_COUNT_SHARE_PERCENT:
            mikro_ceiling = _rupiah(SPENDING_BUCKETS[0].max_nominal or 0)
            add(
                "HIGH_FREQUENCY_SMALL",
                "attention",
                "Pengeluaran kecil berulang",
                (
                    f"{mikro['count']} dari {count} transaksi "
                    f"({count_share:.2f}%) bernilai sampai {mikro_ceiling}, "
                    "tetapi hanya menyumbang "
                    f"{float(mikro['total_share_percent']):.2f}% nominal. "
                    "Pola ini sering luput dari anggaran."
                ),
                metric_value=count_share,
                metric_unit="percent",
            )

    # --- Transaksi bernominal besar ----------------------------------------
    besar = next((row for row in buckets if row["key"] == "besar"), None)
    if besar is not None and besar["count"] > 0:
        besar_share = float(besar["total_share_percent"])
        if besar_share >= LARGE_TICKET_SHARE_PERCENT:
            besar_floor = _rupiah(SPENDING_BUCKETS[-1].min_nominal)
            add(
                "LARGE_TICKET_RISK",
                "alert",
                "Beban pengeluaran besar",
                (
                    f"{besar['count']} transaksi di atas {besar_floor} menyerap "
                    f"{besar_share:.2f}% nominal ({_rupiah(besar['total'])}). "
                    "Satu transaksi besar berdampak besar pada saldo."
                ),
                metric_value=besar_share,
                metric_unit="percent",
            )

    # --- Akhir pekan -------------------------------------------------------
    weekend = temporal["weekend_vs_weekday"]
    weekend_share = float(weekend["weekend_share_percent"])
    if count >= 3 and weekend_share > 0:
        threshold = WEEKEND_BASELINE_SHARE_PERCENT * WEEKEND_SPIKE_MULTIPLIER
        if weekend_share >= threshold:
            add(
                "WEEKEND_SPIKE",
                "attention",
                "Pengeluaran akhir pekan menonjol",
                (
                    f"Akhir pekan menyerap {weekend_share:.2f}% pengeluaran "
                    f"({_rupiah(weekend['weekend_total'])}), di atas proporsi "
                    "wajar 2 dari 7 hari "
                    f"({WEEKEND_BASELINE_SHARE_PERCENT:.2f}%)."
                ),
                metric_value=weekend_share,
                metric_unit="percent",
            )

    # --- Tren terhadap periode sebelumnya ----------------------------------
    change_percent = momentum["change_percent"]
    if change_percent is None:
        add(
            "NO_PREVIOUS_DATA",
            "info",
            "Belum ada pembanding periode sebelumnya",
            (
                f"Tidak ada pengeluaran tercatat pada "
                f"{momentum['previous_month']}, sehingga perubahan belum dapat "
                "dihitung. Ini bukan berarti pengeluaran turun 100%."
            ),
            metric_value=0.0,
            metric_unit="rupiah",
        )
    elif momentum["direction"] == "flat":
        add(
            "STABLE_SPENDING",
            "info",
            "Pengeluaran relatif stabil",
            (
                f"Total pengeluaran hampir sama dengan "
                f"{momentum['previous_month']} "
                f"(selisih {_rupiah(abs(momentum['change_nominal']))})."
            ),
            metric_value=change_percent,
            metric_unit="percent",
        )
    elif abs(change_percent) >= MOMENTUM_SIGNIFICANT_PERCENT:
        going_up = change_percent > 0
        add(
            "SPENDING_UP" if going_up else "SPENDING_DOWN",
            "alert" if going_up else "info",
            (
                "Pengeluaran naik signifikan"
                if going_up
                else "Pengeluaran turun signifikan"
            ),
            (
                f"Total pengeluaran {'naik' if going_up else 'turun'} "
                f"{abs(change_percent):.2f}% dibanding "
                f"{momentum['previous_month']} "
                f"({_rupiah(momentum['previous_total'])} menjadi "
                    f"{_rupiah(momentum.get('current_total', total_expense))}). "
                    f"{momentum.get('comparison_label', '')}"
            ),
            metric_value=change_percent,
            metric_unit="percent",
        )

    # --- Keterbatasan sampel -----------------------------------------------
    if count < MIN_SAMPLE_FOR_PATTERN:
        add(
            "LOW_SAMPLE",
            "info",
            "Data masih terbatas",
            (
                f"Pola disimpulkan dari {count} transaksi; minimal "
                f"{MIN_SAMPLE_FOR_PATTERN} transaksi dianjurkan agar polanya "
                "lebih dapat diandalkan."
            ),
            metric_value=float(count),
            metric_unit="count",
        )

    return indicators


# ---------------------------------------------------------------------------
# Pengambilan data dari database
# ---------------------------------------------------------------------------
def _expense_query(db: Session, user_id: int, start: date, end: date):
    """Query dasar transaksi pengeluaran milik ``user_id`` dalam rentang tanggal.

    Tiga filter ini wajib dan sengaja ditulis eksplisit: ``user_id`` (isolasi
    data antar pengguna), ``jenis`` (pemasukan tidak boleh terhitung sebagai
    pengeluaran), serta batas ``tanggal`` inklusif (transaksi bulan lain tidak
    boleh ikut).
    """
    return db.query(Transaction).filter(
        Transaction.user_id == user_id,
        Transaction.jenis == TransactionType.PENGELUARAN.value,
        Transaction.tanggal >= start,
        Transaction.tanggal <= end,
    )


def _fetch_expenses(
    db: Session, user_id: int, start: date, end: date
) -> list[Transaction]:
    """Ambil transaksi pengeluaran dalam rentang, terurut tanggal lalu id."""
    return (
        _expense_query(db, user_id, start, end)
        .order_by(Transaction.tanggal.asc(), Transaction.id.asc())
        .all()
    )


def _total_income(db: Session, user_id: int, start: date, end: date) -> float:
    """Total pemasukan periode; hanya dipakai sebagai pembanding."""
    total = (
        db.query(func.coalesce(func.sum(Transaction.nominal), 0))
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PEMASUKAN.value,
            Transaction.tanggal >= start,
            Transaction.tanggal <= end,
        )
        .scalar()
    )
    return float(total or 0)


def _has_any_expense(db: Session, user_id: int) -> bool:
    """True bila pengguna punya minimal satu transaksi pengeluaran (periode apa pun)."""
    return (
        db.query(Transaction.id)
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PENGELUARAN.value,
        )
        .first()
        is not None
    )


def build_spending_pattern(
    db: Session,
    user_id: int,
    target_month: str,
    *,
    today: Optional[date] = None,
) -> dict[str, Any]:
    """Susun seluruh payload Analisis Pola Konsumsi untuk satu pengguna.

    :param db: sesi SQLAlchemy aktif.
    :param user_id: pemilik transaksi; wajib berasal dari ``current_user``.
    :param target_month: periode ``YYYY-MM``.
    :param today: tanggal acuan (dapat dipatok pada test agar deterministik).
    :raises InvalidPeriodError: bila ``target_month`` tidak valid (-> HTTP 400).
    """
    window = resolve_period(target_month, today=today)
    previous = resolve_period(window.previous_month, today=today)

    effective_end = min(window.last_day, today or date.today())
    previous_end = previous.last_day
    comparison_end = effective_end
    if window.is_current_month:
        comparable_days = min(window.days_elapsed, previous.days_in_month)
        previous_end = previous.first_day.replace(
            day=comparable_days
        )
        comparison_end = window.first_day.replace(day=comparable_days)
    expenses = _fetch_expenses(db, user_id, window.first_day, effective_end)
    total_income = _total_income(db, user_id, window.first_day, effective_end)
    previous_total = float(
        sum(
            float(item.nominal)
            for item in _fetch_expenses(db, user_id, previous.first_day, previous_end)
        )
    )

    summary = aggregate_summary(expenses, total_income=total_income, window=window)
    categories = build_category_distribution(expenses)
    buckets = build_amount_buckets(expenses, window)
    temporal = build_temporal_pattern(expenses, window)
    comparison_total = float(sum(float(item.nominal) for item in expenses
                                 if item.tanggal <= comparison_end))
    momentum = build_momentum(
        comparison_total, previous_total, window.previous_month
    )
    comparison_label = (
        f"Tanggal 1–{comparison_end.day} bulan ini vs "
        f"1–{previous_end.day} pada {window.previous_month}"
        if window.is_current_month else f"Periode penuh vs {window.previous_month}"
    )
    momentum.update(
        comparison_label=comparison_label,
        current_total=round(comparison_total, 2),
        comparison_basis="month_to_date" if window.is_current_month else "full_month",
        current_period_end=comparison_end.isoformat(),
        previous_period_start=previous.first_day.isoformat(),
        previous_period_end=previous_end.isoformat(),
    )
    outliers, outliers_note = detect_outliers(expenses)

    indicators = evaluate_indicators(
        summary=summary,
        categories=categories,
        buckets=buckets,
        temporal=temporal,
        momentum=momentum,
        window=window,
    )

    return {
        "target_month": window.target_month,
        "period_start": window.first_day.isoformat(),
        "period_end": effective_end.isoformat() if effective_end >= window.first_day else window.first_day.isoformat(),
        "days_in_month": window.days_in_month,
        "days_elapsed": window.days_elapsed,
        "is_current_month": window.is_current_month,
        "method": METHOD_NAME,
        "method_note": METHOD_NOTE,
        "buckets_definition": [bucket.as_definition() for bucket in SPENDING_BUCKETS],
        "summary": summary,
        "has_any_transaction": _has_any_expense(db, user_id),
        "category_distribution": categories,
        "amount_buckets": buckets,
        "per_weekday": temporal["per_weekday"],
        "per_week_of_month": temporal["per_week_of_month"],
        "per_day": temporal["per_day"],
        "weekend_vs_weekday": temporal["weekend_vs_weekday"],
        "busiest_weekday": temporal["busiest_weekday"],
        "top_category": categories[0] if categories else None,
        "momentum": momentum,
        "indicators": indicators,
        "outliers": outliers,
        "outliers_note": outliers_note,
        "sample_size_sufficient": (
            int(summary["transaction_count"]) >= MIN_SAMPLE_FOR_PATTERN
        ),
    }
