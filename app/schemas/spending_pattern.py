"""Kontrak respons Analisis Pola Konsumsi (statistik deskriptif berbasis aturan).

Modul ini **tidak** memuat K-Means, centroid, silhouette, atau keluaran model
apa pun. Seluruh angka yang dikirim berasal dari agregasi SQL atas tabel
``transactions`` milik pengguna yang sedang login, lalu diolah dengan statistik
deskriptif dan aturan ambang tetap di
:mod:`app.services.spending_pattern`.

Mengapa kontraknya sedetail ini:

- ``buckets_definition`` ikut dikirim agar klien **tidak** menulis ulang ambang
  nominal. Sumber kebenaran pengelompokan tetap Backend; bila ambang berubah,
  label di UI otomatis ikut berubah.
- ``method`` dan ``method_note`` membuat UI tidak mungkin lagi mengklaim
  "K-Means AI" atau "Akurasi Siluet" untuk data yang sebenarnya deskriptif.
- ``sample_size_sufficient`` memberi UI alasan jujur untuk menampilkan keadaan
  "data belum cukup" alih-alih menyajikan pola dari 2 transaksi.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

#: Kunci bucket nominal. Tetap dan terbatas supaya dapat diuji satu per satu.
BucketKey = Literal["mikro", "menengah", "besar"]

#: Tingkat kepentingan indikator. ``info`` = informasi, ``attention`` = perlu
#: diperhatikan, ``alert`` = perlu tindakan.
IndicatorSeverity = Literal["info", "attention", "alert"]


class BucketDefinition(BaseModel):
    """Definisi satu rentang nominal pengeluaran (ambang tetap, bukan kuantil).

    Ambang kuantil sengaja tidak dipakai: batasnya akan berbeda tiap pengguna
    sehingga hasilnya tidak dapat diverifikasi manual terhadap tabel transaksi.
    """

    key: BucketKey
    label: str
    #: Batas bawah inklusif (Rupiah).
    min_nominal: float
    #: Batas atas inklusif (Rupiah). ``None`` berarti tanpa batas atas.
    max_nominal: Optional[float] = None


class ExpenseSummary(BaseModel):
    """Ringkasan statistik pengeluaran pada periode target.

    Semua nilai hanya dihitung dari transaksi berjenis ``pengeluaran``.
    Transaksi ``pemasukan`` tidak pernah masuk ke kolom mana pun di sini.
    """

    total_expense: float = Field(description="Total nominal pengeluaran periode.")
    transaction_count: int = Field(description="Jumlah transaksi pengeluaran.")
    avg_per_transaction: float = Field(description="Rata-rata nominal per transaksi.")
    median_transaction: float = Field(
        description="Median nominal; lebih tahan outlier daripada rata-rata."
    )
    max_transaction: float = Field(description="Nominal transaksi terbesar.")
    min_transaction: float = Field(description="Nominal transaksi terkecil.")
    std_dev_transaction: float = Field(
        description="Simpangan baku sampel nominal (``n-1``); 0 bila transaksi < 2."
    )
    active_days: int = Field(description="Jumlah tanggal unik yang ada transaksinya.")
    avg_per_active_day: float = Field(
        description="Total pengeluaran dibagi jumlah hari aktif."
    )
    avg_per_day: float = Field(
        description=(
            "Total pengeluaran dibagi hari yang sudah berjalan pada periode "
            "(``days_elapsed``), bukan jumlah hari aktif."
        )
    )
    total_income: float = Field(
        default=0.0,
        description=(
            "Total pemasukan periode; hanya pembanding, tidak dijumlahkan ke pengeluaran."
        ),
    )
    expense_share_of_income: Optional[float] = Field(
        default=None,
        description=(
            "Rasio pengeluaran terhadap pemasukan (0-1). ``None`` bila pemasukan "
            "periode 0 -- bukan 1.0, karena tidak ada dasar pembanding."
        ),
    )


class CategoryShare(BaseModel):
    """Distribusi pengeluaran untuk satu kategori."""

    rank: int = Field(description="Peringkat berdasarkan total (1 = terbesar).")
    kategori: str = Field(
        description="Nama kategori tersimpan; 'Tanpa Kategori' bila kosong."
    )
    total: float = Field(description="Total nominal kategori ini.")
    share_percent: float = Field(description="Persentase terhadap total pengeluaran.")
    transaction_count: int = Field(description="Frekuensi transaksi kategori ini.")
    avg_nominal: float = Field(
        description="Rata-rata nominal per transaksi kategori ini."
    )
    max_nominal: float = Field(description="Nominal terbesar kategori ini.")


class AmountBucket(BaseModel):
    """Statistik satu rentang nominal pengeluaran."""

    key: BucketKey
    label: str
    min_nominal: float
    max_nominal: Optional[float] = None
    count: int = Field(description="Jumlah transaksi pada rentang ini.")
    total: float = Field(description="Total nominal pada rentang ini.")
    share_percent: float = Field(
        description="Persentase jumlah transaksi (frekuensi), bukan nominal."
    )
    total_share_percent: float = Field(
        description="Persentase nominal terhadap total pengeluaran."
    )
    avg_nominal: float = Field(description="Rata-rata nominal pada rentang ini.")
    frequency_per_week: float = Field(
        description="Frekuensi transaksi per minggu pada rentang ini."
    )
    sample_kategori: list[str] = Field(
        default_factory=list,
        description="Maksimal tiga kategori teratas pada rentang ini.",
    )


class WeekdayStat(BaseModel):
    """Total pengeluaran per hari dalam sepekan."""

    weekday: int = Field(description="1 = Senin ... 7 = Minggu (ISO).")
    label: str = Field(description="Label singkat berbahasa Indonesia (Sen..Min).")
    total: float
    count: int
    avg: float


class WeekOfMonthStat(BaseModel):
    """Total pengeluaran per minggu kalender dalam bulan (1-5)."""

    week: int
    start_day: int
    end_day: int
    total: float
    count: int


class DailyPoint(BaseModel):
    """Satu titik deret harian; hanya tanggal yang benar-benar ada transaksi."""

    date: str = Field(description="Tanggal ``YYYY-MM-DD``.")
    total: float
    count: int


class WeekendSplit(BaseModel):
    """Perbandingan pengeluaran akhir pekan vs hari kerja."""

    weekend_total: float = Field(description="Sabtu + Minggu.")
    weekday_total: float = Field(description="Senin-Jumat.")
    weekend_share_percent: float = Field(
        description="Persentase pengeluaran yang jatuh pada akhir pekan."
    )


class Momentum(BaseModel):
    """Perubahan terhadap periode sebelumnya (bulan sebelumnya)."""

    previous_month: str = Field(description="Periode pembanding ``YYYY-MM``.")
    comparison_label: str = ""
    current_total: float = 0.0
    comparison_basis: Literal["month_to_date", "full_month"] = "full_month"
    current_period_end: Optional[str] = None
    previous_period_start: Optional[str] = None
    previous_period_end: Optional[str] = None
    previous_total: float = Field(description="Total pengeluaran periode pembanding.")
    change_nominal: float = Field(description="``total - previous_total``.")
    change_percent: Optional[float] = Field(
        default=None,
        description=(
            "Persentase perubahan. ``None`` bila ``previous_total`` 0, karena "
            "pembagian dengan nol tidak menghasilkan 'kenaikan 0%'."
        ),
    )
    direction: Literal["up", "down", "flat", "unknown"] = Field(
        default="unknown",
        description="Arah perubahan; ``unknown`` bila tidak ada dasar pembanding.",
    )


class Indicator(BaseModel):
    """Insight otomatis hasil evaluasi aturan atas angka yang baru dihitung.

    ``description`` selalu menyebut angka aktual periode ini sehingga tidak ada
    kalimat yang bisa tampil tanpa didukung data.
    """

    code: str = Field(
        description=(
            "Kode aturan stabil: DOMINANT_CATEGORY, TOP_CATEGORY, "
            "HIGH_FREQUENCY_SMALL, LARGE_TICKET_RISK, WEEKEND_SPIKE, "
            "SPENDING_UP, SPENDING_DOWN, STABLE_SPENDING, LOW_SAMPLE, NO_DATA."
        )
    )
    severity: IndicatorSeverity
    title: str
    description: str
    metric_value: Optional[float] = Field(
        default=None, description="Angka pemicu aturan, agar dapat diverifikasi."
    )
    metric_unit: Optional[str] = Field(
        default=None,
        description="Satuan ``metric_value``: 'percent', 'rupiah', atau 'count'.",
    )


class OutlierRow(BaseModel):
    """Transaksi yang nominalnya jauh di atas sebaran normal (metode IQR)."""

    transaction_id: int
    tanggal: str
    kategori: str
    nominal: float
    ratio_to_median: float = Field(
        description="``nominal / median``; 0.0 bila median 0."
    )


class SpendingPatternResponse(BaseModel):
    """Respons lengkap ``GET /api/analysis/spending-pattern``."""

    target_month: str
    period_start: str
    period_end: str
    days_in_month: int
    days_elapsed: int = Field(
        description="Hari yang sudah berjalan; penyebut ``avg_per_day``."
    )
    is_current_month: bool
    method: Literal["rule_based_descriptive_statistics"] = (
        "rule_based_descriptive_statistics"
    )
    method_note: str = Field(
        description="Penjelasan bahwa analisis tidak memakai model/klasterisasi."
    )
    buckets_definition: list[BucketDefinition]
    summary: ExpenseSummary
    has_any_transaction: bool = Field(
        default=False,
        description=(
            "True bila pengguna sudah pernah punya transaksi pengeluaran pada "
            "periode mana pun. Membedakan 'belum pernah mencatat' dari "
            "'periode ini kosong'."
        ),
    )
    category_distribution: list[CategoryShare] = Field(default_factory=list)
    amount_buckets: list[AmountBucket] = Field(default_factory=list)
    per_weekday: list[WeekdayStat] = Field(default_factory=list)
    per_week_of_month: list[WeekOfMonthStat] = Field(default_factory=list)
    per_day: list[DailyPoint] = Field(default_factory=list)
    weekend_vs_weekday: WeekendSplit
    busiest_weekday: Optional[WeekdayStat] = Field(
        default=None,
        description="Hari dengan total tertinggi; ``None`` bila tidak ada transaksi.",
    )
    top_category: Optional[CategoryShare] = Field(
        default=None,
        description="Kategori pengeluaran terbesar; ``None`` bila tidak ada.",
    )
    momentum: Momentum
    indicators: list[Indicator] = Field(default_factory=list)
    outliers: list[OutlierRow] = Field(default_factory=list)
    outliers_note: Optional[str] = Field(
        default=None,
        description="Alasan daftar anomali kosong (mis. sampel terlalu kecil).",
    )
    sample_size_sufficient: bool = Field(
        description=(
            "True bila jumlah transaksi memenuhi ambang minimal untuk "
            "menyimpulkan pola."
        )
    )
