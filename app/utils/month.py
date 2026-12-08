"""Utilitas tanggal untuk periode bulanan dengan format ``YYYY-MM``.

Fungsi di sini **hanya** melakukan perhitungan kalender: tidak ada model,
tidak ada basis data, dan tidak ada pemanggilan jaringan. Itulah sebabnya modul
ini berada di ``app/utils`` dan bukan di ``app/ml``.

Riwayat: :func:`parse_month_bounds` sebelumnya didefinisikan di
``app/ml/expense_forecaster.py`` — modul Machine Learning lama yang melatih
Random Forest + K-Means. Ketika implementasi ML lama dihentikan, fungsi murni
ini dipindahkan ke sini agar pemakainya (``finance_sync``, ``dashboard``,
``transactions``) tidak perlu mengimpor paket ML yang sudah dihapus.
"""

import calendar
from datetime import date


def parse_month_bounds(periode_bulan: str) -> tuple[date, date, int]:
    """Kembalikan ``(first_day, last_day, days_in_month)`` untuk ``'YYYY-MM'``.

    Contoh::

        >>> parse_month_bounds("2026-02")
        (datetime.date(2026, 2, 1), datetime.date(2026, 2, 28), 28)

    Tahun kabisat ikut ditangani karena ``calendar.monthrange`` yang menghitung,
    bukan tabel jumlah hari yang ditulis tangan.

    :raises ValueError: bila format bukan ``YYYY-MM`` atau bulannya di luar 1-12.
    """
    year_str, month_str = periode_bulan.split("-")
    year = int(year_str)
    month = int(month_str)
    days_in_month = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, days_in_month), days_in_month
