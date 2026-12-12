"""Pemetaan kategori Backend (Indonesia) ke kategori kontrak FinMind-ML.

Modul ini **murni**: tidak menyentuh database, ORM, maupun HTTP, sehingga dapat
diuji tanpa fixture apa pun. Ia menjawab satu pertanyaan saja: "nama kategori
yang tersimpan di tabel ``transactions`` harus dikirim sebagai kategori apa ke
``POST /predict`` dan ``POST /recommend``?"

Aturan yang dipegang:

- Tujuh kategori resmi FinMind-ML ada di :data:`ML_CATEGORIES` dan **tidak boleh**
  ditambah atau dikurangi; model dilatih dengan tepat tujuh nilai itu.
- Kategori tidak boleh dibuang. Seluruh fitur total (``expense_sum_7d``,
  ``expense_sum_28d``, ``target_expense_next_7d``) dihitung dari penjumlahan
  seluruh kategori, sehingga transaksi yang hilang akan membuat prediksi
  *under-estimate*. Karena itu setiap kategori tanpa padanan langsung tetap
  memperoleh kategori penampung (lihat :func:`map_category`).
- ``transactions.kategori`` adalah string bebas dan ``category_id`` boleh kosong,
  jadi pemetaan dilakukan berlapis: normalisasi, padanan persis, kata kunci,
  lalu penampung.
"""

from __future__ import annotations

import unicodedata

#: Tujuh kategori resmi pada ``finmind_ml.preprocessing.RAW_CATEGORIES``.
ML_CATEGORIES: tuple[str, ...] = (
    "Food",
    "Transport",
    "Clothing",
    "Utilities",
    "Entertainment",
    "Medical",
    "Stationery",
)

#: Kategori penampung untuk transaksi yang tidak punya padanan langsung.
#: Dipilih ``Stationery`` karena Backend tidak memiliki kategori ``Clothing``,
#: sehingga fitur ``clothing_sum_*`` memang selalu nol dan penampung ini tidak
#: mencampur dua kategori yang berbeda makna pada satu kolom.
FALLBACK_ML_CATEGORY = "Stationery"

#: Padanan persis untuk kategori bawaan ``app/seeder.py``.
EXACT_CATEGORY_MAP: dict[str, str] = {
    "makanan & minuman": "Food",
    "makanan dan minuman": "Food",
    "makanan": "Food",
    "minuman": "Food",
    "transportasi": "Transport",
    "kos & utilitas": "Utilities",
    "kos dan utilitas": "Utilities",
    "kos": "Utilities",
    "utilitas": "Utilities",
    "akademik & buku": "Akademik_placeholder",
    "akademik dan buku": "Akademik_placeholder",
    "akademik": "Akademik_placeholder",
    "hiburan & gaya hidup": "Entertainment",
    "hiburan dan gaya hidup": "Entertainment",
    "hiburan": "Entertainment",
    "gaya hidup": "Entertainment",
    "kesehatan": "Medical",
    "lainnya": FALLBACK_ML_CATEGORY,
}

#: Pemetaan kata kunci untuk kategori buatan pengguna (``POST /api/categories``).
KEYWORD_CATEGORY_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("makan", "minum", "jajan", "kopi", "kafe", "warung", "food", "drink"), "Food"),
    (
        ("ojek", "grab", "gojek", "bensin", "transport", "bus", "kereta", "taksi",
         "parkir", "travel", "bbm"),
        "Transport",
    ),
    (
        ("kos", "kost", "sewa", "listrik", "air", "wifi", "internet", "utilit",
         "utility", "kontrakan", "iuran"),
        "Utilities",
    ),
    (
        ("nonton", "film", "game", "hiburan", "langganan", "spotify", "netflix",
         "entertainment", "liburan", "rekreasi"),
        "Entertainment",
    ),
    (
        ("obat", "dokter", "klinik", "rumah sakit", "kesehatan", "medical", "vitamin"),
        "Medical",
    ),
    (
        ("baju", "celana", "sepatu", "pakaian", "clothing", "fashion", "tas"),
        "Clothing",
    ),
    (
        ("buku", "atk", "alat tulis", "print", "fotokopi", "stationery", "kertas",
         "akademik", "kuliah", "semester"),
        "Stationery",
    ),
)


def normalize_category_name(name: str | None) -> str:
    """Normalisasi nama kategori agar padanan persis tidak sensitif bentuk.

    Lowercase, unicode NFKC, dan spasi dirapatkan. Contoh: ``"Makanan &  Minuman "``
    menjadi ``"makanan & minuman"``.
    """
    if name is None:
        return ""
    text = unicodedata.normalize("NFKC", str(name)).strip().lower()
    return " ".join(text.split())


def map_category(name: str | None, *, strict: bool = False) -> str:
    """Petakan nama kategori Backend ke salah satu dari tujuh kategori ML.

    Inferensi produksi memakai ``strict=True``: hanya kategori resmi dan
    padanan eksplisit yang diterima. Mode kompatibilitas default dipertahankan
    untuk konsumen lama dan pengujian, bukan untuk membentuk payload model.

    Pada mode kompatibilitas: padanan persis, lalu kata kunci. Bila keduanya gagal,
    kategori penampung :data:`FALLBACK_ML_CATEGORY` dipakai supaya transaksi
    tetap ikut terhitung pada total pengeluaran.

    Args:
        name: Nilai ``transactions.kategori`` apa adanya.

    Returns:
        Salah satu nilai pada :data:`ML_CATEGORIES`.
    """
    normalized = normalize_category_name(name)
    if strict:
        # Only explicit aliases are valid for inference. A custom name is not
        # evidence of its semantics; in particular "Lainnya" is not Stationery.
        official = {category.lower(): category for category in ML_CATEGORIES}
        if normalized in official:
            return official[normalized]
        exact = EXACT_CATEGORY_MAP.get(normalized)
        if exact is not None and normalized != "lainnya":
            return "Stationery" if exact == "Akademik_placeholder" else exact
        raise ValueError(
            f"Kategori '{name or 'Tanpa Kategori'}' belum memiliki padanan ML eksplisit. "
            "Pilih kategori pengeluaran resmi untuk membuat prediksi; "
            "transaksi tetap tersimpan dan tidak dibuang dari analisis aktual."
        )
    if not normalized:
        return FALLBACK_ML_CATEGORY

    exact = EXACT_CATEGORY_MAP.get(normalized)
    if exact == "Akademik_placeholder":
        return "Stationery"

    if exact is not None:
        return exact

    for keywords, ml_category in KEYWORD_CATEGORY_MAP:
        if any(keyword in normalized for keyword in keywords):
            return ml_category

    return FALLBACK_ML_CATEGORY


def is_recognized_category(name: str | None) -> bool:
    """True bila nama kategori punya padanan eksplisit atau kata kunci.

    Dipakai untuk menandai kategori yang jatuh ke penampung, agar jumlahnya
    dapat dicatat tanpa mengubah keputusan pemetaan.
    """
    normalized = normalize_category_name(name)
    if not normalized:
        return False
    if normalized in EXACT_CATEGORY_MAP:
        return True
    return any(
        any(keyword in normalized for keyword in keywords)
        for keywords, _ in KEYWORD_CATEGORY_MAP
    )
