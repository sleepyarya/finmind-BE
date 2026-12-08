"""Uji integrasi Backend ↔ FinMind-ML.

Folder ini berbeda dari ``tests/`` di atasnya. Suite di ``tests/`` menguji satu
unit pada satu waktu (adapter saja, klien saja, template saja). Folder ini
menguji **sambungan antara dua repository**: data transaksi milik Backend
diubah, dikirim lewat HTTP, lalu respons FinMind-ML dipetakan kembali sampai
tersimpan di ``budgets_predictions``.

Bentuk respons yang dipakai sebagai patokan **bukan** karangan: ia dibaca dari

``<repo ML>/outputs/metrics/recommendation_example.json``
    Keluaran resmi ``scripts/recommend.py`` yang sudah lolos uji paritas.

``<repo ML>/api/schemas.py``
    Model Pydantic yang menyalin kontrak JSON apa adanya, termasuk
    ``extra="forbid"`` pada transaksi kiriman.

Dengan begitu, perubahan kontrak di sisi ML akan menggagalkan uji di sini —
itulah gunanya uji kontrak.

Menjalankan seluruh uji integrasi::

    python tests/integration/run_integration.py

Atau satu suite::

    python -m tests.integration.test_transaction_format

Lokasi repo ML dapat ditimpa bila kedua repo tidak bersebelahan::

    FINMIND_ML_REPO="D:/path/findmind-ml" python tests/integration/run_integration.py
"""
