"""Utilitas murni yang tidak bergantung pada domain mana pun.

Paket ini sengaja dipisahkan dari ``app/services`` dan ``app/routers`` agar
fungsi seperti :func:`app.utils.month.parse_month_bounds` dapat dipakai bersama
tanpa menyeret ketergantungan berat (model, layanan ML, atau basis data).

Keberadaan paket ini menandai berakhirnya implementasi Machine Learning lokal:
``parse_month_bounds`` dulu "menumpang" di ``app/ml/expense_forecaster.py``
hanya karena kebetulan dipakai oleh modul prediksi lama, padahal fungsinya murni
perhitungan tanggal.
"""
