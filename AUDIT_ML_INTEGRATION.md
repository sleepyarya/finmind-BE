# Audit Integrasi FinMind-BE ↔ FinMind-ML

**Tanggal audit:** 2 Desember 2026
**Status:** Laporan read-only. Tidak ada berkas sumber yang diubah.
**Status ML:** Prototipe (`LAYAK_PROTOTIPE_V1`), Random Forest Regressor, skala IDR, horizon 7 hari.
**ML_SERVICE_ENABLED:** `false` (dikonfirmasi di `.env`, tidak diubah).

---

## 1. Ringkasan Eksekutif

Integrasi Backend ↔ ML **secara kontrak sudah benar**: seluruh nama bidang respons ML
terpetakan dengan tepat di `ml_client.py`, dan seluruh kolom `BudgetPrediction` yang
relevan terisi. Klien ML juga sudah menangani semua kelas respons (`200 OK`,
`200 INSUFFICIENT_HISTORY`, `422`, `503`) sesuai dokumentasi ML.

Namun ada **satu bug fungsional serius** dan **satu kelompok masalah kebenaran
penamaan** yang harus diperbaiki sebelum ML diaktifkan.

| # | Prioritas | Temuan | Dampak |
|---|-----------|--------|--------|
| 1 | **P0 – Blocker** | `sync_budget_and_prediction(include_prediction=False)` **menimpa** kolom prediksi dengan `NULL` / `ML_DISABLED` | Setiap create/update/delete transaksi menghapus proyeksi terakhir yang valid. |
| 2 | **P1 – Kebenaran label** | Teks "Linear Regression" masih tersisa di 12 lokasi | UI dan dokumentasi menyebut algoritma yang salah. Artefak ML menyatakan `Random Forest Regressor`. |
| 3 | **P2 – Ketahanan kontrak** | `rules_version` diambil dari `rules["version"]`, sedangkan ML punya dua versi | Aman saat ini (keduanya `1.0.0`), rawan bila salah satu naik. |
| 4 | **P2 – Test rapuh** | `tests/test_finance_sync_ml.py` gagal karena bergantung `date.today()` | Test suite merah setiap awal bulan. **Bukan** disebabkan integrasi ML. |
| 5 | **P3 – Data contoh test** | Fixture test masih memakai nama model & status lama | Test lulus tetapi mengunci kontrak yang tidak lagi sesuai artefak nyata. |

**Kesimpulan:** Integrasi **belum siap diaktifkan** (`ML_SERVICE_ENABLED=true`) sampai
temuan #1 diperbaiki. Temuan #2–#5 bersifat kualitas/kebenaran dan tidak memblokir
secara teknis, tetapi #2 akan menampilkan informasi salah ke pengguna.

---

## 2. Kontrak ML yang Terverifikasi (sumber: repo `findmind-ml`)

### 2.1 Identitas artefak — `models/forecast_metadata.json`

```
model.name                   = "Random Forest Regressor"
model.target_column          = "target_expense_next_7d"
model.horizon_days           = 7
selection.status             = "LAYAK_PROTOTIPE_V1"
selection.ml_beats_baseline  = true
evaluation.test_metrics      = { mae: 84815.43, rmse: 108462.29, wape_pct: 18.62 }
prediction.tolerance_nominal = 127223.14   (1.5 x MAE)
preprocessing.min_history_days = 28
preprocessing.warmup_days      = 27
feature_contract.n_features    = 35
```

> Catat: `status` artefak adalah `LAYAK_PROTOTIPE_V1` — **bukan**
> `LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI` yang dipakai fixture test BE.
> Nilai `ml_beats_baseline` kini `true` (fixture test masih `false`).

### 2.2 Endpoint — `api/main.py`

| Endpoint | Blok respons |
|---|---|
| `GET /health` | `status`, `schema_version`, `model{name,status,tolerance_nominal,ml_beats_baseline,usage_warning}` |
| `POST /predict` | `schema_version`, `model`, `input`, `predictions[]` (16 kunci, ada `target_column`, **tanpa** `rules`) |
| `POST /recommend` | `schema_version`, `model`, `input`, `rules`, `recommendations[]` (22 kunci) |

Kode status: `200` (termasuk `INSUFFICIENT_HISTORY`), `422`, `503`.

### 2.3 Validasi input — `src/finmind_ml/preprocessing.py`

- `RAW_CATEGORIES = (Food, Transport, Clothing, Utilities, Entertainment, Medical, Stationery)`
  — **7 kategori, case-sensitive, tanpa fallback di sisi ML**.
- `RAW_COLUMNS = (date, student, category, amount)`.
- `amount` **tidak boleh negatif** dan **maksimal 2 desimal**.
- `date` wajib format `YYYY-MM-DD`.
- `MIN_HISTORY_DAYS = 28`; di bawah itu ML membalas `200 + INSUFFICIENT_HISTORY`.

### 2.4 Aturan rekomendasi — `src/finmind_ml/recommendation.py`

```
RECOMMENDATION_VERSION      = "1.0.0"
RECENT_WINDOW_DAYS          = 28
RECENT_PACE_COLUMN          = "expense_sum_28d"
STATUS_OK                   = "OK"
STATUS_INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
LEVELS = (DI_ATAS_RATA_RATA_28D, SEJALAN_DENGAN_RATA_RATA_28D, DI_BAWAH_RATA_RATA_28D)
```

---

## 3. Pemetaan Bidang: ML → Backend (terverifikasi baris per baris)

### 3.1 `ml_client.MLPrediction` ← entri `recommendations[]`

| Bidang ML | Dibaca di `ml_client.py` | Status |
|---|---|---|
| `student` | baris 274 | ✅ |
| `status` | 275 | ✅ |
| `as_of` | 276 (`_as_date`, `""` → `None`) | ✅ |
| `window_start` / `window_end` | 277–278 | ✅ |
| `horizon_days` | 279 | ✅ |
| `method` | 280 | ✅ |
| `model_name` | 281 | ✅ |
| `target_column` | 282 | ✅ (hanya di `/predict`) |
| `predicted_total_expense_7d` | 283 | ✅ |
| `lower_bound` / `upper_bound` | 284–285 | ✅ |
| `tolerance` | 286 | ✅ |
| `recent_window_days` | 287 | ✅ |
| `recent_weekly_pace` | 288 | ✅ |
| `deviation_nominal` / `deviation_pct` | 289–290 | ✅ |
| `level` | 291 | ✅ |
| `model_status` | 292 | ✅ |
| `usage_warning` | 293 | ✅ |
| `clipped` | 294 | ✅ |
| `notes` | 295 | ✅ |
| `history_days` | 296 | ✅ |

**Hasil: 22/22 kunci terpetakan. Tidak ada bidang ML yang hilang.**

### 3.2 `BudgetPrediction` ← ML

| Kolom DB | Sumber | Status |
|---|---|---|
| `projected_7d_expense` | `prediction.predicted_total_expense_7d` | ✅ |
| `lower_bound` / `upper_bound` | `prediction.lower_bound/upper_bound` | ✅ |
| `tolerance` | `prediction.tolerance` | ✅ |
| `model_status` | status ternormalisasi BE (`OK`/`INSUFFICIENT_HISTORY`/`DISABLED`) | ✅ |
| `usage_warning` | `prediction.usage_warning` | ✅ |
| `as_of_date` | `prediction.as_of` | ✅ |
| `history_days` | `prediction.history_days` | ✅ |
| `level` | `prediction.level` | ✅ |
| `level_rule` | `rules["level_rule"]` | ✅ |
| `rules_version` | `rules["version"]` | ⚠️ lihat §4 P2 |
| `transaction_count` / `amounts_consistent` | audit adapter (bukan ML) | ✅ |
| `ml_predicted_expense` | turunan BE (proyeksi akhir bulan) | ✅ disengaja |
| `category_predictions` | turunan BE dari realisasi SQL | ✅ disengaja |

**Tidak ada kolom `BudgetPrediction` yang menganggur** dan tidak ada kebutuhan skema baru.

---

## 4. Temuan Detail

### 🔴 P0 — `include_prediction=False` menimpa proyeksi yang valid

**Lokasi:** `app/services/finance_sync.py:565-576` dan `:659-674`

Ketika `include_prediction=False`:

```python
prediction, model_status, error_message, audit, rules = (
    None,
    MODEL_STATUS_DISABLED,   # ← dipakai sebagai model_status
    None, None, {},
)
```

Lalu nilai `None` itu mengalir ke `_persist_budget_row(...)` yang menulis
**seluruh** kolom prediksi:

```python
"projected_7d_expense": predicted_7d,   # None
"lower_bound": view.lower_bound,        # None
"upper_bound": view.upper_bound,        # None
"tolerance": view.tolerance,            # None
"model_status": view.model_status,      # "ML_DISABLED"
"usage_warning": view.usage_warning,    # None
"level": view.level,                    # None
"level_rule": view.level_rule,          # None
"rules_version": view.rules_version,    # None
"as_of_date": as_of,                    # hari ini, bukan as_of prediksi asli
```

**Pemanggil yang terdampak (9 lokasi):**
`app/routers/transactions.py` baris 232, 291, 293, 325, 404, 471, 473, 498
dan `app/routers/budgets.py:98`.

**Reproduksi (terbukti empiris; skrip sementara sudah dihapus):**

```
== SESUDAH sync include_prediction=True ==
  model_status        : ML_OK
  projected_7d_expense: 700000.0
== SESUDAH sync include_prediction=False (mutasi transaksi) ==
  model_status        : ML_DISABLED
  projected_7d_expense: None      ← DATA PREDIKSI TERTIMPA
```

**Dampak pengguna:** setiap kali mahasiswa menambah/mengubah/menghapus transaksi,
halaman Prediksi berubah dari menampilkan angka + rentang toleransi menjadi
"Integrasi FinMind-ML belum diaktifkan" — bahkan ketika `ML_SERVICE_ENABLED=true`
dan prediksi baru saja dibuat detik sebelumnya.

**Catatan:** bug ini **tidak** terlihat saat `ML_SERVICE_ENABLED=false` karena
semua jalur memang menghasilkan `ML_DISABLED`. Karena itu ia baru muncul sebagai
regresi tepat setelah ML diaktifkan.

#### Rekomendasi perbaikan

`include_prediction=False` seharusnya berarti **"jangan panggil ML, jangan sentuh
kolom prediksi"** — bukan "kosongkan kolom prediksi". Pisahkan kolom realisasi dari
kolom prediksi di `_persist_budget_row`:

```python
# finance_sync.py — kolom yang SELALU ditulis (realisasi + turunannya)
values = {
    "monthly_budget": monthly_budget,
    "current_expense": current_expense,
    "real_remaining_budget": real_remaining_budget,
    "projected_end_balance": projected_end_balance,
    "risk_status": risk_status,
    "category_predictions": category_payload,
}

# Kolom prediksi: hanya ditulis bila ML benar-benar dipanggil.
prediction_values = {
    "ml_predicted_expense": projected_month_end,
    "projected_7d_expense": predicted_7d,
    "lower_bound": view.lower_bound,
    "upper_bound": view.upper_bound,
    "tolerance": view.tolerance,
    "model_status": view.model_status,
    "usage_warning": view.usage_warning,
    "as_of_date": as_of,
    "history_days": view.history_days,
    "transaction_count": view.transaction_count,
    "amounts_consistent": view.amounts_consistent,
    "level": view.level,
    "level_rule": view.level_rule,
    "rules_version": view.rules_version,
}

if budget_row is None:
    # Baris baru: tidak ada nilai lama yang perlu dilindungi.
    budget_row = BudgetPrediction(
        user_id=user_id, periode_bulan=target_month, **values, **prediction_values
    )
    db.add(budget_row)
else:
    for column, value in values.items():
        setattr(budget_row, column, value)
    if include_prediction:            # ← kunci perbaikan
        for column, value in prediction_values.items():
            setattr(budget_row, column, value)
```

**Pertimbangan desain:** `projected_end_balance` dan `risk_status` bergantung pada
`projected_month_end`, yang bergantung pada `predicted_7d`. Saat
`include_prediction=False`, `predicted_7d` menjadi `None`, sehingga
`project_month_end_expense` memakai fallback realisasi saja. Itu **memang
diinginkan** (realisasi berubah → proyeksi menyesuaikan). Yang **tidak** diinginkan
adalah menghapus `predicted_7d` itu sendiri. Jadi `projected_end_balance` dan
`risk_status` tetap ditulis sebagai turunan realisasi, sementara
`projected_7d_expense`/`lower_bound`/`upper_bound`/`tolerance`/`model_status`/
`level`/`rules_version` dipertahankan dari nilai lama.

> **Perlu keputusan produk:** apakah `model_status` harus tetap `OK` (proyeksi lama
> masih berlaku) atau diberi penanda "usang" (mis. `STALE`). Rekomendasi:
> **pertahankan nilai lama apa adanya** — jangan menciptakan status baru yang tidak
> dikenal template/skema. Halaman tetap menampilkan proyeksi terakhir beserta
> `as_of`-nya, yang sudah cukup jujur.

#### Test regresi yang harus ditambahkan

Tambahkan ke `tests/test_finance_sync_ml.py`:

```python
def test_include_prediction_false_preserves_stored_projection() -> None:
    """Mutasi transaksi tidak boleh menghapus proyeksi ML yang sudah tersimpan."""
    _install_handler(_mock_transport())
    db, user, _ = _make_session_fixture()
    month = finance_sync.get_default_month()

    first, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month,
        monthly_budget_override=2_000_000.0, include_prediction=True,
    )
    assert float(first.projected_7d_expense) == 700000.0

    second, view, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month,
        monthly_budget_override=2_000_000.0, include_prediction=False,
    )
    assert float(second.projected_7d_expense) == 700000.0, "proyeksi tertimpa"
    assert second.model_status == finance_sync.MODEL_STATUS_OK
    assert float(second.lower_bound) == 650000.0
    assert float(second.upper_bound) == 760000.0
    assert second.level == first.level
    assert view.predicted_7d_expense == 700000.0
```

---

### 🟠 P1 — "Linear Regression" masih tersisa (12 lokasi)

Artefak ML menyatakan `Random Forest Regressor`. Teks berikut salah:

| Berkas | Baris | Konteks |
|---|---|---|
| `app/main.py` | 45 | `description` FastAPI |
| `app/schemas/budget.py` | 18 | docstring `BudgetPredictionOut` |
| `app/schemas/ml_prediction.py` | 29 | docstring modul |
| `app/schemas/ml_prediction.py` | 36 | **`algorithm: str = "Linear Regression (FinMind-ML)"`** ← tampil di UI |
| `app/services/finance_sync.py` | 174 | **`algorithm: str = "Linear Regression (FinMind-ML)"`** ← tampil di UI |
| `app/services/finance_sync.py` | 761 | komentar |
| `app/templates/mahasiswa/dashboard.html` | 216 | **`<h3>Linear Regression</h3>`** ← tampil di UI |
| `app/templates/mahasiswa/dashboard.html` | 429 | **label dataset Chart.js** ← tampil di UI |
| `README.md` | 3, 254, 312, 403, 407 | dokumentasi |
| `tests/test_finance_sync_ml.py` | 34, 59 | fixture |
| `tests/test_ml_contract.py` | 46, 80 | fixture + assertion |
| `tests/test_schema_contract.py` | 8, 104, 115 | pesan uji |
| `tests/test_template_render.py` | 53, 81 | fixture + assertion |

**Rekomendasi:** ubah menjadi `"Random Forest Regressor"`. Untuk `algorithm`, isi
dari `prediction.model_name` agar tidak pernah menyimpang dari artefak:

```python
view = MLForecastView(
    ...
    model_name=prediction.model_name if prediction else "",
    algorithm=prediction.model_name if prediction and prediction.model_name
              else "Random Forest Regressor (FinMind-ML)",
    ...
)
```

> **Catatan penting:** `tests/test_template_render.py:81` melakukan
> `assert "Linear Regression" in html`. Assertion ini harus diubah bersamaan,
> jika tidak test akan merah.

---

### 🟡 P2 — `rules_version` berpotensi ambigu

`app/services/finance_sync.py:635`:

```python
rules_version=rules.get("version"),
```

Respons ML punya **dua** versi:

- `schema_version` (top-level) = `RECOMMENDATION_VERSION` = `1.0.0`
- `rules.version` = `RECOMMENDATION_VERSION` = `1.0.0`

Saat ini identik, jadi tidak ada bug. Namun `rules` mendeskripsikan **aturan
klasifikasi**, sehingga `rules["version"]` **tepat secara semantik**.
**Rekomendasi: pertahankan**, cukup tambahkan komentar eksplisit. Tidak perlu
perubahan sekarang.

### 🟡 P2 — `tests/test_finance_sync_ml.py` gagal karena tanggal

```
AssertionError pada baris 184: assert float(budget_row.current_expense) == expected_month_total
```

**Penyebab:** fixture membuat transaksi relatif terhadap `date.today()`
(`today - timedelta(days=14)`). Pada 2 Desember 2026, transaksi 14 hari lalu jatuh
pada **18 November** — bulan sebelumnya. `current_expense` hanya menghitung bulan
berjalan, sehingga totalnya `1_030_000.0`, bukan `1_072_000.0`.

**Ini bukan bug integrasi ML** — murni kerapuhan test. Perbaikan yang disarankan:
bangun fixture relatif terhadap **awal bulan berjalan**, bukan relatif hari ini:

```python
first_day, last_day, _ = finance_sync.parse_month_bounds(
    finance_sync.get_default_month()
)
# gunakan tanggal 2, 3, 5, 8, 11, 14 dari bulan berjalan
```

### 🟢 P3 — Fixture test memakai nilai artefak lama

`tests/test_finance_sync_ml.py` dan `tests/test_ml_contract.py` masih memakai:

```python
"name": "Linear Regression",
"status": "LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI",
"tolerance_nominal": 204.93,
"ml_beats_baseline": False,
```

Artefak nyata: `Random Forest Regressor`, `LAYAK_PROTOTIPE_V1`, `127223.14`, `true`.
Test tetap lulus karena hanya menguji pemetaan, tetapi ia **mengunci kontrak yang
sudah tidak ada**. Perbarui agar test menjadi dokumentasi kontrak yang akurat.

---

## 5. Yang Sudah Benar (jangan diubah)

| Aspek | Bukti |
|---|---|
| **Identitas mahasiswa** | `ml_adapter.resolve_student_identifier` memakai `user.nim`; ML memakai `student` sebagai kunci. Konsisten. |
| **Skala nominal** | Tidak ada konversi. `_to_amount` mengirim IDR apa adanya; ML dilatih pada `expenses_idr_synthetic.csv` (IDR). **Benar** — jangan tambahkan pembagian 1000. |
| **Pencegahan fallback CSV** | `ml_client.build_payload` menolak `transactions` kosong agar ML tidak membaca `expenses.csv` miliknya sendiri. **Sangat penting**, pertahankan. |
| **Kategori** | `category_mapping.ML_CATEGORIES` = 7 kategori identik `RAW_CATEGORIES`. Ada fallback `Lainnya` yang dipetakan eksplisit. |
| **`422` tanpa fallback** | `MLValidationError` sengaja tidak di-fallback agar bug pemetaan tidak tersembunyi. **Desain benar.** |
| **`503` → fallback** | `MLServiceUnavailable` boleh fallback. Tepat. |
| **`INSUFFICIENT_HISTORY`** | Ditangani sebagai keadaan normal, `""` → `None` di `_as_date`. Tepat. |
| **`/recommend` dipilih** | Klien memakai `/recommend` karena superset `/predict`. Tepat. |
| **Retry terbatas** | Hanya `ConnectError`/`ConnectTimeout`; `422`/`503` tidak diulang. Tepat. |
| **`ml_predicted_expense` = estimasi akhir bulan** | Bukan keluaran langsung ML; didokumentasikan di model & service. Tepat. |
| **`category_predictions` turunan** | Disajikan sebagai estimasi turunan, diberi label di UI. Jujur. |
| **K-Means & `ml_confidence` dihapus** | Dikonfirmasi tidak ada di skema, model, maupun template. Tepat. |
| **Test suite lain** | `test_schema_contract` ✅, `test_ml_adapter` ✅ lulus. |

---

## 6. Berkas yang Perlu Diubah (urutan eksekusi)

| Urutan | Berkas | Perubahan | Prioritas |
|---|---|---|---|
| 1 | `app/services/finance_sync.py` | Pisahkan kolom realisasi vs prediksi di `_persist_budget_row`; jangan tulis kolom prediksi saat `include_prediction=False` | **P0** |
| 2 | `tests/test_finance_sync_ml.py` | Tambah test regresi `include_prediction=False`; perbaiki fixture agar tidak bergantung `date.today()` | **P0** |
| 3 | `app/schemas/ml_prediction.py` | `algorithm` default → `Random Forest Regressor (FinMind-ML)` | P1 |
| 4 | `app/services/finance_sync.py` | `MLForecastView.algorithm` default + isi dari `model_name` | P1 |
| 5 | `app/templates/mahasiswa/dashboard.html` | `<h3>` dan label Chart.js → `Random Forest Regressor` | P1 |
| 6 | `tests/test_template_render.py` | Assertion `"Linear Regression"` → `"Random Forest Regressor"` | P1 |
| 7 | `app/main.py`, `app/schemas/budget.py`, `README.md` | Docstring/dokumentasi → Random Forest | P1 |
| 8 | `tests/test_finance_sync_ml.py`, `tests/test_ml_contract.py`, `tests/test_schema_contract.py` | Fixture/assertion → nilai artefak nyata (`LAYAK_PROTOTIPE_V1`, `127223.14`, `true`) | P3 |

**Tidak perlu diubah:** `app/models/budget_prediction.py`,
`app/services/ml_client.py`, `app/services/ml_adapter.py`,
`app/services/category_mapping.py`, `app/routers/ml_predictions.py`,
`app/routers/dashboard.py`, `app/schemas/dashboard.py`.

---

## 7. Risiko Kompatibilitas

| Risiko | Tingkat | Mitigasi |
|---|---|---|
| Perbaikan P0 mengubah perilaku insert: baris baru tanpa prediksi bisa punya `model_status=NULL` | Rendah | Isi nilai netral eksplisit (`MODEL_STATUS_DISABLED`) pada insert; hanya **update** yang mempertahankan nilai lama. |
| Template mengandalkan `model_status == ML_DISABLED` untuk menampilkan pesan | Rendah | Setelah P0, `ML_DISABLED` hanya muncul bila ML memang tidak pernah dipanggil. Pesan tetap relevan. |
| Mengubah `algorithm` default mematahkan test yang mengunci string | Sedang | Perbarui `tests/test_template_render.py:81` pada commit yang sama. |
| ML masih **prototipe** (`LAYAK_PROTOTIPE_V1`), `wape_pct = 18.62` | **Tinggi (produk)** | `usage_warning` wajib ditampilkan. Jangan aktifkan `ML_SERVICE_ENABLED=true` di produksi sebelum keputusan produk. |
| `tolerance_nominal` = 127223 IDR cukup lebar (~27% dari prediksi 466k) | Sedang | Sudah ditampilkan sebagai rentang `lower_bound`–`upper_bound`. Pertahankan. |
| Port ML: `.env` memakai `8001`, dokumentasi ML memakai `8000` | Rendah | Bukan bug; pastikan uvicorn ML dijalankan dengan `--port 8001`. |
| ML membaca `expenses.csv` (INR 2024) bila `transactions` kosong | Tinggi bila terjadi | Sudah dicegah di `build_payload`. Jangan dilonggarkan. |

---

## 8. Urutan Implementasi + Test yang Disarankan

```
Tahap 1 (P0 — wajib sebelum ML diaktifkan)
  1.1  Perbaiki _persist_budget_row: pisahkan kolom realisasi vs prediksi
  1.2  Perbaiki fixture test_finance_sync_ml agar tidak bergantung date.today()
  1.3  Tambah test regresi include_prediction=False
  1.4  Jalankan: python -m tests.test_finance_sync_ml   → harus LULUS

Tahap 2 (P1 — kebenaran label)
  2.1  Perbarui algorithm default di skema & MLForecastView
  2.2  Perbarui dashboard.html (2 lokasi)
  2.3  Perbarui assertion test_template_render.py
  2.4  Perbarui docstring main.py, budget.py, README.md
  2.5  Jalankan: python -m tests.test_template_render
                 python -m tests.test_schema_contract

Tahap 3 (P3 — fixture kontrak)
  3.1  Perbarui fixture model/status/tolerance di 3 berkas test
  3.2  Jalankan seluruh:
         python -m tests.test_ml_contract
         python -m tests.test_ml_adapter
         python -m tests.test_finance_sync_ml
         python -m tests.test_schema_contract
         python -m tests.test_template_render
         python -m tests.test_legacy_ml_removed

Tahap 4 (verifikasi manual, ML tetap OFF)
  4.1  ML_SERVICE_ENABLED=false → pastikan UI menampilkan "belum diaktifkan"
  4.2  Nyalakan ML di port 8001, ML_SERVICE_ENABLED=true (lokal saja)
  4.3  Buka /dashboard → catat projected_7d_expense
  4.4  Tambah satu transaksi → buka /predictions
  4.5  Pastikan proyeksi TIDAK hilang (bukti P0 beres)
  4.6  Kembalikan ML_SERVICE_ENABLED=false
```

---

## 9. Catatan Audit

- Seluruh pemeriksaan bersifat **read-only**. Tidak ada berkas sumber yang diubah
  dan tidak ada commit yang dibuat.
- Skrip verifikasi sementara (`.audit_tmp_check.py`) sudah **dihapus** dan tidak
  pernah masuk ke git.
- `ML_SERVICE_ENABLED=false` dikonfirmasi di `.env` dan **tidak diubah**.
- Baseline test pada saat audit: `test_schema_contract` ✅, `test_ml_adapter` ✅,
  `test_finance_sync_ml` ❌ (gagal karena tanggal — lihat §4 P2).
- Sumber kontrak ML yang dibaca: `api/main.py`, `api/schemas.py`,
  `models/forecast_metadata.json`, `outputs/metrics/recommendation_example.json`,
  `src/finmind_ml/preprocessing.py`, `src/finmind_ml/recommendation.py`.
