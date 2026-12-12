# FinMind — Smart Financial Management & Expense Forecasting

FinMind adalah aplikasi manajemen keuangan mahasiswa berbasis **FastAPI**, **PostgreSQL (Supabase)** via **SQLAlchemy**, prediksi pengeluaran melalui **layanan terpisah FinMind-ML** (Random Forest Regressor, horizon 7 hari), serta antarmuka **HTML / Tailwind CSS (Jinja2)** berdesain *dark-mode*.

> **Catatan prediksi:** FinMind-BE **tidak lagi** melatih model sendiri. Seluruh
> proyeksi berasal dari layanan FinMind-ML (`POST /recommend`). Artefak model
> tersebut berstatus `LAYAK_PROTOTIPE_V1_NILAI_TAMBAH_ML_BELUM_TERBUKTI` dan
> **belum mengalahkan baseline global** (RMSE 166,34 vs 165,67), sehingga setiap
> angka prediksi ditampilkan bersama `usage_warning` dan interval toleransi.

---

## Arsitektur Prediksi

```text
Browser / API Client
        │
        ▼
FinMind-BE  (port 8000)                    FinMind-ML  (port 8001)
  routers/*.py                               api/main.py
        │                                          ▲
        ▼                                          │ HTTP (httpx)
  services/finance_sync.py  ──►  services/ml_client.py ─┘
        │                            (transport: /health, /predict, /recommend)
        ▼
  services/ml_adapter.py  ──►  services/category_mapping.py
  (nim → student, Rupiah penuh, 7 kategori Indonesia → Inggris, audit nominal)
        │
        ▼
  budgets_predictions (PostgreSQL)
```

Poin penting:

- **Identitas:** `nim` dikirim sebagai `student` (unik). `nama` tidak dipakai
  karena tidak unik.
- **Satuan:** nominal dikirim sebagai Rupiah penuh, tanpa pembagian 1000.
- **Horizon:** model memproyeksikan **7 hari**. Agar tidak selalu menghasilkan
  status `safe` palsu, proyeksi diskalakan linier ke akhir bulan
  (`realisasi + laju_harian × sisa_hari`) sebelum dibandingkan dengan anggaran
  bulanan.
- **Realisme kegagalan:** `422` **tidak** di-fallback (menandakan bug pemetaan
  kategori); `503`/timeout boleh fallback dan ditandai `ML_UNAVAILABLE`.
- **Jejak audit:** total nominal yang dikirim selalu dibandingkan dengan total di
  database dan hasilnya ditampilkan pada halaman prediksi.
- **`INSUFFICIENT_HISTORY` bukan galat:** bila riwayat pengguna belum mencapai
  28 hari, FinMind-ML membalas `200` dengan `status: "INSUFFICIENT_HISTORY"` dan
  `predicted_total_expense_7d: null`. Backend memetakannya menjadi
  `available=false` sehingga tidak ada Rp 0 palsu dan tidak ada 5xx.
- **`level` selalu disertai aturan:** blok `rules` dari `/recommend`
  (`version`, `recent_window_days`, `level_rule`) ikut diteruskan, karena label
  klasifikasi tanpa dasar aturan tidak dapat dipertanggungjawabkan. Pada
  fallback blok ini kosong — dan memang harus kosong.
- **Tidak ada ML di dalam Backend:** implementasi lama
  (`app/ml/expense_forecaster.py` — `RandomForestRegressor` + `KMeans`) sudah
  **dihapus**. Seluruh prediksi berasal dari FinMind-ML; lihat
  [Penghentian Implementasi ML Lama](#penghentian-implementasi-ml-lama).

---

## Penghentian Implementasi ML Lama

Backend sebelumnya memiliki model prediksi **in-process**:
`app/ml/expense_forecaster.py`, yang melatih `RandomForestRegressor` + `KMeans`
**pada setiap request** dari data sintetis yang dikalibrasi ke `monthly_budget`.
Konsekuensinya proyeksi mengikuti anggaran pengguna, bukan pola belanjanya, dan
horizon-nya 30 hari. Modul itu kini **sudah dihapus**.

### Tahapan migrasi yang ditempuh

| Tahap | Kondisi | Perilaku Backend |
| :--- | :--- | :--- |
| 1. Awal | `ML_SERVICE_ENABLED=false` (default) | Prediksi tidak tersedia; `model_status=ML_DISABLED`. Model lama masih ada sebagai rujukan pembanding. |
| 2. Integrasi | `ML_SERVICE_ENABLED=true` | `finance_sync` memakai FinMind-ML melalui `ml_client`. Model lama tetap ada tetapi **tidak pernah dipanggil**. |
| 3. Penghentian | Setelah seluruh suite integrasi lulus | `app/ml/` dihapus, `scikit-learn`/`pandas`/`numpy` dikeluarkan dari `requirements.txt`, kolom warisan di-drop. |

Saklar `ML_SERVICE_ENABLED` sengaja **dipertahankan** meski model lama sudah
hilang: nilainya kini berarti "integrasi aktif / tidak aktif", dipakai oleh
`/health` (status `disabled`) dan `finance_sync` (`ML_DISABLED`). Tanpa saklar
ini, kegagalan integrasi akan tampak seperti kegagalan Backend.

### Yang dipindahkan, bukan dihapus

`parse_month_bounds` adalah **utilitas tanggal murni** (`calendar.monthrange`)
yang ikut tertinggal di modul ML lama. Karena masih dipakai `finance_sync`,
`dashboard`, dan `transactions`, fungsi itu dipindahkan ke
`app/utils/month.py` dengan perilaku **identik**. Fungsi ini permisif terhadap
input longgar (mis. `"2026-1"`); penjagaan format ketat `YYYY-MM` tetap berada
di `validate_target_month` / `MONTH_REGEX`, tempat input pengguna masuk.

### Yang ikut dibersihkan

- `app/ml/` beserta `expense_forecaster.py` dan `__init__.py`.
- `scikit-learn`, `pandas`, `numpy` dari `requirements.txt` — Backend tidak lagi
  memuat pustaka ML lokal sama sekali saat diimpor.
- Kolom `spending_cluster` dan `ml_confidence` dari model
  `budgets_predictions` (drop fisiknya: lihat bagian migrasi 6).

Perubahan ini dikunci oleh `tests/test_legacy_ml_removed.py`, yang gagal bila
`app.ml` dapat diimpor kembali, bila pustaka ML muncul lagi di dependensi, atau
bila sisa nama forecaster lama dipakai di `app/`.

---

## Struktur Proyek

```text
finmind-BE/
├── app/
│   ├── __init__.py
│   ├── config.py                  # Konfigurasi dari .env, termasuk ML_SERVICE_*
│   ├── database.py                # Koneksi Supabase PostgreSQL via SQLAlchemy & sessionmaker
│   ├── security.py                # Bcrypt password hashing, JWT/Cookie auth & RBAC
│   ├── seeder.py                  # Auto-seeder akun default & kategori awal
│   ├── templating.py              # Konfigurasi Jinja2 & filter format Rupiah/tanggal
│   ├── main.py                    # Entrypoint FastAPI, lifespan DB init/seeder, static & routers
│   ├── models/                    # SQLAlchemy ORM models
│   │   ├── user.py                # Tabel users (id, nim, password_hash, nama, role)
│   │   ├── category.py            # Tabel categories
│   │   ├── transaction.py         # Tabel transactions
│   │   └── budget_prediction.py   # Tabel budgets_predictions (+ kolom proyeksi ML)
│   ├── schemas/                   # Pydantic v2 validation schemas
│   ├── services/
│   │   ├── finance_sync.py        # Sinkronisasi realisasi, proyeksi ML & risk_status
│   │   ├── ml_client.py           # Klien HTTP FinMind-ML (transport + exception)
│   │   ├── ml_adapter.py          # Adapter ORM → payload ML + audit integritas
│   │   └── category_mapping.py    # Pemetaan 7 kategori Indonesia → 7 kategori ML
│   ├── routers/                   # Endpoint REST API & Web Views
│   │   ├── auth.py
│   │   ├── dashboard.py
│   │   ├── transactions.py
│   │   ├── categories.py
│   │   ├── budgets.py
│   │   └── ml_predictions.py
│   ├── static/css/app.css         # Styling tambahan dark-mode
│   ├── templates/                 # Jinja2 HTML/Tailwind templates
│   └── utils/
│       └── month.py               # parse_month_bounds: utilitas tanggal bulanan (murni)
├── tests/                         # Uji kontrak ML, adapter, kegagalan, render template
│   └── integration/               # Uji sambungan Backend ↔ FinMind-ML (dua repo)
├── .env                           # Konfigurasi environment & DATABASE_URL Supabase
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Persiapan & Instalasi

### 1. Clone Repository

```bash
git clone <url-repository-anda>
cd finmind-BE
```

### 2. Buat & Aktifkan Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

*(Untuk Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Pastikan Konfigurasi `.env`

Pastikan file `.env` berada di root folder proyek (`finmind-BE/.env`) dengan variabel berikut:

```env
APP_NAME=FinMind
APP_ENV=local
APP_DEBUG=true
PORT=8000

DATABASE_URL=postgresql://<USER>:<PASSWORD>@<HOST>:<PORT>/postgres?sslmode=require
SECRET_KEY=<SECRET_KEY_ANDA>

# --- Integrasi FinMind-ML ---
# Backend memakai port 8000, FinMind-ML WAJIB port lain (default 8001).
ML_SERVICE_BASE_URL=http://127.0.0.1:8001
ML_SERVICE_TIMEOUT=5.0
ML_SERVICE_CONNECT_TIMEOUT=2.0
ML_SERVICE_MAX_RETRIES=1
ML_SERVICE_ENABLED=true
```

| Variabel | Default | Keterangan |
| :--- | :--- | :--- |
| `ML_SERVICE_BASE_URL` | `http://127.0.0.1:8001` | Alamat layanan ML. Trailing slash otomatis dihapus. |
| `ML_SERVICE_TIMEOUT` | `5.0` | Batas waktu baca (detik). |
| `ML_SERVICE_CONNECT_TIMEOUT` | `2.0` | Batas waktu koneksi (detik); layanan mati gagal cepat. |
| `ML_SERVICE_MAX_RETRIES` | `1` | Percobaan ulang, **hanya** untuk kegagalan koneksi. |
| `ML_SERVICE_ENABLED` | `false` | Saklar integrasi. `false` membuat proyeksi kosong dan UI menampilkan status `ML_DISABLED`. |

### 5. Jalankan FinMind-ML (wajib untuk prediksi)

```bash
# Di terminal terpisah, dari repo findmind-ml
uvicorn api.main:app --host 127.0.0.1 --port 8001
```

Verifikasi kesiapan artefak model:

```bash
curl http://127.0.0.1:8001/health         # 503 bila artefak tidak termuat
curl http://127.0.0.1:8000/api/health/ml  # status dari sudut pandang Backend
```

`/api/health/ml` membedakan empat keadaan tanpa pernah membalas 5xx:
`disabled`, `misconfigured` (URL menunjuk port backend sendiri), `unreachable`,
dan `artifact_unavailable`.

### 6. Migrasi Kolom `budgets_predictions` (PENTING untuk database lama)

`Base.metadata.create_all()` hanya membuat tabel yang **belum ada**; ia tidak
menambah kolom pada tabel yang sudah terlanjur dibuat. Bila `budgets_predictions`
sudah ada di database Anda, jalankan sekali:

```sql
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS projected_7d_expense NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS lower_bound         NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS upper_bound         NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS tolerance           NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS model_status        VARCHAR(30);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS usage_warning       VARCHAR(255);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS as_of_date          DATE;
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS history_days        INTEGER;

-- Jejak audit input: jumlah transaksi yang dikirim & kesesuaian total nominal.
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS transaction_count   INTEGER;
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS amounts_consistent  BOOLEAN;

-- Konteks klasifikasi: `level` tidak boleh tampil tanpa aturan dasarnya.
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS level               VARCHAR(60);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS level_rule          VARCHAR(500);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS rules_version       VARCHAR(50);
```

Tanpa langkah ini aplikasi akan gagal dengan `UndefinedColumn` saat menyimpan
proyeksi.

#### Kolom warisan `spending_cluster` dan `ml_confidence` (WAJIB di-drop)

Kedua kolom ini berasal dari forecaster lama (RandomForest + K-Means) yang sudah
**dihapus** dari Backend. FinMind-ML memakai **Random Forest Regressor** dan tidak
menerbitkan klaster perilaku maupun skor keyakinan. Karena tidak ada lagi kode
yang membacanya, keduanya kini di-drop dari model dan harus dibersihkan dari
database lama:

```sql
ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS spending_cluster;
ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS ml_confidence;
```

Tanpa langkah ini kolomnya hanya menjadi sisa kosong: tidak berbahaya, tetapi
menyesatkan karena seolah masih menjadi bagian kontrak model.

`category_predictions` berisi **objek** rincian turunan SQL
(`{month, total_actual, total_projected, breakdown, by_category}`), bukan
keluaran per kategori dari model. Daftar per kategori ada di kunci
`breakdown`. Lihat §7 untuk kontrak lengkapnya.

### 7. Kesegaran Prediksi (`prediction_state`)

Prediksi bisa menjadi **usang**: transaksi atau anggaran berubah setelah
snapshot disimpan. Tanpa penanda eksplisit, angka lama berisiko dibaca sebagai
hasil terkini. Empat kolom baru di `budgets_predictions` menutup celah itu:

| Kolom | Isi |
|---|---|
| `prediction_state` | `never` / `fresh` / `stale` (NOT NULL, CHECK) |
| `prediction_basis_expense` | realisasi saat prediksi disimpan |
| `prediction_basis_budget` | anggaran saat prediksi disimpan |
| `prediction_synced_at` | waktu prediksi berhasil dipersistensi |

Migrasinya ada di `migrations/001_add_prediction_freshness.sql` (idempoten,
lengkap dengan SQL verifikasi dan rollback). **Migrasi tidak dijalankan
otomatis** — jalankan manual setelah diperiksa:

```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -1 -f migrations/001_add_prediction_freshness.sql
```

#### Aturan transisi

| Kejadian | State |
|---|---|
| Baris baru tanpa prediksi valid | `never` |
| Prediksi valid berhasil dipersistensi | `fresh` |
| Transaksi ditambah / diubah / dihapus | `stale` |
| Anggaran berubah | `stale` |
| ML gagal setelah pernah berhasil | `stale` (snapshot dipertahankan) |
| ML gagal tanpa prediksi sebelumnya | `never` |
| Tidak ada perubahan basis | state dipertahankan |

Dua keputusan yang perlu diketahui:

1. **Kesegaran tidak disimpulkan dari selisih nominal.** Fitur ML memakai
   kategori, tanggal, dan jumlah transaksi, sehingga mengubah kategori bisa
   menggeser proyeksi meski total pengeluaran tetap. Karena itu `stale`
   dipicu oleh *jalur tulis*, bukan oleh perbandingan angka.
2. **Snapshot tidak dihapus saat menjadi `stale`.** Yang berubah hanya state;
   `ml_predicted_expense`, `projected_end_balance`, dan `risk_status` tetap
   tersimpan agar prediksi lama masih dapat dipertanggungjawabkan.

State ditulis di `_state_values()` (`app/services/finance_sync.py`), satu-satunya
tempat yang menentukannya, dan dieksekusi oleh `_persist_budget_row()` yang
dilewati semua jalur tulis transaksi maupun anggaran.

#### Dua status risiko

| Field | Basis | Bisa basi? |
|---|---|---|
| `risk_status` (lama) | snapshot prediksi | **ya** |
| `predicted_risk_status` | snapshot prediksi (nama eksplisit) | **ya** |
| `real_risk_status` | realisasi terbaru saja | tidak (dihitung saat baca) |

`risk_status` dipertahankan apa adanya demi kompatibilitas klien lama.
Keduanya memakai `compute_risk_status()` yang sama — tidak ada ambang risiko
baru. Ketika state `stale`/`never`, gunakan `real_risk_status` sebagai rujukan
kondisi terkini, dan jangan menampilkan `predicted_risk_status` sebagai hasil
terbaru.

Field baru ini dikirim secara **aditif** pada `GET /api/budgets`,
`GET /api/budgets/{bulan}`, `GET /api/ml/predictions/{bulan}`,
`POST /api/ml/predict`, dan `GET /api/dashboard/admin`. Tidak ada field lama
yang dihapus atau diganti namanya.

#### `risk_counts` vs `prediction_state_counts` (admin)

Dua metrik ini menjawab dua pertanyaan berbeda dan **tidak boleh dicampur**.

| Field | Menjawab | Basis |
|---|---|---|
| `risk_counts` | Seberapa berisiko mahasiswa **sekarang** | `real_risk_status` (realisasi) |
| `prediction_state_counts` | Apakah angka prediksinya masih bisa dipercaya | `prediction_state` |

`risk_counts` berisi `safe` / `warning` / `overbudget` / `unrated`.

- Status prediksi (`never`/`fresh`/`stale`) **tidak** menentukan bucket risiko.
  Mahasiswa `never` tetap masuk `warning` bila realisasinya sudah 85% anggaran.
- `unrated` berarti risiko **tidak dapat dihitung** — saat ini karena tidak ada
  anggaran bulanan sebagai pembanding. Bucket ini sengaja tidak digabung ke
  `safe`: "belum dinilai" bukan "dinilai aman".
- Risiko prediksi tetap tersedia terpisah di `predicted_risk_status` per baris
  (`student_monitor`) dan tidak pernah ikut menjumlah ke `risk_counts`.

Invarian: `sum(risk_counts.values()) == total_mahasiswa` dan
`sum(prediction_state_counts.values()) == total_mahasiswa`.

#### Basis tanggal proyeksi akhir bulan

`as_of` pada respons FinMind-ML adalah **tanggal acuan prediksi** — hari
observasi terakhir yang dipakai model — bukan tanggal target dan bukan tanggal
sistem. Bukti dari `findmind-ml/src/finmind_ml/preprocessing.py`:
`build_inference_features` menyaring `history["date"] <= as_of_date`, dan
`window_start = as_of + 1` / `window_end = as_of + HORIZON_DAYS`.

Karena `predicted_total_expense_7d` mencakup `as_of + 1 .. as_of + 7`, sisa hari
yang masih perlu diestimasi adalah:

```
remaining_days = max(0, (last_day - as_of).days)
akhir_bulan    = realisasi + (proyeksi_7h / 7) * remaining_days
```

Realisasi hanya mencakup hari sampai `as_of`; seluruh sisa hari belum tercakup.
Karena itu horizon tidak dikurangi dari sisa hari. Bila `as_of` tidak tersedia,
realisasi dipakai apa adanya — tidak ada tanggal acuan yang dikarang.

#### Klasifikasi baris lama (backfill)

Migrasi harus memberi state pada baris yang sudah ada tanpa mengarang bukti.
Bukti snapshot **hanya** boleh berasal dari kolom yang tidak pernah terisi oleh
placeholder. Berdasarkan `_prediction_values()`:

| Kolom | Placeholder (ML nonaktif / gagal) | Layak jadi bukti? |
|---|---|---|
| `ml_predicted_expense` | **terisi** (menyalin realisasi) | ❌ tidak |
| `model_status` | **terisi** (`ML_DISABLED`) | ❌ tidak |
| `as_of_date` | **terisi** (tanggal hari ini) | ❌ tidak |
| `history_days` / `transaction_count` | `0` | ❌ tidak |
| `projected_7d_expense` | `NULL` | ✅ ya |
| `lower_bound` / `upper_bound` / `tolerance` | `NULL` | ✅ ya |

Karena itu aturannya:

- Ada minimal satu dari `projected_7d_expense`, `lower_bound`, `upper_bound`,
  `tolerance` bernilai **NOT NULL** → `stale`.
- Selain itu → `never`.
- **Tidak ada** baris lama yang menjadi `fresh`: tidak ada catatan bahwa
  basisnya masih sama.

`ml_predicted_expense > 0` **tidak boleh** dipakai sebagai bukti: pada baris
tanpa prediksi ML kolom itu berisi `current_expense`, sehingga setiap baris
yang pernah mencatat pengeluaran akan salah ditandai `stale`.
`projected_7d_expense = 0` tetap dihitung sebagai bukti — `0` berarti model
menjawab dengan nilai nol, berbeda dari `NULL` yang berarti model tidak
menjawab.

**Batasan yang diakui:** baris yang hanya pernah menerima prediksi
`INSUFFICIENT_HISTORY` menyimpan keempat kolom bukti sebagai `NULL`, sehingga
tidak dapat dibedakan dari placeholder. Baris seperti itu diklasifikasikan
`never` — lebih jujur daripada `stale` yang menyiratkan pernah ada proyeksi.

#### Kontrak `category_predictions`

Kolom `category_predictions` bertipe `JSON` dan berisi **objek**:

```json
{
  "month": 12,
  "total_actual": 963000.0,
  "total_projected": 1500000.0,
  "breakdown": [{"kategori": "...", "actual_expense": 0, "predicted_expense": 0, "share_percent": 0}],
  "by_category": {"...": 0}
}
```

Daftar per kategori ada di dalam `breakdown`. Skema `BudgetPredictionOut`
mendeklarasikannya sebagai `dict[str, Any]` dan menormalkan bentuk warisan
(`list` → `{"breakdown": [...]}`, `NULL` → `{}`) saat serialisasi, sehingga
satu baris lama tidak dapat lagi menjatuhkan `GET/POST/PUT /api/budgets*`
dengan HTTP 500. Normalisasi terjadi di memori; isi JSON di database tidak
diubah.



---

## Menjalankan Aplikasi

### Opsi A: Jalankan Seeder Manual (Opsional — juga berjalan otomatis saat startup)

```bash
python -m app.seeder
```

### Opsi B: Jalankan Server FastAPI via Uvicorn

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Setelah server berjalan:
- **Halaman Login Web**: `http://127.0.0.1:8000/login`
- **Dokumentasi Swagger API**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/api/health`
- **Status Layanan ML**: `http://127.0.0.1:8000/api/health/ml`

### Menjalankan Uji

Uji tidak memerlukan PostgreSQL maupun layanan ML yang hidup: database memakai
SQLite sementara dan HTTP ditiru dengan `httpx.MockTransport`.

Cara paling andal adalah menjalankan seluruh suite lewat runner, karena setiap
suite menyetel `DATABASE_URL`/`ML_SERVICE_*` pada level modul:

```bash
python tests/run_all.py               # semua suite, satu proses per suite
```

Atau satu per satu:

```bash
python -m tests.test_ml_adapter       # pemetaan kategori, nim→student, audit nominal
python -m tests.test_ml_contract      # kontrak vs outputs/metrics/recommendation_example.json
python -m tests.test_ml_failures      # timeout/422/503, proyeksi akhir bulan, risk_status
python -m tests.test_finance_sync_ml  # end-to-end finance_sync + penyimpanan ke DB
python -m tests.test_template_render  # render template tanpa kebocoran nilai None
python -m tests.test_schema_contract  # model & skema vs keluaran Random Forest Regressor
python -m tests.test_legacy_ml_removed # pastikan implementasi ML lama tidak kembali
python -m tests.test_projection_basis_and_risk_counts  # as_of proyeksi + risk_counts/unrated
```

#### Uji integrasi Backend ↔ FinMind-ML

Folder `tests/integration/` menguji **sambungan kedua repository**, bukan satu
unit pada satu waktu. Fokusnya: kesesuaian format transaksi, pemetaan kategori,
pengiriman request, penerimaan response, penanganan kegagalan, dan kontrak.

```bash
python tests/integration/run_integration.py   # semua suite integrasi
```

Atau satu per satu:

```bash
python -m tests.integration.test_transaction_format    # 4 kolom, satuan, domain kategori
python -m tests.integration.test_request_response      # payload terkirim, angka respons utuh
python -m tests.integration.test_integration_failures  # ML mati, timeout, 422, 503, 5xx, riwayat kurang
python -m tests.integration.test_integration_contract  # blok & 22 kunci vs api/schemas.py FinMind-ML
```

| Suite | Kondisi yang dicakup |
| :--- | :--- |
| `test_transaction_format` | `extra="forbid"` (tepat 4 kolom), tipe nilai, Rupiah penuh tanpa pembagian 1000, `nim` sebagai `student`, pemetaan kategori tanpa kehilangan transaksi |
| `test_request_response` | URL/path `/recommend`, body JSON, angka `lower_bound`/`upper_bound`/`tolerance` sampai utuh, blok `model`/`rules`/`usage_warning` terbawa |
| `test_integration_failures` | layanan mati, timeout, `422` (tanpa fallback), `503` artefak, `5xx`, JSON rusak, blok wajib hilang, `INSUFFICIENT_HISTORY` (termasuk `""` → `None`) |
| `test_integration_contract` | lima blok respons, 22 kunci entri, konstanta status/metode, `TransactionIn`, dan `MLForecastView` sampai ke template |

Sumber kebenaran uji kontrak adalah berkas **milik repo ML**
(`api/schemas.py` dan `outputs/metrics/recommendation_example.json`), sehingga
perubahan kontrak di sisi ML akan menggagalkannya. Bila kedua repo tidak
bersebelahan, set lokasinya:

```bash
FINMIND_ML_REPO="D:/path/findmind-ml" python tests/integration/run_integration.py
```

> Uji ini tetap **tidak** memerlukan layanan ML yang hidup: HTTP ditiru dengan
> `httpx.MockTransport` yang memutar ulang body berbentuk kontrak resmi, dan
> permintaannya direkam agar isi yang benar-benar dikirim dapat diperiksa.

`tests/run_all.py` memberi **setiap** suite `DATABASE_URL` sendiri di `%TEMP%`,
sehingga proses anak tidak dapat mewarisi kunci SQLite dari suite sebelumnya.
Log ditulis bertahap ke `tests/last_run.log` (di-ignore git), jadi bila proses
induk dihentikan di tengah jalan pun jejak suite yang sudah selesai tetap ada.

> Jika `test_finance_sync_ml` dijalankan berulang di luar runner, hapus dulu
> `%TEMP%\finmind_ml_integration.db`. Sisa berkas SQLite yang masih terkunci
> membuat suite menggantung; runner sudah menghapusnya otomatis.

Uji kontrak membaca contoh respons resmi FinMind-ML. Bila kedua repo tidak
berada dalam satu folder induk, set lokasinya secara eksplisit:

```bash
FINMIND_ML_EXAMPLE="D:/path/findmind-ml/outputs/metrics/recommendation_example.json" \
  python -m tests.test_ml_contract
```

---

## Akun Default (Auto-Seeder)

Saat aplikasi startup pertama kali (atau tabel `users` masih kosong), `app/seeder.py` otomatis membuat 2 akun.

**Login memakai email**, bukan NIM. Kolom `nim` hanya identitas akademik dan boleh kosong.

| Role | Email | Password | Nama | Redirect Dashboard |
| :--- | :--- | :--- | :--- | :--- |
| `mahasiswa` | `arya.ramadhan@finmind.app` | `FinMind123` | Arya Ramadhan | `/mahasiswa/dashboard` |
| `admin` | `admin@finmind.app` | `Admin123` | Administrator FinMind | `/admin/dashboard` |

### Migrasi database lama: login beralih ke email

Pendaftaran akun sudah meminta email sejak awal, tetapi login masih memakai
NIM/username — akibatnya pengguna mendaftar dengan email lalu tidak dapat masuk
dengan data yang baru saja ia isi. Migrasi `002` menutup celah itu:

```bash
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -1 -f migrations/002_add_user_email.sql
```

Isi migrasi (`migrations/002_add_user_email.sql`):

- menambah kolom `email` (`VARCHAR(160)`), unik **tanpa memandang huruf besar/kecil**;
- membuat `nim` boleh `NULL` (admin tidak punya NIM);
- mengisi email baris lama dari NIM (`<nim>@finmind.app`) supaya setiap akun
  langsung punya kredensial. **Alamat hasil backfill perlu diganti** bila bukan
  alamat sebenarnya; migrasi tidak mengarang alamat pribadi.

Password **tidak** direset oleh migrasi. Untuk menyiapkan akun demo yang mudah
diketik, jalankan skrip terpisah:

```bash
python scripts/set_demo_credentials.py            # email + password akun demo
python scripts/apply_email_login_migration.py     # migrasi + kosongkan transaksi
python scripts/cleanup_test_accounts.py           # hapus akun sisa uji integrasi
```

Verifikasi tanpa membuka port (memakai `TestClient`):

```bash
python scripts/verify_email_login_live.py
```

### Perubahan kontrak API

| Sebelum | Sesudah |
| :--- | :--- |
| `POST /api/auth/login` body `{"nim": "...", "password": "..."}` | `{"email": "...", "password": "..."}` |
| `POST /login` (form web) field `nim` | field `email` |
| `UserOut.nim` wajib | `UserOut.nim` opsional, `UserOut.email` wajib |
| `UserCreate.nim` wajib | `UserCreate.email` wajib, `nim` opsional |

Email dinormalisasi (dipangkas, huruf kecil) di klien maupun backend, sehingga
`Budi@Mail.com` dan `budi@mail.com` adalah akun yang sama. Klaim `sub` pada JWT
tetap berisi NIM bila akun memilikinya, dan berisi email untuk akun tanpa NIM —
`get_optional_user` menangani keduanya sehingga sesi lama tetap berlaku.

---

## Ringkasan Endpoint Utama

### Autentikasi (Single Login)
- `GET /login` & `POST /login` — Halaman login web (cookie `HttpOnly` JWT + redirect otomatis sesuai `role`). Field: `email`, `password`.
- `POST /api/auth/login` — Login REST API (`email`, `password`) mengembalikan Bearer JWT & `redirect_url`
- `GET /api/auth/me` — Profil pengguna aktif (`id`, `nim` opsional, `email`, `nama`, `role`)
- `GET /logout` / `POST /api/auth/logout` — Logout

### Dashboard & Core Keuangan
- `GET /mahasiswa/dashboard?target_month=YYYY-MM` — Dashboard mahasiswa interaktif
- `GET /admin/dashboard?target_month=YYYY-MM` — Dashboard admin monitoring risiko mahasiswa
- `GET /api/dashboard/summary?target_month=YYYY-MM` — Ringkasan sinkron realisasi aktual & proyeksi ML
- `GET /api/dashboard/admin/summary?target_month=YYYY-MM` — Ringkasan agregat platform (khusus `admin`)

### Transaksi, Kategori, Anggaran & ML
- `GET/POST /api/transactions`, `PUT/DELETE /api/transactions/{id}` — CRUD transaksi (otomatis sinkron ke `budgets_predictions`)
- `GET/POST /api/categories`, `PUT/DELETE /api/categories/{id}` — Manajemen kategori pemasukan/pengeluaran
- `GET/POST /api/budgets`, `GET/PUT /api/budgets/{periode_bulan}` — Batas anggaran bulanan, Sisa Riil, Proyeksi Akhir & `risk_status` (`safe`, `warning`, `overbudget`)
- `POST /api/ml/predict`, `GET /api/ml/predictions/{periode_bulan}` — Proyeksi 7 hari dari layanan **FinMind-ML** (Random Forest Regressor) beserta `projected_7d_expense`, `lower_bound`/`upper_bound`, `tolerance`, `model_status`, `usage_warning`, `level` + `level_rule`, dan `transaction_count`/`amounts_consistent` sebagai jejak audit input.

> Respons ML **tidak** lagi memuat `cluster_analysis` (K-Means) maupun
> `ml_confidence`. Keduanya milik forecaster lama dan tidak diterbitkan oleh
> model Random Forest Regressor, sehingga menyertakannya berarti mengarang angka.
> `category_predictions` tetap ada tetapi bersifat opsional (boleh kosong).


### Penyempurnaan integrasi: snapshot dan analisis aktual

- GET `/api/ml/predictions/{YYYY-MM}` hanya membaca snapshot tanpa inferensi atau
  penulisan. Respons `prediction_state=never`, `model_status=NOT_GENERATED`, dan
  proyeksi tujuh hari `null` menandakan snapshot belum tersedia.
- POST `/api/ml/predict` hanya membuat prediksi bulan berjalan. Periode lain
  ditolak 409; snapshot historis dibaca melalui GET. Permintaan identik untuk
  snapshot terbaru pada hari yang sama menggunakan hasil tersimpan.
- Dashboard, halaman anggaran, dan navigasi Flutter tidak memicu inferensi.
- Proyeksi akhir bulan = realisasi + `(prediksi_7_hari / 7) * sisa_hari`.
  Proyeksi agregat diprorata jika sisa bulan kurang dari tujuh hari. Snapshot
  bulan berjalan dengan basis rumus lama ditandai perlu diperbarui saat dibaca.
- Pemasukan dan grafik harian memakai transaksi aktual, tanpa substitusi
  anggaran sebagai pemasukan atau interpolasi pengeluaran harian.
- Pola Konsumsi memakai GET `/api/analysis/spending-pattern?target_month=YYYY-MM`.
  Persentase jumlah transaksi terpisah dari persentase nominal. Perbandingan
  bulan berjalan memakai tanggal setara, termasuk ketika bulan lalu lebih pendek.
- Kategori inference memakai padanan eksplisit. Kategori custom/tidak dikenal
  dan Lainnya menghasilkan `ML_INVALID_INPUT` tanpa membuang transaksi dari
  analisis aktual. Akun tanpa NIM memakai `finmind:user:<id>` sebagai student.
- K-Means tetap penelitian; artefak aktif Random Forest tidak dilatih ulang.
