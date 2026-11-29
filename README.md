# FinMind — Smart Financial Management & Expense Forecasting

FinMind adalah aplikasi manajemen keuangan mahasiswa berbasis **FastAPI**, **PostgreSQL (Supabase)** via **SQLAlchemy**, **Machine Learning (Random Forest & K-Means)** terintegrasi langsung di backend Python, serta antarmuka **HTML / Tailwind CSS (Jinja2)** berdesain *dark-mode*.

---

## Struktur Proyek

```text
finmind-BE/
├── app/
│   ├── __init__.py
│   ├── config.py                  # Pembacaan konfigurasi dari .env
│   ├── database.py                # Koneksi Supabase PostgreSQL via SQLAlchemy & sessionmaker
│   ├── security.py                # Bcrypt password hashing, JWT/Cookie auth & RBAC
│   ├── seeder.py                  # Auto-seeder akun default & kategori awal
│   ├── templating.py              # Konfigurasi Jinja2 & filter format Rupiah/tanggal
│   ├── main.py                    # Entrypoint FastAPI, lifespan DB init/seeder, static & routers
│   ├── ml/
│   │   ├── __init__.py
│   │   └── expense_forecaster.py  # RandomForestRegressor + KMeans + StandardScaler
│   ├── models/                    # SQLAlchemy ORM models
│   │   ├── user.py                # Tabel users (id, nim, password_hash, nama, role)
│   │   ├── category.py            # Tabel categories
│   │   ├── transaction.py         # Tabel transactions
│   │   └── budget_prediction.py   # Tabel budgets_predictions
│   ├── schemas/                   # Pydantic v2 validation schemas
│   ├── services/
│   │   └── finance_sync.py        # Sinkronisasi realisasi, anggaran, ML & risk_status
│   ├── routers/                   # Endpoint REST API & Web Views
│   │   ├── auth.py
│   │   ├── dashboard.py
│   │   ├── transactions.py
│   │   ├── categories.py
│   │   ├── budgets.py
│   │   └── ml_predictions.py
│   ├── static/css/app.css         # Styling tambahan dark-mode
│   └── templates/                 # Jinja2 HTML/Tailwind templates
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
```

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

---

## Akun Default (Auto-Seeder)

Saat aplikasi startup pertama kali (atau tabel `users` masih kosong), `app/seeder.py` otomatis membuat 2 akun:

| Role | NIM / Username | Password | Nama | Redirect Dashboard |
| :--- | :--- | :--- | :--- | :--- |
| `mahasiswa` | `244107020195` | `244107020195` | Arya Ramadhan | `/mahasiswa/dashboard` |
| `admin` | `admin` | `admin` | Administrator FinMind | `/admin/dashboard` |

---

## Ringkasan Endpoint Utama

### Autentikasi (Single Login)
- `GET /login` & `POST /login` — Halaman login web (cookie `HttpOnly` JWT + redirect otomatis sesuai `role`)
- `POST /api/auth/login` — Login REST API (`nim`, `password`) mengembalikan Bearer JWT & `redirect_url`
- `GET /api/auth/me` — Profil pengguna aktif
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
- `POST /api/ml/predict`, `GET /api/ml/predictions/{periode_bulan}` — Eksekusi & rincian model **Random Forest Regressor** dan **K-Means Clustering**
