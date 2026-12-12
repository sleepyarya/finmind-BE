# Penyempurnaan integrasi FinMind

Status implementasi: **Completed**. Perubahan lokal developer dipertahankan.
Tidak ada perubahan secret, environment produksi, skema database, versi
dependency, dataset penelitian, atau artefak model. Tidak ada retraining.

## Perubahan

- Pola Konsumsi terhubung ke statistik aktual melalui repository, model,
  Cubit dan dependency injection. Pemilihan bulan, refresh, loading, empty,
  error/retry dan penjelasan sampel kecil tersedia.
- Grafik per hari, distribusi nominal, rata-rata, kategori terbesar,
  perbandingan periode dan indikator memakai respons backend. Persentase
  frekuensi dipisahkan dari persentase nominal. K-Means/centroid/silhouette
  statis dan pengaturan klaster tanpa fungsi dihapus dari aplikasi.
- Grafik dashboard menggunakan realisasi harian aktual, tanpa kurva proyeksi
  harian yang menduplikasi realisasi. Tema, warna dan komponen lama dipakai.
- Proyeksi akhir bulan memakai seluruh sisa hari. Contoh Rp1.000.000 +
  (Rp700.000 / 7) × 20 hari = Rp3.000.000. Saldo proyeksi menggunakan basis
  anggaran snapshot, bukan selisih antara prediksi dan realisasi.
- GET prediksi hanya membaca snapshot. Snapshot belum tersedia dinyatakan
  dengan `NOT_GENERATED`/`never`. POST dibatasi pada bulan berjalan;
  pengulangan identik pada snapshot terbaru hari yang sama memakai cache.
  Penulisan diserialisasi per pengguna melalui lock PostgreSQL.
- Perubahan transaksi/anggaran menandai snapshot usang. Perubahan histori
  bulan sebelumnya juga menginvalidasi snapshot yang bergantung padanya.
  Kegagalan refresh mempertahankan snapshot lama dan tidak mengklaim sukses.
- Perbandingan bulan berjalan memakai tanggal setara pada kedua periode;
  bulan sebelumnya yang lebih pendek ditangani dengan batas tanggal bersama.
- Akun tanpa NIM memakai ID internal. Hanya pengeluaran dalam jendela histori
  dikirim; identitas, horizon, tanggal respons dan angka non-finite divalidasi.
- Kategori custom/tidak dikenal dan Lainnya memerlukan padanan eksplisit;
  respons `ML_INVALID_INPUT` menjelaskan masalah. Transaksi tetap tersedia
  pada analisis aktual, tanpa dipaksakan menjadi Stationery.
- Pendaftaran dan pemulihan diarahkan ke administrator. Tidak ada pesan
  email terkirim atau pendaftaran berhasil tanpa operasi yang nyata.
- Pergantian akun membuang state keuangan dan navigasi lama. Respons HTTP
  sesi sebelumnya tidak dapat menghapus token akun baru.

## Validasi yang dijalankan

| Pemeriksaan | Hasil |
| --- | --- |
| Flutter analyze terakhir | Completed — no issues found |
| Seluruh unit/widget test tingkat atas | Completed — 788 passed |
| Pengujian ulang dashboard/layout setelah penyempurnaan grafik terakhir | Completed — 40 passed |
| Backend: spending pattern | Completed — 39 passed |
| Backend: basis proyeksi dan risiko | Completed — 15 passed |
| Backend: finance sync ML | Completed — 3 passed |
| Backend: persistensi snapshot | Completed — 12 passed |
| Backend: kesegaran snapshot | Completed — 15 passed |
| Backend: login email | Completed — 12 passed |
| Backend: kontrak anggaran | Completed — 10 passed |
| Backend: adapter, kegagalan ML dan kontrak model | Completed — 14 passed |
| Backend: regresi baru penyempurnaan | Completed — 22 passed |
| Backend: dashboard web | Completed — 16 passed |
| Backend: schema contract | Completed — 7 passed |
| ML API = modul = CLI = golden file | Completed — 35/35 |
| Artefak ML asli: ID internal dan histori 28 hari kalender | Completed |
| Artefak ML asli: 28 transaksi pada satu tanggal tetap histori satu hari | Completed |
| PostgreSQL/Supabase live dan locking lintas worker | Not Tested |
| Deployment dan perangkat fisik/emulator | Not Tested |

Tes backend memakai SQLite sementara dan mock. Tes Flutter memakai fixture;
folder integrasi yang dapat menulis layanan/database nyata dikecualikan.
Pengujian penuh Flutter sempat gagal karena temp drive C penuh, lalu berhasil
dengan temp di workspace drive D. Regresi yang ditemukan telah diperbaiki.
Ada deprecation warning Starlette/httpx dari dependensi lingkungan pengujian;
versi dependensi tidak diubah untuk menutup warning tersebut.

Artefak `expense_forecaster.joblib` tetap memiliki SHA-256:
`8261850f715cc1e656d70d7dccebf61e3ce861d5cc7ac7b1ee9af09bf3f1a5f9`.
Model aktif Random Forest Regressor, dilatih dari data IDR sintetis; validasi
pada transaksi nyata belum tersedia. K-Means tetap penelitian PBL.

## File penting

- Backend: `app/services/finance_sync.py`, `spending_pattern.py`,
  `ml_adapter.py`, `category_mapping.py`, `ml_client.py`.
- Backend: `app/routers/ml_predictions.py`, `budgets.py`,
  `app/schemas/spending_pattern.py`.
- Frontend: `lib/presentation/choses_mode/pages/pola_konsumsi_page.dart`,
  `dashboard_page.dart`, `account_access_page.dart`, `register_page.dart`,
  `reset_password_page.dart`, `rekomendasi_keuangan_page.dart`, `root_gate.dart`.
- Frontend: `lib/data/models/spending_pattern.dart`,
  `lib/data/repositories/spending_pattern_repository.dart`,
  `lib/presentation/bloc/spending_pattern/`, `lib/core/di/app_dependencies.dart`,
  `lib/presentation/bloc/ml/ml_cubit.dart`, `lib/data/api_client.dart`.
- ML: `docs/PRODUCTION_INTEGRATION.md`.
- Pengujian baru: `tests/test_finmind_refinements.py`,
  `tests/integration/verify_real_ml_contract.py`,
  `test/spending_pattern_test.dart`, `test/session_isolation_test.dart`.
