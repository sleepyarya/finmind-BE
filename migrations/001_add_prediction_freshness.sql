-- ============================================================================
-- FinMind BE — Migrasi Tahap 2: Kolom Kesegaran Prediksi
-- Tabel : budgets_predictions
-- DBMS  : PostgreSQL (produksi). Lihat catatan SQLite di bagian akhir.
-- ============================================================================
--
-- Menambahkan empat kolom yang membuat status kesegaran snapshot prediksi
-- menjadi eksplisit dan dapat diaudit:
--
--   prediction_state          never | fresh | stale
--   prediction_basis_expense  realisasi saat prediksi disimpan
--   prediction_basis_budget   anggaran saat prediksi disimpan
--   prediction_synced_at      waktu prediksi berhasil dipersistensi
--
-- Migrasi ini AMAN dijalankan berulang (idempoten) dan TIDAK mengubah nilai
-- lama apa pun: current_expense, real_remaining_budget, ml_predicted_expense,
-- projected_end_balance, dan risk_status dibiarkan apa adanya.
--
-- Urutan langkah WAJIB diikuti: ADD -> BACKFILL -> SET NOT NULL -> CHECK.
-- Menetapkan NOT NULL sebelum backfill akan gagal bila ada baris lama NULL.
--
-- Jalankan di dalam transaksi, lalu periksa hasil verifikasi (bagian D)
-- SEBELUM COMMIT.
--
--   psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -1 -f migrations/001_add_prediction_freshness.sql
--
-- Uji dulu di PostgreSQL terisolasi (bukan database FinMind):
--
--   python scripts/verify_prediction_freshness_postgres.py
--
-- Skrip itu menjalankan berkas ini apa adanya di schema sekali-pakai, lalu
-- melaporkan hasil D1-D7, constraint, NUMERIC/TIMESTAMPTZ, idempotensi, dan
-- rollback. Klaster ujinya dapat disediakan lewat
-- ``scripts/postgres_test_cluster.sh``.
--
-- ============================================================================


-- ---------------------------------------------------------------------------
-- A. Tambahkan kolom (idempoten)
-- ---------------------------------------------------------------------------
-- Presisi Numeric mengikuti kolom uang lain di tabel ini: NUMERIC(14,2).

ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS prediction_state         VARCHAR(10);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS prediction_basis_expense NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS prediction_basis_budget  NUMERIC(14,2);
ALTER TABLE budgets_predictions ADD COLUMN IF NOT EXISTS prediction_synced_at     TIMESTAMPTZ;

-- Default ``never`` dipasang sebagai default kolom, bukan hanya saat backfill,
-- supaya baris yang dibuat jalur lain (mis. INSERT manual) tetap valid.
ALTER TABLE budgets_predictions ALTER COLUMN prediction_state SET DEFAULT 'never';


-- ---------------------------------------------------------------------------
-- B. Backfill konservatif
-- ---------------------------------------------------------------------------
-- Tujuan: memberi setiap baris lama state yang **paling tidak menyesatkan**.
-- Tidak ada baris lama yang boleh ditandai 'fresh' — tidak ada catatan bahwa
-- basisnya masih sama, jadi klaim itu akan menyesatkan.
--
-- KRITERIA BUKTI SNAPSHOT ML
-- --------------------------
-- Bukti harus berasal dari kolom yang HANYA terisi ketika FinMind-ML benar-benar
-- mengembalikan proyeksi (dan karenanya tidak pernah terisi oleh placeholder).
-- Berdasarkan jalur tulis di ``finance_sync._prediction_values``:
--
--   KOLOM                    PLACEHOLDER (ML_DISABLED / tidak dipanggil)
--   -----------------------  --------------------------------------------
--   ml_predicted_expense     DIISI (menyalin realisasi) -> BUKAN bukti
--   model_status             DIISI ('ML_DISABLED')      -> BUKAN bukti
--   as_of_date               DIISI (tanggal hari ini)   -> BUKAN bukti
--   history_days             0                          -> BUKAN bukti
--   transaction_count        0                          -> BUKAN bukti
--   projected_7d_expense     NULL                       -> BUKTI
--   lower_bound              NULL                       -> BUKTI
--   upper_bound              NULL                       -> BUKTI
--   tolerance                NULL                       -> BUKTI
--
-- Karena itu bukti = salah satu dari: projected_7d_expense, lower_bound,
-- upper_bound, tolerance bernilai NOT NULL.
--
-- ``ml_predicted_expense > 0`` SANGAT TIDAK BOLEH dipakai sebagai bukti tunggal.
-- Pada baris tanpa prediksi ML kolom itu berisi ``current_expense``
-- (``project_month_end_expense`` mengembalikan realisasi apa adanya ketika
-- ``projected_7d_expense`` NULL), sehingga setiap baris yang pernah mencatat
-- pengeluaran akan salah ditandai 'stale' hanya karena pengeluarannya > 0.
--
-- ``model_status`` tidak dipakai sebagai bukti: nilainya bisa 'ML_DISABLED'
-- pada baris yang snapshot-nya masih utuh (ditimpa versi kode lama), dan bisa
-- 'OK' pada baris yang angkanya sudah tidak sinkron. Yang diuji adalah
-- keberadaan angka turunan model, bukan labelnya.
--
-- ``projected_7d_expense = 0`` tetap dihitung sebagai bukti: keluarannya
-- NOT NULL (model menjawab, nilainya nol), berbeda dari NULL yang berarti
-- model tidak menjawab sama sekali.
--
-- BATAS KEMAMPUAN (tidak dapat dibedakan dari data lama)
-- ------------------------------------------------------
-- Baris yang hanya pernah menerima prediksi berstatus ``INSUFFICIENT_HISTORY``
-- menyimpan ``projected_7d_expense``/``lower_bound``/``upper_bound``/``tolerance``
-- bernilai NULL semua, sehingga secara penyimpanan tidak dapat dibedakan dari
-- baris placeholder. Baris seperti itu diklasifikasikan 'never'. Ini pilihan
-- yang disengaja: 'never' ("tidak ada prediksi valid") lebih jujur daripada
-- 'stale' yang menyiratkan pernah ada proyeksi. Tidak ada bukti yang dikarang
-- untuk menutupi ambiguitas ini.

UPDATE budgets_predictions
SET    prediction_state = 'stale'
WHERE  prediction_state IS NULL
  AND  (
           projected_7d_expense IS NOT NULL
        OR lower_bound          IS NOT NULL
        OR upper_bound          IS NOT NULL
        OR tolerance            IS NOT NULL
       );

UPDATE budgets_predictions
SET    prediction_state = 'never'
WHERE  prediction_state IS NULL;

-- Basis tidak dapat direkonstruksi untuk baris lama: nilai realisasi/anggaran
-- saat itu tidak pernah dicatat. Dibiarkan NULL — itu memang arti NULL di sini
-- ("tidak diketahui"), bukan 0. Mengisinya dengan nilai sekarang akan
-- menciptakan bukti palsu bahwa prediksi dibuat dari kondisi hari ini.


-- ---------------------------------------------------------------------------
-- C. Kunci integritas: NOT NULL + CHECK constraint (idempoten)
-- ---------------------------------------------------------------------------
-- Dijalankan SETELAH backfill agar tidak ada nilai NULL yang tersisa.

ALTER TABLE budgets_predictions ALTER COLUMN prediction_state SET NOT NULL;

-- Tambahkan CHECK hanya bila belum ada. ``DO`` block dipakai karena
-- ``ADD CONSTRAINT`` tidak mengenal ``IF NOT EXISTS`` di PostgreSQL.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM   pg_constraint
        WHERE  conname  = 'ck_budgets_prediction_state'
          AND  conrelid = 'budgets_predictions'::regclass
    ) THEN
        ALTER TABLE budgets_predictions
            ADD CONSTRAINT ck_budgets_prediction_state
            CHECK (prediction_state IN ('never', 'fresh', 'stale'));
    END IF;
END
$$;

-- Jaga konsistensi dasar: state 'never' tidak boleh mengaku punya snapshot.
-- Baris 'never' dengan prediction_synced_at terisi berarti backfill atau kode
-- salah.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM   pg_constraint
        WHERE  conname  = 'ck_budgets_never_has_no_snapshot'
          AND  conrelid = 'budgets_predictions'::regclass
    ) THEN
        ALTER TABLE budgets_predictions
            ADD CONSTRAINT ck_budgets_never_has_no_snapshot
            CHECK (prediction_state <> 'never' OR prediction_synced_at IS NULL);
    END IF;
END
$$;


-- ---------------------------------------------------------------------------
-- D. VERIFIKASI — jalankan dan periksa hasilnya SEBELUM COMMIT
-- ---------------------------------------------------------------------------

-- D1. Distribusi state. Semua baris harus terisi; 'fresh' seharusnya 0
--     pada migrasi pertama karena tidak ada bukti kesegaran untuk data lama.
SELECT prediction_state, COUNT(*) AS jumlah
FROM   budgets_predictions
GROUP  BY prediction_state
ORDER  BY prediction_state;

-- D2. Tidak boleh ada state NULL (harus 0).
SELECT COUNT(*) AS state_null
FROM   budgets_predictions
WHERE  prediction_state IS NULL;

-- D3. Nilai di luar enum (harus 0).
SELECT COUNT(*) AS state_invalid
FROM   budgets_predictions
WHERE  prediction_state NOT IN ('never', 'fresh', 'stale');

-- D4. Bukti backfill konsisten. Kedua angka harus 0.
--     Kriteria bukti HARUS sama dengan bagian B: hanya kolom turunan model.
SELECT COUNT(*) AS stale_tapi_tanpa_bukti
FROM   budgets_predictions
WHERE  prediction_state = 'stale'
  AND  projected_7d_expense IS NULL
  AND  lower_bound          IS NULL
  AND  upper_bound          IS NULL
  AND  tolerance            IS NULL;

SELECT COUNT(*) AS never_tapi_punya_bukti
FROM   budgets_predictions
WHERE  prediction_state = 'never'
  AND  (
           projected_7d_expense IS NOT NULL
        OR lower_bound          IS NOT NULL
        OR upper_bound          IS NOT NULL
        OR tolerance            IS NOT NULL
       );

-- D5. Tidak boleh ada baris lama yang otomatis menjadi 'fresh'.
--     Harus 0 pada migrasi pertama (tidak ada bukti kesegaran untuk data lama).
--     'fresh' hanya sah bila basisnya tercatat lengkap.
SELECT COUNT(*) AS fresh_tanpa_basis
FROM   budgets_predictions
WHERE  prediction_state = 'fresh'
  AND  (prediction_basis_expense IS NULL
        OR prediction_basis_budget IS NULL
        OR prediction_synced_at    IS NULL);

-- D6. Kolom nominal lama TIDAK berubah. Jalankan query ini SEBELUM migrasi
--     (simpan hasilnya), lalu sesudahnya, dan bandingkan angkanya. Totalnya
--     harus identik: migrasi ini tidak boleh menyentuh satu pun kolom uang.
SELECT COUNT(*)                                     AS jumlah_baris,
       COALESCE(SUM(current_expense), 0)            AS total_current_expense,
       COALESCE(SUM(real_remaining_budget), 0)      AS total_real_remaining,
       COALESCE(SUM(ml_predicted_expense), 0)       AS total_ml_predicted,
       COALESCE(SUM(projected_end_balance), 0)      AS total_projected_balance,
       COALESCE(SUM(monthly_budget), 0)             AS total_monthly_budget,
       COALESCE(SUM(projected_7d_expense), 0)       AS total_projected_7d,
       COALESCE(SUM(lower_bound), 0)                AS total_lower_bound,
       COALESCE(SUM(upper_bound), 0)                AS total_upper_bound,
       COALESCE(SUM(tolerance), 0)                  AS total_tolerance
FROM   budgets_predictions;

-- D7. Struktur kolom sudah sesuai harapan.
SELECT column_name,
       data_type,
       character_maximum_length,
       is_nullable,
       column_default
FROM   information_schema.columns
WHERE  table_name = 'budgets_predictions'
  AND  column_name IN (
         'prediction_state',
         'prediction_basis_expense',
         'prediction_basis_budget',
         'prediction_synced_at'
       )
ORDER  BY column_name;

-- COMMIT dilakukan oleh ``psql -1`` setelah seluruh berkas selesai. Jangan
-- menambahkan ``COMMIT`` eksplisit di sini: dengan ``-1`` perintah itu menutup
-- transaksi lebih awal, sehingga sisa perintah berjalan di luar transaksi.
-- Bila dijalankan manual (tanpa ``-1``), periksa D1-D7 dahulu, baru:
--   COMMIT;


-- ---------------------------------------------------------------------------
-- E. ROLLBACK — hanya bila migrasi perlu dibatalkan
-- ---------------------------------------------------------------------------
-- Aman: kolom ini tidak direferensikan kolom lain, dan nilai lama tidak pernah
-- diubah oleh migrasi ini.
--
-- ALTER TABLE budgets_predictions DROP CONSTRAINT IF EXISTS ck_budgets_never_has_no_snapshot;
-- ALTER TABLE budgets_predictions DROP CONSTRAINT IF EXISTS ck_budgets_prediction_state;
-- ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS prediction_synced_at;
-- ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS prediction_basis_budget;
-- ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS prediction_basis_expense;
-- ALTER TABLE budgets_predictions DROP COLUMN IF EXISTS prediction_state;
--
-- Catatan: setelah rollback, model SQLAlchemy masih mendefinisikan keempat
-- kolom tersebut, sehingga aplikasi akan gagal dengan ``UndefinedColumn``
-- sampai migrasi dijalankan kembali. Rollback hanya untuk mengembalikan skema
-- ke kondisi sebelum Tahap 2, bukan untuk dijalankan berdampingan dengan kode
-- versi ini.


-- ---------------------------------------------------------------------------
-- Catatan SQLite (pengembangan lokal)
-- ---------------------------------------------------------------------------
-- Suite uji memakai SQLite sementara dan membuat tabel lewat
-- ``Base.metadata.create_all()``, sehingga tidak memerlukan migrasi ini.
-- Bila ada berkas DB SQLite lama yang ingin dipakai:
--
--   ALTER TABLE budgets_predictions ADD COLUMN prediction_state TEXT NOT NULL DEFAULT 'never';
--   ALTER TABLE budgets_predictions ADD COLUMN prediction_basis_expense NUMERIC;
--   ALTER TABLE budgets_predictions ADD COLUMN prediction_basis_budget NUMERIC;
--   ALTER TABLE budgets_predictions ADD COLUMN prediction_synced_at DATETIME;
--
-- SQLite menolak klausa ``IF NOT EXISTS`` pada ``ADD COLUMN`` versi lama dan
-- tidak dapat menambah CHECK constraint lewat ALTER TABLE, jadi validasi enum
-- hanya ditegakkan di PostgreSQL. Backfill (SQL bagian B) tetap perlu dijalankan
-- manual bila baris lama harus ditandai.
