-- ============================================================================
-- FinMind BE — Migrasi 002: Login Memakai Email
-- Tabel : users
-- DBMS  : PostgreSQL (produksi). Lihat catatan SQLite di bagian akhir.
-- ============================================================================
--
-- Latar belakang: pendaftaran akun sudah meminta **email**, tetapi login masih
-- memakai NIM/username. Akibatnya pengguna mendaftar dengan email lalu tidak
-- bisa masuk dengan data yang baru saja ia isi.
--
-- Migrasi ini:
--   1. menambahkan kolom ``email`` (unik, case-insensitive),
--   2. membuat ``nim`` boleh NULL karena NIM hanyalah identitas akademik,
--   3. mengisi email untuk baris lama yang belum punya.
--
-- Yang TIDAK diubah:
--   * ``password`` (hash bcrypt) tetap apa adanya — tidak ada password yang
--     direset oleh migrasi ini;
--   * transaksi, kategori, dan anggaran tidak disentuh.
--
-- Aman dijalankan berulang (idempoten).
--
--   psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -1 -f migrations/002_add_user_email.sql
--
-- ============================================================================


-- ---------------------------------------------------------------------------
-- A. Tambahkan kolom (idempoten)
-- ---------------------------------------------------------------------------
-- Nullable dulu supaya baris lama tidak melanggar NOT NULL saat ditambahkan.
-- ``nim`` juga dibuat nullable: admin tidak punya NIM, dan kolom ini tidak
-- lagi dipakai untuk login.

ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(160);
ALTER TABLE users ALTER COLUMN nim DROP NOT NULL;


-- ---------------------------------------------------------------------------
-- B. Isi email baris lama
-- ---------------------------------------------------------------------------
-- Baris lama belum punya email. Nilainya diturunkan dari NIM agar setiap
-- pengguna langsung punya kredensial yang dapat dipakai, dan diberi domain
-- ``finmind.app`` supaya tidak menyerupai alamat sungguhan milik orang lain.
-- Email hasil backfill WAJIB diganti pengguna/admin bila alamat sebenarnya
-- berbeda; migrasi tidak mengarang alamat pribadi.

UPDATE users
   SET email = lower(
         regexp_replace(coalesce(nim, 'user-' || id::text), '[^A-Za-z0-9]+', '', 'g')
       ) || '@finmind.app'
 WHERE email IS NULL OR btrim(email) = '';

-- Huruf kecil + tanpa spasi tepi, sama seperti normalisasi di aplikasi.
UPDATE users
   SET email = lower(btrim(email))
 WHERE email <> lower(btrim(email));


-- ---------------------------------------------------------------------------
-- C. Constraint
-- ---------------------------------------------------------------------------
-- Unik tanpa memandang besar-kecil huruf: ``Budi@Mail.com`` dan
-- ``budi@mail.com`` adalah akun yang sama.

CREATE UNIQUE INDEX IF NOT EXISTS uq_users_email_lower ON users (lower(email));
ALTER TABLE users ALTER COLUMN email SET NOT NULL;

-- ``nim`` tetap unik bila terisi, tetapi beberapa akun boleh tanpa NIM.
-- Unique index bawaan kolom tidak menghalangi banyak NULL di PostgreSQL,
-- jadi tidak ada perubahan tambahan yang diperlukan untuk nim.


-- ---------------------------------------------------------------------------
-- D. Verifikasi (periksa sebelum COMMIT)
-- ---------------------------------------------------------------------------
-- Semua baris harus punya email, tepat satu akun admin, dan tidak ada email
-- ganda tanpa memandang huruf besar/kecil.

SELECT count(*) AS total_users,
       count(email) AS with_email,
       count(*) FILTER (WHERE role = 'admin') AS admins
  FROM users;

SELECT lower(email) AS email, count(*)
  FROM users
 GROUP BY lower(email)
HAVING count(*) > 1;


-- ---------------------------------------------------------------------------
-- E. Rollback (bila diperlukan)
-- ---------------------------------------------------------------------------
-- DROP INDEX IF EXISTS uq_users_email_lower;
-- ALTER TABLE users ALTER COLUMN email DROP NOT NULL;
-- ALTER TABLE users DROP COLUMN IF EXISTS email;
-- ALTER TABLE users ALTER COLUMN nim SET NOT NULL;  -- hanya bila setiap baris punya NIM
--
-- Catatan SQLite (database uji): ``ALTER COLUMN`` tidak didukung. Untuk uji
-- lokal, skema dibuat ulang oleh ``Base.metadata.create_all()`` sehingga
-- tidak perlu menjalankan berkas ini.
