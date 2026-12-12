import logging
from sqlalchemy.orm import Session

from app.database import Base, SessionLocal, engine
from app.models.category import Category
from app.models.transaction import TransactionType
from app.models.user import User, UserRole
from app.security import hash_password

logger = logging.getLogger("finmind.seeder")

DEFAULT_USERS = [
    {
        "nim": "244107020195",
        "email": "arya.ramadhan@finmind.app",
        "password": "FinMind123",
        "nama": "Arya Ramadhan",
        "role": UserRole.MAHASISWA.value,
    },
    {
        "nim": "admin",
        "email": "admin@finmind.app",
        "password": "Admin123",
        "nama": "Administrator FinMind",
        "role": UserRole.ADMIN.value,
    },
]

DEFAULT_CATEGORIES = [
    # Pengeluaran
    {
        "nama": "Makanan & Minuman",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "utensils",
        "warna": "#f59e0b",
    },
    {
        "nama": "Kos & Utilitas",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "home",
        "warna": "#6366f1",
    },
    {
        "nama": "Transportasi",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "car",
        "warna": "#06b6d4",
    },
    {
        "nama": "Akademik & Buku",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "book",
        "warna": "#8b5cf6",
    },
    {
        "nama": "Hiburan & Gaya Hidup",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "sparkles",
        "warna": "#ec4899",
    },
    {
        "nama": "Kesehatan",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "heart",
        "warna": "#14b8a6",
    },
    {
        "nama": "Lainnya",
        "jenis": TransactionType.PENGELUARAN.value,
        "ikon": "tag",
        "warna": "#64748b",
    },
    # Pemasukan
    {
        "nama": "Uang Saku / Kiriman",
        "jenis": TransactionType.PEMASUKAN.value,
        "ikon": "wallet",
        "warna": "#10b981",
    },
    {
        "nama": "Beasiswa",
        "jenis": TransactionType.PEMASUKAN.value,
        "ikon": "award",
        "warna": "#22c55e",
    },
    {
        "nama": "Freelance / Part-time",
        "jenis": TransactionType.PEMASUKAN.value,
        "ikon": "briefcase",
        "warna": "#3b82f6",
    },
    {
        "nama": "Lainnya",
        "jenis": TransactionType.PEMASUKAN.value,
        "ikon": "plus-circle",
        "warna": "#64748b",
    },
]


def seed_initial_data(db: Session) -> dict[str, int]:
    """
    Seed default users (only when users table is empty) and default global categories
    (when categories table is empty).
    """
    created_users = 0
    created_categories = 0

    if db.query(User).count() == 0:
        for item in DEFAULT_USERS:
            user = User(
                nim=item["nim"],
                email=item["email"],
                password_hash=hash_password(item["password"]),
                nama=item["nama"],
                role=item["role"],
            )
            db.add(user)
            created_users += 1
        db.commit()
        logger.info("Seeder: %d akun default berhasil dibuat.", created_users)
    else:
        logger.info("Seeder: tabel users sudah berisi data, skip seeding akun.")

    if db.query(Category).filter(Category.user_id.is_(None)).count() == 0:
        for cat in DEFAULT_CATEGORIES:
            db.add(
                Category(
                    nama=cat["nama"],
                    jenis=cat["jenis"],
                    ikon=cat["ikon"],
                    warna=cat["warna"],
                    user_id=None,
                )
            )
            created_categories += 1
        db.commit()
        logger.info("Seeder: %d kategori default berhasil dibuat.", created_categories)

    return {
        "created_users": created_users,
        "created_categories": created_categories,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        result = seed_initial_data(db)
        print(
            f"FinMind Seeder selesai -> Users dibuat: {result['created_users']}, "
            f"Kategori dibuat: {result['created_categories']}"
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()

