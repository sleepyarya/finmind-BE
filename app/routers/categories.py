from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.category import Category
from app.models.transaction import Transaction
from app.models.user import User, UserRole
from app.schemas.category import CategoryCreate, CategoryOut, CategoryUpdate
from app.security import get_current_user_api, get_current_user_web
from app.templating import templates

router = APIRouter(tags=["Categories"])


def _to_category_out(cat: Category) -> CategoryOut:
    return CategoryOut(
        id=cat.id,
        nama=cat.nama,
        jenis=cat.jenis,
        ikon=cat.ikon,
        warna=cat.warna,
        user_id=cat.user_id,
        is_default=(cat.user_id is None),
        created_at=cat.created_at,
    )


def _categories_redirect_base(user: User, next_url: Optional[str] = None) -> str:
    if next_url in {"/categories", "/mahasiswa/categories"}:
        return next_url
    if user.role == UserRole.MAHASISWA.value:
        return "/mahasiswa/categories"
    return "/categories"


def _can_manage_category(user: User, cat: Category) -> bool:
    if user.role == UserRole.ADMIN.value:
        return True
    return cat.user_id is None or cat.user_id == user.id


@router.get("/categories", response_class=HTMLResponse)
@router.get("/mahasiswa/categories", response_class=HTMLResponse)
def categories_page(
    request: Request,
    msg: Optional[str] = Query(default=None),
    err: Optional[str] = Query(default=None),
    user: User = Depends(get_current_user_web),
    db: Session = Depends(get_db),
):
    if user.role == UserRole.ADMIN.value:
        categories = (
            db.query(Category)
            .filter(Category.user_id.is_(None))
            .order_by(Category.jenis.asc(), Category.nama.asc())
            .all()
        )
    else:
        categories = (
            db.query(Category)
            .filter((Category.user_id.is_(None)) | (Category.user_id == user.id))
            .order_by(Category.jenis.asc(), Category.user_id.asc(), Category.nama.asc())
            .all()
        )

    return templates.TemplateResponse(
        request=request,
        name="mahasiswa/categories.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "categories",
            "target_month": None,
            "current_path": request.url.path,
            "categories": categories,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.post("/categories")
@router.post("/mahasiswa/categories")
def web_create_category(
    nama: str = Form(...),
    jenis: Literal["pemasukan", "pengeluaran"] = Form(...),
    warna: str = Form("#10b981"),
    ikon: str = Form("tag"),
    next_url: Optional[str] = Form(default=None),
    user: User = Depends(get_current_user_web),
    db: Session = Depends(get_db),
):
    redirect_base = _categories_redirect_base(user, next_url)
    clean_name = nama.strip()
    if not clean_name:
        qs = urlencode({"err": "Nama kategori tidak boleh kosong."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    owner_id = None if user.role == UserRole.ADMIN.value else user.id
    exists = (
        db.query(Category)
        .filter(
            Category.nama.ilike(clean_name),
            Category.jenis == jenis,
            (Category.user_id.is_(None)) | (Category.user_id == owner_id),
        )
        .first()
    )
    if exists:
        qs = urlencode({"err": f"Kategori '{clean_name}' ({jenis}) sudah ada."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    cat = Category(
        nama=clean_name,
        jenis=jenis,
        warna=warna.strip() or "#10b981",
        ikon=ikon.strip() or "tag",
        user_id=owner_id,
    )
    db.add(cat)
    db.commit()

    qs = urlencode({"msg": f"Kategori '{clean_name}' berhasil ditambahkan."})
    return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)


@router.post("/categories/{category_id}/update")
@router.post("/mahasiswa/categories/{category_id}/update")
def web_update_category(
    category_id: int,
    nama: str = Form(...),
    jenis: Literal["pemasukan", "pengeluaran"] = Form(...),
    warna: str = Form("#10b981"),
    next_url: Optional[str] = Form(default=None),
    user: User = Depends(get_current_user_web),
    db: Session = Depends(get_db),
):
    redirect_base = _categories_redirect_base(user, next_url)
    cat = db.query(Category).filter(Category.id == category_id).first()
    if not cat:
        qs = urlencode({"err": "Kategori tidak ditemukan."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    if not _can_manage_category(user, cat):
        qs = urlencode({"err": "Anda tidak memiliki izin mengubah kategori ini."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    clean_name = nama.strip()
    if not clean_name:
        qs = urlencode({"err": "Nama kategori tidak boleh kosong."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    duplicate = (
        db.query(Category)
        .filter(
            Category.id != category_id,
            Category.nama.ilike(clean_name),
            Category.jenis == jenis,
            (Category.user_id.is_(None)) | (Category.user_id == user.id),
        )
        .first()
    )
    if duplicate:
        qs = urlencode({"err": f"Kategori '{clean_name}' ({jenis}) sudah ada."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    old_name = cat.nama
    cat.nama = clean_name
    cat.jenis = jenis
    cat.warna = warna.strip() or "#10b981"

    # Keep linked transactions' kategori label synchronized when renamed
    if old_name != clean_name:
        tx_query = db.query(Transaction).filter(Transaction.category_id == cat.id)
        if user.role != UserRole.ADMIN.value:
            tx_query = tx_query.filter(Transaction.user_id == user.id)
        tx_query.update({Transaction.kategori: clean_name}, synchronize_session=False)

    db.commit()
    qs = urlencode({"msg": f"Kategori '{clean_name}' berhasil diperbarui."})
    return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)


@router.post("/categories/{category_id}/delete")
@router.post("/mahasiswa/categories/{category_id}/delete")
def web_delete_category(
    category_id: int,
    next_url: Optional[str] = Form(default=None),
    user: User = Depends(get_current_user_web),
    db: Session = Depends(get_db),
):
    redirect_base = _categories_redirect_base(user, next_url)
    cat = db.query(Category).filter(Category.id == category_id).first()
    if not cat:
        qs = urlencode({"err": "Kategori tidak ditemukan."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    if not _can_manage_category(user, cat):
        qs = urlencode({"err": "Anda tidak memiliki izin menghapus kategori ini."})
        return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)

    cat_name = cat.nama
    db.delete(cat)
    db.commit()
    qs = urlencode({"msg": f"Kategori '{cat_name}' berhasil dihapus."})
    return RedirectResponse(url=f"{redirect_base}?{qs}", status_code=303)


@router.get("/api/categories", response_model=list[CategoryOut])
def api_list_categories(
    jenis: Optional[Literal["pemasukan", "pengeluaran"]] = Query(default=None),
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    query = db.query(Category).filter(
        (Category.user_id.is_(None)) | (Category.user_id == current_user.id)
    )
    if jenis:
        query = query.filter(Category.jenis == jenis)
    rows = query.order_by(Category.jenis.asc(), Category.nama.asc()).all()
    return [_to_category_out(r) for r in rows]


@router.post(
    "/api/categories",
    response_model=CategoryOut,
    status_code=status.HTTP_201_CREATED,
)
def api_create_category(
    payload: CategoryCreate,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    clean_name = payload.nama.strip()
    owner_id = None if current_user.role == UserRole.ADMIN.value else current_user.id

    exists = (
        db.query(Category)
        .filter(
            Category.nama.ilike(clean_name),
            Category.jenis == payload.jenis,
            (Category.user_id.is_(None)) | (Category.user_id == owner_id),
        )
        .first()
    )
    if exists:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Kategori '{clean_name}' ({payload.jenis}) sudah ada.",
        )

    cat = Category(
        nama=clean_name,
        jenis=payload.jenis,
        ikon=payload.ikon,
        warna=payload.warna,
        user_id=owner_id,
    )
    db.add(cat)
    db.commit()
    db.refresh(cat)
    return _to_category_out(cat)


@router.put("/api/categories/{category_id}", response_model=CategoryOut)
def api_update_category(
    category_id: int,
    payload: CategoryUpdate,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    cat = db.query(Category).filter(Category.id == category_id).first()
    if not cat:
        raise HTTPException(status_code=404, detail="Kategori tidak ditemukan.")

    if not _can_manage_category(current_user, cat):
        raise HTTPException(status_code=403, detail="Akses kategori ditolak.")

    old_name = cat.nama
    if payload.nama is not None:
        cat.nama = payload.nama.strip()
    if payload.jenis is not None:
        cat.jenis = payload.jenis
    if payload.ikon is not None:
        cat.ikon = payload.ikon
    if payload.warna is not None:
        cat.warna = payload.warna

    if payload.nama is not None and old_name != cat.nama:
        tx_query = db.query(Transaction).filter(Transaction.category_id == cat.id)
        if current_user.role != UserRole.ADMIN.value:
            tx_query = tx_query.filter(Transaction.user_id == current_user.id)
        tx_query.update({Transaction.kategori: cat.nama}, synchronize_session=False)

    db.commit()
    db.refresh(cat)
    return _to_category_out(cat)


@router.delete("/api/categories/{category_id}")
def api_delete_category(
    category_id: int,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    cat = db.query(Category).filter(Category.id == category_id).first()
    if not cat:
        raise HTTPException(status_code=404, detail="Kategori tidak ditemukan.")

    if not _can_manage_category(current_user, cat):
        raise HTTPException(status_code=403, detail="Akses kategori ditolak.")

    db.delete(cat)
    db.commit()
    return {"message": "Kategori berhasil dihapus.", "id": category_id}
