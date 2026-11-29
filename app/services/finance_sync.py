import re
from datetime import date
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.ml.expense_forecaster import (
    ForecastOutput,
    parse_month_bounds,
    run_expense_forecast,
)
from app.models.budget_prediction import BudgetPrediction, RiskStatus
from app.models.category import Category
from app.models.transaction import Transaction, TransactionType

MONTH_REGEX = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def get_default_month() -> str:
    """Return current year-month formatted as YYYY-MM."""
    return date.today().strftime("%Y-%m")


def validate_target_month(target_month: Optional[str]) -> str:
    """Validate YYYY-MM format or default to current month."""
    if not target_month:
        return get_default_month()
    cleaned = target_month.strip()
    if not MONTH_REGEX.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Format target_month harus YYYY-MM (contoh: 2026-11).",
        )
    return cleaned


def compute_risk_status(
    monthly_budget: float,
    current_expense: float,
    ml_predicted_expense: float,
) -> str:
    """
    Determine financial risk status:
    - 'overbudget': actual or ML-predicted expense exceeds monthly_budget
    - 'warning': actual or ML-predicted expense >= 80% of monthly_budget (or expense > 0 with 0 budget)
    - 'safe': within safe budget range
    """
    if monthly_budget <= 0:
        if current_expense > 0:
            return RiskStatus.WARNING.value
        return RiskStatus.SAFE.value

    if current_expense > monthly_budget or ml_predicted_expense > monthly_budget:
        return RiskStatus.OVERBUDGET.value

    if (
        current_expense >= 0.80 * monthly_budget
        or ml_predicted_expense >= 0.80 * monthly_budget
    ):
        return RiskStatus.WARNING.value

    return RiskStatus.SAFE.value


def resolve_effective_income(
    raw_income: float, monthly_budget: float
) -> tuple[float, str]:
    """
    Resolve primary fund source for a month:
    use actual income transactions if > 0, otherwise fall back to monthly_budget.
    """
    if raw_income > 0:
        return round(float(raw_income), 2), "transaksi"
    if monthly_budget > 0:
        return round(float(monthly_budget), 2), "anggaran"
    return 0.0, "kosong"


def sync_budget_and_prediction(
    db: Session,
    user_id: int,
    target_month: str,
    monthly_budget_override: Optional[float] = None,
) -> tuple[BudgetPrediction, ForecastOutput, float]:
    """
    Synchronize actual realisasi transaksi, ML prediction (Random Forest & K-Means),
    and budget metrics into the budgets_predictions table.
    """
    target_month = validate_target_month(target_month)
    first_day, last_day, _ = parse_month_bounds(target_month)

    budget_row = (
        db.query(BudgetPrediction)
        .filter(
            BudgetPrediction.user_id == user_id,
            BudgetPrediction.periode_bulan == target_month,
        )
        .first()
    )

    if monthly_budget_override is not None:
        monthly_budget = round(float(monthly_budget_override), 2)
    elif budget_row is not None:
        monthly_budget = round(float(budget_row.monthly_budget or 0), 2)
    else:
        monthly_budget = 0.0

    # Query actual total income for target_month
    income_sum = (
        db.query(func.coalesce(func.sum(Transaction.nominal), 0))
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PEMASUKAN.value,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .scalar()
    )
    total_income = round(float(income_sum or 0), 2)

    # Query user's historical expense transactions for ML training & target_month actuals
    expense_rows = (
        db.query(Transaction)
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PENGELUARAN.value,
        )
        .order_by(Transaction.tanggal.asc(), Transaction.id.asc())
        .all()
    )

    expense_records = [
        {
            "tanggal": tx.tanggal,
            "kategori": tx.kategori,
            "nominal": float(tx.nominal),
        }
        for tx in expense_rows
    ]

    # Collect known expense categories visible to user
    known_cats = [
        row[0]
        for row in db.query(Category.nama)
        .filter(
            Category.jenis == TransactionType.PENGELUARAN.value,
            (Category.user_id.is_(None)) | (Category.user_id == user_id),
        )
        .all()
    ]

    forecast = run_expense_forecast(
        expense_records=expense_records,
        target_month=target_month,
        monthly_budget=monthly_budget,
        known_categories=known_cats,
    )

    real_remaining_budget = round(monthly_budget - forecast.current_expense, 2)
    projected_end_balance = round(monthly_budget - forecast.ml_predicted_expense, 2)
    risk_status = compute_risk_status(
        monthly_budget=monthly_budget,
        current_expense=forecast.current_expense,
        ml_predicted_expense=forecast.ml_predicted_expense,
    )

    category_payload: dict[str, Any] = {
        "by_category": forecast.category_predictions_map,
        "breakdown": forecast.category_predictions,
        "cluster_analysis": forecast.cluster_analysis,
        "model_mode": forecast.model_mode,
    }

    if budget_row is None:
        budget_row = BudgetPrediction(
            user_id=user_id,
            periode_bulan=target_month,
            monthly_budget=monthly_budget,
            current_expense=forecast.current_expense,
            ml_predicted_expense=forecast.ml_predicted_expense,
            category_predictions=category_payload,
            real_remaining_budget=real_remaining_budget,
            projected_end_balance=projected_end_balance,
            risk_status=risk_status,
            spending_cluster=forecast.cluster_analysis["cluster_label"],
            ml_confidence=forecast.ml_confidence,
        )
        db.add(budget_row)
    else:
        budget_row.monthly_budget = monthly_budget
        budget_row.current_expense = forecast.current_expense
        budget_row.ml_predicted_expense = forecast.ml_predicted_expense
        budget_row.category_predictions = category_payload
        budget_row.real_remaining_budget = real_remaining_budget
        budget_row.projected_end_balance = projected_end_balance
        budget_row.risk_status = risk_status
        budget_row.spending_cluster = forecast.cluster_analysis["cluster_label"]
        budget_row.ml_confidence = forecast.ml_confidence

    db.commit()
    db.refresh(budget_row)

    return budget_row, forecast, total_income


def build_dashboard_summary(
    db: Session,
    user_id: int,
    target_month: str,
) -> dict[str, Any]:
    """Assemble synchronized dashboard summary combining actuals and ML projections."""
    target_month = validate_target_month(target_month)
    first_day, last_day, _ = parse_month_bounds(target_month)

    budget_row, forecast, total_income = sync_budget_and_prediction(
        db=db,
        user_id=user_id,
        target_month=target_month,
    )

    recent_transactions = (
        db.query(Transaction)
        .filter(
            Transaction.user_id == user_id,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .order_by(Transaction.tanggal.desc(), Transaction.id.desc())
        .limit(8)
        .all()
    )

    monthly_budget = round(float(budget_row.monthly_budget or 0), 2)
    current_expense = round(float(budget_row.current_expense or 0), 2)
    ml_predicted = round(float(budget_row.ml_predicted_expense or 0), 2)

    # Fallback: use monthly_budget as primary fund source if no separate income transactions exist
    effective_income, income_source = resolve_effective_income(
        total_income, monthly_budget
    )

    actual_pct = (
        round((current_expense / monthly_budget) * 100.0, 1)
        if monthly_budget > 0
        else 0.0
    )
    projected_pct = (
        round((ml_predicted / monthly_budget) * 100.0, 1)
        if monthly_budget > 0
        else 0.0
    )

    return {
        "target_month": target_month,
        "total_income": effective_income,
        "raw_transaction_income": total_income,
        "income_source": income_source,
        "current_expense": current_expense,
        "net_cashflow": round(effective_income - current_expense, 2),
        "monthly_budget": monthly_budget,
        "real_remaining_budget": round(float(budget_row.real_remaining_budget or 0), 2),
        "ml_predicted_expense": ml_predicted,
        "projected_end_balance": round(float(budget_row.projected_end_balance or 0), 2),
        "actual_utilization_pct": actual_pct,
        "projected_utilization_pct": projected_pct,
        "risk_status": budget_row.risk_status,
        "spending_cluster": budget_row.spending_cluster
        or forecast.cluster_analysis["cluster_label"],
        "ml_confidence": float(budget_row.ml_confidence or forecast.ml_confidence),
        "ml_mode": forecast.model_mode,
        "training_samples": forecast.training_samples,
        "category_breakdown": forecast.category_predictions,
        "daily_trend": forecast.daily_trend,
        "cluster_analysis": forecast.cluster_analysis,
        "recent_transactions": recent_transactions,
    }

