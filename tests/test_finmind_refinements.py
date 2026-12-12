"""Financial and API regressions against isolated, disposable SQLite only."""
import os
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.models
from app.database import Base, get_db
from app.main import app
from app.models.budget_prediction import BudgetPrediction
from app.models.transaction import Transaction
from app.models.user import User
from app.security import create_access_token
from app.services import finance_sync as fs, ml_client
from app.services.ml_adapter import build_ml_payload, MLInputError
from app.services.spending_pattern import build_spending_pattern


@pytest.fixture()
def context(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False)()
    users = [User(email=f"user{i}@finmind.test", nim=None, nama=f"User {i}",
                  role="mahasiswa", password_hash="test-only") for i in range(2)]
    session.add_all(users)
    session.commit()
    app.dependency_overrides[get_db] = lambda: session
    monkeypatch.setattr(fs.settings, "ML_SERVICE_ENABLED", True)
    today = date.today()
    def recommend(**payload):
        student = payload["student"]
        return ml_client._parse_response({
            "schema_version": "1.0.0", "model": {"name": "Random Forest Regressor"},
            "rules": {"version": "1.0.0", "recent_window_days": 28},
            "recommendations": [{"student": student, "status": "OK",
                "as_of": today.isoformat(), "horizon_days": 7, "method": "ml",
                "model_name": "Random Forest Regressor", "predicted_total_expense_7d": 700000,
                "lower_bound": 600000, "upper_bound": 800000, "history_days": 40,
                "usage_warning": "Prototipe dari data sintetis."}],
        }, "recommendations")
    infer = Mock(side_effect=recommend)
    monkeypatch.setattr(ml_client, "recommend", infer)
    headers = [{"Authorization": "Bearer " + create_access_token(u.email, u.role, u.id)} for u in users]
    client = TestClient(app)
    yield SimpleNamespace(db=session, engine=engine, users=users, headers=headers,
                          client=client, infer=infer, month=today.strftime("%Y-%m"))
    app.dependency_overrides.clear()
    session.close()
    engine.dispose()


def expense(ctx, user=None, when=None, amount=100000, category="Makanan & Minuman"):
    user = user or ctx.users[0]
    row = Transaction(user_id=user.id, kategori=category, nominal=amount,
                      tanggal=when or date.today(), jenis="pengeluaran")
    ctx.db.add(row)
    ctx.db.commit()
    return row


@pytest.mark.parametrize("days,expected", [(0,1000000), (1,1100000), (6,1600000),
    (7,1700000), (20,3000000), (30,4000000)])
def test_projection_covers_all_remaining_days(days, expected):
    end = date(2026, 12, 31)
    assert fs.project_month_end_expense(1000000, 700000, end-timedelta(days=days), end) == expected


@pytest.mark.parametrize("end,reference,expected", [
    (date(2028,2,29), date(2028,2,28),1100000),
    (date(2027,2,28), date(2027,2,21),1700000),
    (date(2026,12,31), date(2027,1,1),1000000),
])
def test_projection_month_and_leap_boundaries(end, reference, expected):
    assert fs.project_month_end_expense(1000000,700000,reference,end) == expected


def test_missing_snapshot_get_has_no_inference_or_write(context):
    writes = []
    def capture(conn, cursor, statement, parameters, ctx, many):
        if statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
            writes.append(statement)
    event.listen(context.engine, "before_cursor_execute", capture)
    response = context.client.get(f"/api/ml/predictions/{context.month}", headers=context.headers[0])
    assert response.status_code == 200
    assert response.json()["model_status"] == "NOT_GENERATED"
    assert response.json()["prediction_state"] == "never"
    assert response.json()["projected_7d_expense"] is None
    assert context.db.query(BudgetPrediction).count() == 0
    assert not writes
    context.infer.assert_not_called()


def test_post_generates_get_preserves_and_duplicate_post_reuses_snapshot(context):
    expense(context, when=date.today()-timedelta(days=39))
    expense(context)
    endpoint = f"/api/ml/predict?target_month={context.month}"
    post = context.client.post(endpoint, headers=context.headers[0])
    assert post.status_code == 200, post.text
    body = post.json()
    assert body["model_status"] == "OK"
    assert body["prediction_state"] == "fresh"
    assert body["projected_7d_expense"] == 700000
    assert body["projected_end_balance"] == body["monthly_budget"]-body["ml_predicted_expense"]
    assert context.infer.call_args.kwargs["student"] == f"finmind:user:{context.users[0].id}"
    context.infer.assert_called_once()
    for _ in range(2):
        read = context.client.get(f"/api/ml/predictions/{context.month}", headers=context.headers[0])
        assert read.json()["algorithm"] == "Random Forest Regressor"
        assert read.json()["prediction_synced_at"] == body["prediction_synced_at"]
    context.client.post(endpoint, headers=context.headers[0])
    context.infer.assert_called_once()
    dashboard = context.client.get("/api/dashboard/summary", headers=context.headers[0])
    assert dashboard.status_code == 200, dashboard.text
    assert dashboard.json()["projected_end_balance"] == body["projected_end_balance"]
    context.infer.assert_called_once()


def test_snapshot_auth_and_user_isolation(context):
    assert context.client.get(f"/api/ml/predictions/{context.month}").status_code == 401
    expense(context)
    context.client.post("/api/ml/predict", headers=context.headers[0])
    other = context.client.get(f"/api/ml/predictions/{context.month}", headers=context.headers[1]).json()
    assert other["current_expense"] == 0
    assert other["prediction_state"] == "never"


def test_only_current_month_can_generate(context):
    for month in ["2020-01", "2099-01"]:
        response = context.client.post(f"/api/ml/predict?target_month={month}", headers=context.headers[0])
        assert response.status_code == 409
    context.infer.assert_not_called()
    assert context.db.query(BudgetPrediction).count() == 0


def test_transaction_write_marks_snapshot_stale_and_get_cannot_refresh_it(context):
    tx = expense(context)
    context.client.post("/api/ml/predict", headers=context.headers[0])
    changed = context.client.put(f"/api/transactions/{tx.id}", headers=context.headers[0], json={"nominal":200000})
    assert changed.status_code == 200, changed.text
    read = context.client.get(f"/api/ml/predictions/{context.month}", headers=context.headers[0]).json()
    assert read["prediction_state"] == "stale"
    assert read["current_expense"] == 200000
    assert read["projected_7d_expense"] == 700000
    context.infer.assert_called_once()


def test_income_and_future_rows_do_not_enter_ml_payload():
    user = SimpleNamespace(id=41,nim=None)
    def row(day, kind="pengeluaran", category="Food"):
        return SimpleNamespace(user=user, tanggal=day, nominal=10000, kategori=category, jenis=kind)
    today = date(2026,12,11)
    rows = [row(today-timedelta(days=27)), row(today), row(today,"pemasukan"), row(today+timedelta(days=1))]
    bundle = build_ml_payload(user, rows, as_of=today)
    assert bundle.student == "finmind:user:41"
    assert bundle.audit.history_days_available == 28
    assert bundle.audit.transaction_count == 2
    assert bundle.audit.payload_total == 20000
    assert bundle.audit.amounts_match
    assert build_ml_payload(user,[row(today)]*28,as_of=today).audit.history_days_available == 1
    with pytest.raises(MLInputError):
        build_ml_payload(user,[row(today,category="Kategori custom")],as_of=today)


def test_equivalent_periods_clamp_shorter_previous_month(context):
    expense(context, when=date(2026,2,20), amount=100000)
    expense(context, when=date(2026,2,28), amount=300000)
    expense(context, when=date(2026,3,20), amount=150000)
    expense(context, when=date(2026,3,31), amount=900000)
    result = build_spending_pattern(context.db,context.users[0].id,"2026-03",today=date(2026,3,20))
    assert result["summary"]["total_expense"] == 150000
    assert result["momentum"]["previous_total"] == 100000
    assert result["momentum"]["change_percent"] == 50
    assert result["momentum"]["previous_period_end"] == "2026-02-20"
    result = build_spending_pattern(context.db,context.users[0].id,"2026-03",today=date(2026,3,30))
    assert result["momentum"]["previous_period_end"] == "2026-02-28"
    assert result["momentum"]["current_period_end"] == "2026-03-28"


def test_unknown_category_is_explicit_and_actual_analysis_remains_available(context):
    expense(context, category="Lainnya")
    generated = context.client.post("/api/ml/predict",headers=context.headers[0]).json()
    assert generated["model_status"] == "ML_INVALID_INPUT"
    assert generated["projected_7d_expense"] is None
    context.infer.assert_not_called()
    analysis = context.client.get("/api/analysis/spending-pattern",headers=context.headers[0]).json()
    assert analysis["summary"]["total_expense"] == 100000


def test_history_edit_invalidates_current_snapshot_without_changing_current_total(context):
    previous_date = date.today().replace(day=1) - timedelta(days=1)
    old = expense(context, when=previous_date)
    expense(context)
    context.client.post("/api/ml/predict", headers=context.headers[0])
    response = context.client.put(f"/api/transactions/{old.id}", headers=context.headers[0],
                                  json={"nominal": 250000})
    assert response.status_code == 200
    snapshot = context.client.get(f"/api/ml/predictions/{context.month}",
                                   headers=context.headers[0]).json()
    assert snapshot["prediction_state"] == "stale"
    assert snapshot["current_expense"] == 100000
    context.infer.assert_called_once()


def test_failed_refresh_preserves_last_snapshot_and_reports_unavailable(context):
    tx = expense(context)
    before = context.client.post("/api/ml/predict", headers=context.headers[0]).json()
    context.client.put(f"/api/transactions/{tx.id}", headers=context.headers[0], json={"nominal": 200000})
    context.infer.side_effect = ml_client.MLServiceUnavailable("Layanan tidak tersedia")
    response = context.client.post("/api/ml/predict", headers=context.headers[0]).json()
    assert response["model_status"] == "ML_UNAVAILABLE"
    assert response["projected_7d_expense"] is None
    stored = context.db.query(BudgetPrediction).filter_by(user_id=context.users[0].id).one()
    assert float(stored.projected_7d_expense) == before["projected_7d_expense"]
    assert float(stored.ml_predicted_expense) == before["ml_predicted_expense"]
    assert stored.prediction_state == "stale"


@pytest.mark.parametrize("value", [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_response_values_are_not_prediction_numbers(value):
    assert ml_client._as_float(value) is None
