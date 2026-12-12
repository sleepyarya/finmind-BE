"""Read-only checks against the real ML artifact; no network/database/training."""
from pathlib import Path
import sys

ml_root = Path(__file__).resolve().parents[4] / "Perbaikan" / "findmind-ml"
sys.path.insert(0, str(ml_root))

import pandas as pd
from fastapi.testclient import TestClient
from api.main import app


def main():
    raw = pd.read_csv(ml_root / "data/raw/expenses_idr_synthetic.csv")
    student = raw["student"].iloc[0]
    first = pd.Timestamp(raw.loc[raw["student"] == student, "date"].min())
    as_of = first + pd.Timedelta(days=27)
    history = raw.loc[(raw["student"] == student) &
                      (pd.to_datetime(raw["date"]) <= as_of)].copy()
    history["student"] = "finmind:user:42"
    client = TestClient(app)
    response = client.post("/recommend", json={
        "student": "finmind:user:42", "as_of": as_of.strftime("%Y-%m-%d"),
        "method": "ml", "transactions": history.to_dict("records"),
    })
    assert response.status_code == 200, response.text
    result = response.json()["recommendations"][0]
    assert result["student"] == "finmind:user:42"
    assert result["status"] == "OK", result
    assert result["history_days"] == 28
    assert result["predicted_total_expense_7d"] >= 0
    print("PASS internal user ID, explicit categories and 28 calendar days with real artifact")
    one_day = history.head(1).to_dict("records") * 28
    one_day_result = client.post("/recommend", json={
        "student": "finmind:user:42", "as_of": one_day[0]["date"],
        "method": "ml", "transactions": one_day,
    }).json()["recommendations"][0]
    assert one_day_result["status"] == "INSUFFICIENT_HISTORY"
    assert one_day_result["history_days"] == 1
    assert one_day_result["predicted_total_expense_7d"] is None
    print("PASS 28 transactions on one date remain insufficient history")


if __name__ == "__main__":
    main()
