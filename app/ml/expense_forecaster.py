import calendar
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

DEFAULT_CATEGORY_SHARES: dict[str, float] = {
    "Makanan & Minuman": 0.38,
    "Kos & Utilitas": 0.27,
    "Transportasi": 0.13,
    "Akademik & Buku": 0.09,
    "Hiburan & Gaya Hidup": 0.08,
    "Kesehatan": 0.03,
    "Lainnya": 0.02,
}

DISCRETIONARY_CATEGORIES = {
    "Hiburan & Gaya Hidup",
    "Makanan & Minuman",
    "Belanja",
    "Lainnya",
}

LUMP_SUM_CATEGORIES = {
    "Kos & Utilitas",
}

# Reference student behavioral profiles for stable K-Means clustering
# Columns: [budget_utilization_ratio, weekend_spend_ratio, discretionary_ratio, tx_frequency_per_week]
REFERENCE_CLUSTER_PROFILES = np.array(
    [
        # Hemat & Terkontrol
        [0.52, 0.18, 0.28, 3.0],
        [0.58, 0.20, 0.30, 3.5],
        [0.62, 0.22, 0.32, 4.0],
        [0.48, 0.15, 0.25, 2.5],
        [0.65, 0.24, 0.35, 4.2],
        [0.55, 0.19, 0.29, 3.2],
        # Seimbang / Moderat
        [0.76, 0.30, 0.46, 5.5],
        [0.80, 0.32, 0.48, 6.0],
        [0.83, 0.28, 0.50, 6.5],
        [0.74, 0.34, 0.45, 5.0],
        [0.85, 0.31, 0.52, 6.8],
        [0.78, 0.29, 0.47, 5.8],
        # Konsumtif / Risiko Tinggi
        [1.05, 0.48, 0.68, 9.5],
        [1.15, 0.52, 0.72, 11.0],
        [1.25, 0.55, 0.75, 12.5],
        [0.98, 0.45, 0.65, 9.0],
        [1.10, 0.50, 0.70, 10.5],
        [1.32, 0.58, 0.78, 13.0],
    ],
    dtype=float,
)


@dataclass
class ForecastOutput:
    periode_bulan: str
    model_mode: str
    training_samples: int
    ml_confidence: float
    current_expense: float
    ml_predicted_expense: float
    category_predictions: list[dict[str, Any]]
    category_predictions_map: dict[str, float]
    daily_trend: list[dict[str, Any]]
    cluster_analysis: dict[str, Any]


def parse_month_bounds(periode_bulan: str) -> tuple[date, date, int]:
    """Return (first_day, last_day, days_in_month) for 'YYYY-MM'."""
    year_str, month_str = periode_bulan.split("-")
    year = int(year_str)
    month = int(month_str)
    days_in_month = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, days_in_month), days_in_month


def _build_prior_training_rows(
    categories: list[str],
    anchor_monthly_total: float,
    year: int,
    month: int,
    days_in_month: int,
) -> pd.DataFrame:
    """Create calibrated synthetic student daily spending priors for cold-start stability."""
    cat_shares = {}
    for cat in categories:
        cat_shares[cat] = DEFAULT_CATEGORY_SHARES.get(cat, 0.08)
    total_share = sum(cat_shares.values()) or 1.0
    cat_shares = {k: v / total_share for k, v in cat_shares.items()}

    rows: list[dict[str, Any]] = []
    for cat_idx, cat in enumerate(categories):
        cat_monthly = anchor_monthly_total * cat_shares[cat]
        is_lump = cat in LUMP_SUM_CATEGORIES

        for day in range(1, days_in_month + 1):
            d = date(year, month, day)
            dow = d.weekday()
            is_weekend = 1 if dow >= 5 else 0

            if is_lump:
                # Rent & utility typically occur at start of month (days 1-4)
                daily_val = (cat_monthly / 4.0) if day <= 4 else (cat_monthly * 0.005)
            else:
                base_daily = cat_monthly / days_in_month
                weekend_mult = 1.22 if is_weekend else 0.92
                # Slight mid-month / post-allowance curve
                payday_mult = 1.10 if day <= 10 else 0.95
                daily_val = base_daily * weekend_mult * payday_mult

            rows.append(
                {
                    "day_of_month": day,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "month_num": month,
                    "cat_idx": cat_idx,
                    "daily_spend": float(max(0.0, daily_val)),
                    "weight": 1.0,
                }
            )

    return pd.DataFrame(rows)


def _compute_kmeans_cluster(
    df_all_expenses: pd.DataFrame,
    df_target_expenses: pd.DataFrame,
    target_month: str,
    predicted_total: float,
    monthly_budget: float,
    days_in_month: int,
) -> dict[str, Any]:
    """Segment user's spending behavior using KMeans(n_clusters=3) + StandardScaler."""
    effective_budget = monthly_budget if monthly_budget > 0 else max(predicted_total, 1_800_000.0)
    utilization_ratio = float(min(predicted_total / effective_budget, 2.5))

    active_df = df_target_expenses if not df_target_expenses.empty else df_all_expenses

    if active_df.empty:
        weekend_ratio = 0.25
        discretionary_ratio = 0.45
        tx_freq_per_week = 3.5
    else:
        total_amt = float(active_df["nominal"].sum()) or 1.0
        weekend_amt = float(active_df[active_df["is_weekend"] == 1]["nominal"].sum())
        weekend_ratio = float(min(max(weekend_amt / total_amt, 0.0), 1.0))

        disc_amt = float(
            active_df[active_df["kategori"].isin(DISCRETIONARY_CATEGORIES)]["nominal"].sum()
        )
        discretionary_ratio = float(min(max(disc_amt / total_amt, 0.0), 1.0))

        # Estimate weekly transaction frequency
        if not df_target_expenses.empty:
            today = date.today()
            t_first, _, _ = parse_month_bounds(target_month)
            if target_month == today.strftime("%Y-%m"):
                elapsed_days = max(today.day, 1)
            else:
                elapsed_days = days_in_month
            tx_freq_per_week = float(len(df_target_expenses) / max(elapsed_days / 7.0, 1.0))
        else:
            unique_months = max(df_all_expenses["periode_bulan"].nunique(), 1)
            tx_freq_per_week = float(len(df_all_expenses) / (unique_months * 4.3))

    user_vector = np.array(
        [[utilization_ratio, weekend_ratio, discretionary_ratio, min(tx_freq_per_week, 20.0)]],
        dtype=float,
    )

    # Augment reference profiles with user's historical monthly vectors if available
    hist_vectors: list[list[float]] = []
    if not df_all_expenses.empty:
        for ym, grp in df_all_expenses.groupby("periode_bulan"):
            if ym == target_month:
                continue
            grp_total = float(grp["nominal"].sum()) or 1.0
            grp_util = float(min(grp_total / effective_budget, 2.5))
            grp_wknd = float(grp[grp["is_weekend"] == 1]["nominal"].sum() / grp_total)
            grp_disc = float(
                grp[grp["kategori"].isin(DISCRETIONARY_CATEGORIES)]["nominal"].sum() / grp_total
            )
            grp_freq = float(min(len(grp) / 4.3, 20.0))
            hist_vectors.append([grp_util, grp_wknd, grp_disc, grp_freq])

    if hist_vectors:
        training_matrix = np.vstack([REFERENCE_CLUSTER_PROFILES, np.array(hist_vectors), user_vector])
    else:
        training_matrix = np.vstack([REFERENCE_CLUSTER_PROFILES, user_vector])

    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(training_matrix)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(scaled_matrix)

    # Rank cluster centroids deterministically by financial risk intensity
    centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
    risk_scores = (
        0.55 * centroids_orig[:, 0]
        + 0.25 * centroids_orig[:, 2]
        + 0.15 * centroids_orig[:, 1]
        + 0.05 * (centroids_orig[:, 3] / 10.0)
    )
    ordered_cluster_ids = np.argsort(risk_scores)

    cluster_meta = {
        int(ordered_cluster_ids[0]): {
            "rank_id": 0,
            "label": "Hemat & Terkontrol",
            "description": "Pola pengeluaran sangat disiplin dengan rasio kebutuhan konsumtif rendah dan kontrol anggaran terjaga.",
            "recommendation": "Pertahankan ritme pengeluaran ini. Pertimbangkan menyisihkan sisa anggaran akhir bulan ke tabungan darurat.",
        },
        int(ordered_cluster_ids[1]): {
            "rank_id": 1,
            "label": "Seimbang / Moderat",
            "description": "Pengeluaran berada pada pola mahasiswa moderat antara kebutuhan pokok dan gaya hidup.",
            "recommendation": "Pantau pos Makanan & Hiburan terutama di akhir pekan agar proyeksi akhir bulan tetap berada di bawah batas anggaran.",
        },
        int(ordered_cluster_ids[2]): {
            "rank_id": 2,
            "label": "Konsumtif / Risiko Tinggi",
            "description": "Intensitas transaksi dan porsi pengeluaran diskresioner tinggi sehingga berisiko melampaui anggaran bulanan.",
            "recommendation": "Kurangi pengeluaran non-esensial di sisa bulan berjalan dan tetapkan batas harian untuk menjaga saldo tetap aman.",
        },
    }

    user_scaled = scaler.transform(user_vector)
    predicted_raw_cluster = int(kmeans.predict(user_scaled)[0])
    chosen = cluster_meta[predicted_raw_cluster]

    return {
        "cluster_id": chosen["rank_id"],
        "cluster_label": chosen["label"],
        "description": chosen["description"],
        "recommendation": chosen["recommendation"],
        "weekend_spend_ratio": round(weekend_ratio, 4),
        "discretionary_ratio": round(discretionary_ratio, 4),
        "tx_frequency_per_week": round(tx_freq_per_week, 2),
        "budget_utilization_ratio": round(utilization_ratio, 4),
    }


def run_expense_forecast(
    expense_records: list[dict[str, Any]],
    target_month: str,
    monthly_budget: float = 0.0,
    known_categories: list[str] | None = None,
) -> ForecastOutput:
    """
    Train RandomForestRegressor + KMeans directly on user's expense history
    and produce synchronized end-of-month & per-category forecasts.
    """
    first_day, last_day, days_in_month = parse_month_bounds(target_month)
    year = first_day.year
    month = first_day.month
    today = date.today()
    current_ym = today.strftime("%Y-%m")

    # Build clean DataFrame from DB transactions (pengeluaran only)
    if expense_records:
        df = pd.DataFrame(expense_records)
        df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.date
        df["nominal"] = df["nominal"].astype(float)
        df["kategori"] = df["kategori"].fillna("Lainnya").astype(str)
        df["periode_bulan"] = df["tanggal"].apply(lambda d: d.strftime("%Y-%m"))
        df["day_of_month"] = df["tanggal"].apply(lambda d: d.day)
        df["day_of_week"] = df["tanggal"].apply(lambda d: d.weekday())
        df["is_weekend"] = df["day_of_week"].apply(lambda w: 1 if w >= 5 else 0)
        df["month_num"] = df["tanggal"].apply(lambda d: d.month)
    else:
        df = pd.DataFrame(
            columns=[
                "tanggal",
                "nominal",
                "kategori",
                "periode_bulan",
                "day_of_month",
                "day_of_week",
                "is_weekend",
                "month_num",
            ]
        )

    df_target = df[df["periode_bulan"] == target_month].copy() if not df.empty else df.copy()
    current_expense = float(df_target["nominal"].sum()) if not df_target.empty else 0.0

    # If target_month has zero actual expenses, ML prediction MUST be 0 (no synthetic inflation)
    if df_target.empty or current_expense <= 0.0:
        daily_trend = [
            {
                "day": day,
                "date": date(year, month, day).isoformat(),
                "daily_expense": 0.0,
                "cumulative_actual": 0.0,
                "cumulative_projected": 0.0,
            }
            for day in range(1, days_in_month + 1)
        ]
        empty_cluster = {
            "cluster_id": 0,
            "cluster_label": "Belum Ada Pengeluaran",
            "description": "Belum ada transaksi pengeluaran aktual pada periode ini sehingga prediksi pengeluaran ML bernilai Rp 0.",
            "recommendation": "Catat transaksi pengeluaran Anda agar Random Forest & K-Means dapat menganalisis tren pengeluaran dan pola belanja.",
            "weekend_spend_ratio": 0.0,
            "discretionary_ratio": 0.0,
            "tx_frequency_per_week": 0.0,
            "budget_utilization_ratio": 0.0,
        }
        return ForecastOutput(
            periode_bulan=target_month,
            model_mode="awaiting_data",
            training_samples=len(df),
            ml_confidence=0.0,
            current_expense=0.0,
            ml_predicted_expense=0.0,
            category_predictions=[],
            category_predictions_map={},
            daily_trend=daily_trend,
            cluster_analysis=empty_cluster,
        )

    # Assemble active category universe
    cat_set = list(DEFAULT_CATEGORY_SHARES.keys())
    if known_categories:
        for c in known_categories:
            if c and c not in cat_set:
                cat_set.append(c)
    if not df.empty:
        for c in df["kategori"].unique().tolist():
            if c and c not in cat_set:
                cat_set.append(c)

    cat_to_idx = {cat: idx for idx, cat in enumerate(cat_set)}

    # Determine cutoff day for current vs past vs future month
    if target_month == current_ym:
        cutoff_day = today.day
    elif target_month > current_ym:
        cutoff_day = 0
    else:
        cutoff_day = days_in_month

    # Estimate anchor monthly spend to calibrate cold-start prior cleanly
    if not df.empty:
        monthly_totals = df.groupby("periode_bulan")["nominal"].sum()
        hist_avg = float(monthly_totals.mean()) if not monthly_totals.empty else 0.0
    else:
        hist_avg = 0.0

    if target_month == current_ym and cutoff_day > 0 and current_expense > 0:
        non_lump_spent = float(
            df_target[~df_target["kategori"].isin(LUMP_SUM_CATEGORIES)]["nominal"].sum()
        )
        lump_spent = current_expense - non_lump_spent
        projected_non_lump = non_lump_spent * (days_in_month / max(cutoff_day, 1))
        pace_estimate = lump_spent + projected_non_lump
    else:
        pace_estimate = current_expense

    if monthly_budget > 0 and pace_estimate > 0:
        anchor_total = 0.65 * pace_estimate + 0.35 * (monthly_budget * 0.85)
    elif pace_estimate > 0:
        anchor_total = pace_estimate
    elif hist_avg > 0:
        anchor_total = hist_avg
    elif monthly_budget > 0:
        anchor_total = monthly_budget * 0.82
    else:
        anchor_total = 1_500_000.0

    anchor_total = max(anchor_total, 300_000.0)

    # Build RandomForest training DataFrame combining calibrated priors & real user daily aggregates
    prior_df = _build_prior_training_rows(cat_set, anchor_total, year, month, days_in_month)

    real_sample_count = len(df)
    if real_sample_count >= 25:
        model_mode = "personalized_rf_kmeans"
        real_weight = 12.0
    elif real_sample_count >= 5:
        model_mode = "hybrid_adaptive_rf"
        real_weight = 7.0
    else:
        model_mode = "cold_start_hybrid"
        real_weight = 5.0

    if not df.empty:
        daily_real = (
            df.groupby(
                ["day_of_month", "day_of_week", "is_weekend", "month_num", "kategori"],
                as_index=False,
            )["nominal"]
            .sum()
            .rename(columns={"nominal": "daily_spend"})
        )
        daily_real["cat_idx"] = daily_real["kategori"].map(cat_to_idx).astype(int)
        daily_real["weight"] = real_weight
        train_df = pd.concat(
            [
                prior_df[
                    [
                        "day_of_month",
                        "day_of_week",
                        "is_weekend",
                        "month_num",
                        "cat_idx",
                        "daily_spend",
                        "weight",
                    ]
                ],
                daily_real[
                    [
                        "day_of_month",
                        "day_of_week",
                        "is_weekend",
                        "month_num",
                        "cat_idx",
                        "daily_spend",
                        "weight",
                    ]
                ],
            ],
            ignore_index=True,
        )
    else:
        train_df = prior_df

    feature_cols = ["day_of_month", "day_of_week", "is_weekend", "month_num", "cat_idx"]
    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["daily_spend"].to_numpy(dtype=float)
    sample_weights = train_df["weight"].to_numpy(dtype=float)

    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    rf_model.fit(X_train, y_train, sample_weight=sample_weights)

    # Predict every (day, category) for target_month
    pred_rows = []
    for day in range(1, days_in_month + 1):
        d = date(year, month, day)
        dow = d.weekday()
        is_wknd = 1 if dow >= 5 else 0
        for cat_idx, cat in enumerate(cat_set):
            pred_rows.append(
                {
                    "day": day,
                    "day_of_month": day,
                    "day_of_week": dow,
                    "is_weekend": is_wknd,
                    "month_num": month,
                    "cat_idx": cat_idx,
                    "kategori": cat,
                }
            )
    pred_grid = pd.DataFrame(pred_rows)
    pred_grid["rf_daily"] = np.maximum(
        0.0, rf_model.predict(pred_grid[feature_cols].to_numpy(dtype=float))
    )

    # Actual spent per category & per day in target_month
    actual_by_cat: dict[str, float] = {}
    actual_by_day: dict[int, float] = {}
    if not df_target.empty:
        actual_by_cat = {
            str(k): float(v)
            for k, v in df_target.groupby("kategori")["nominal"].sum().items()
        }
        actual_by_day = {
            int(k): float(v)
            for k, v in df_target.groupby("day_of_month")["nominal"].sum().items()
        }

    # Combine actual spend up to cutoff_day + RF predicted spend for remaining days
    category_predictions_map: dict[str, float] = {}
    daily_predicted_addition: dict[int, float] = {d: 0.0 for d in range(1, days_in_month + 1)}

    for cat in cat_set:
        act_cat = actual_by_cat.get(cat, 0.0)
        cat_grid = pred_grid[pred_grid["kategori"] == cat]

        if cutoff_day >= days_in_month:
            # Completed past month: actual if month has transactions, else full-month RF baseline
            if current_expense > 0:
                pred_cat = act_cat
            else:
                pred_cat = float(cat_grid["rf_daily"].sum())
                for _, row in cat_grid.iterrows():
                    daily_predicted_addition[int(row["day"])] += float(row["rf_daily"])
        elif cutoff_day == 0:
            # Future month: full-month RF prediction
            pred_cat = float(cat_grid["rf_daily"].sum())
            for _, row in cat_grid.iterrows():
                daily_predicted_addition[int(row["day"])] += float(row["rf_daily"])
        else:
            # Active current month: actual so far + RF prediction for remaining days
            rem_grid = cat_grid[cat_grid["day"] > cutoff_day]
            rem_sum = float(rem_grid["rf_daily"].sum())
            # Prevent lump-sum rent from doubling if already paid this month
            if cat in LUMP_SUM_CATEGORIES and act_cat > 0:
                rem_sum = 0.0
            else:
                for _, row in rem_grid.iterrows():
                    daily_predicted_addition[int(row["day"])] += float(row["rf_daily"])
            pred_cat = act_cat + rem_sum

        category_predictions_map[cat] = round(max(act_cat, pred_cat), 2)

    ml_predicted_expense = round(
        max(current_expense, sum(category_predictions_map.values())), 2
    )

    # Sort category breakdown cleanly (descending predicted expense)
    total_pred_for_share = ml_predicted_expense if ml_predicted_expense > 0 else 1.0
    category_predictions: list[dict[str, Any]] = []
    for cat, pred_val in sorted(
        category_predictions_map.items(), key=lambda x: x[1], reverse=True
    ):
        act_val = round(actual_by_cat.get(cat, 0.0), 2)
        if pred_val <= 0 and act_val <= 0:
            continue
        category_predictions.append(
            {
                "kategori": cat,
                "actual_expense": act_val,
                "predicted_expense": round(pred_val, 2),
                "share_percent": round((pred_val / total_pred_for_share) * 100.0, 1),
            }
        )

    # Build daily trend curve
    daily_trend: list[dict[str, Any]] = []
    cum_actual = 0.0
    cum_projected = 0.0
    for day in range(1, days_in_month + 1):
        day_act = round(actual_by_day.get(day, 0.0), 2)
        cum_actual = round(cum_actual + day_act, 2)
        if day <= cutoff_day and not (cutoff_day >= days_in_month and current_expense == 0):
            cum_projected = cum_actual
        else:
            cum_projected = round(cum_projected + daily_predicted_addition.get(day, 0.0), 2)

        daily_trend.append(
            {
                "day": day,
                "date": date(year, month, day).isoformat(),
                "daily_expense": day_act,
                "cumulative_actual": cum_actual,
                "cumulative_projected": cum_projected,
            }
        )

    # Confidence metric (0.55 to 0.94 scaled smoothly by historical sample density)
    ml_confidence = round(min(0.94, 0.58 + (min(real_sample_count, 40) / 40.0) * 0.36), 2)

    # K-Means spending behavior clustering
    cluster_analysis = _compute_kmeans_cluster(
        df_all_expenses=df,
        df_target_expenses=df_target,
        target_month=target_month,
        predicted_total=ml_predicted_expense,
        monthly_budget=monthly_budget,
        days_in_month=days_in_month,
    )

    return ForecastOutput(
        periode_bulan=target_month,
        model_mode=model_mode,
        training_samples=real_sample_count,
        ml_confidence=ml_confidence,
        current_expense=round(current_expense, 2),
        ml_predicted_expense=ml_predicted_expense,
        category_predictions=category_predictions,
        category_predictions_map=category_predictions_map,
        daily_trend=daily_trend,
        cluster_analysis=cluster_analysis,
    )
