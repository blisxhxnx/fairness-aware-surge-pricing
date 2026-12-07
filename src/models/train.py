from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour",
    "is_holiday",
    "temp_c",
    "precip_mm",
    "wind_kmh",
    "weather_severity",
    "monsoon_shock",
    "income_percentile",
    "poverty_percentile",
    "transit_access_score",
    "base_demand_index",
    "demand_pressure_index",
    "estimated_requests",
    "estimated_active_drivers",
    "driver_utilization",
    "supply_shortage",
    "hour_sin",
    "hour_cos",
]


def _fairness_metrics(df: pd.DataFrame, prediction_col: str) -> dict:
    income_bins = pd.qcut(df["income_percentile"], q=5, labels=False, duplicates="drop")
    quintile_means = df.groupby(income_bins)[prediction_col].mean()
    grand_mean = df[prediction_col].mean()
    rpv = float(((quintile_means - grand_mean) ** 2).mean())

    peak_mask = df["is_peak_hour"] == 1
    off_mask = ~peak_mask
    peak_mean = df.loc[peak_mask, prediction_col].mean()
    off_mean = df.loc[off_mask, prediction_col].mean()
    phps = float((peak_mean / off_mean) - 1.0)

    by_zone = df.groupby("zone")[[prediction_col, "income_percentile"]].mean(numeric_only=True)
    afi = float(spearmanr(by_zone[prediction_col], by_zone["income_percentile"]).statistic)
    return {"RPV": rpv, "PHPS": phps, "AFI": afi}


def _apply_adaptive_fairness(df: pd.DataFrame, raw_pred_col: str, lambda_base: float = 0.30) -> pd.Series:
    phi = np.maximum(0.0, df[raw_pred_col] - df["zone_baseline_30d"])
    alpha = 1.0 + 0.5 * df["is_peak_hour"]
    beta = 1.0 + 0.8 * df["weather_severity"]
    gamma = 1.0 + 0.6 * df["demand_pressure_index"].clip(0, 2.5)

    # Novel part #2: transit equity booster adds stronger fairness in low-transit zones.
    transit_boost = 1.0 + 0.4 * (1 - df["transit_access_score"])
    lambda_adaptive = lambda_base * alpha * beta * gamma * transit_boost
    adjusted = np.maximum(1.0, df[raw_pred_col] - lambda_adaptive * phi)
    return adjusted


def _surge_state(values: pd.Series) -> pd.Series:
    bins = [0, 1.2, 1.8, np.inf]
    labels = ["low", "medium", "high"]
    return pd.cut(values, bins=bins, labels=labels, include_lowest=True)


def train() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "zone_hour_surge_dataset.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    train_df = df[df["timestamp"] < "2024-01-01"].copy()
    test_df = df[df["timestamp"] >= "2024-01-01"].copy()

    X_train, y_train = train_df[FEATURES], train_df["surge_multiplier"]
    X_test, y_test = test_df[FEATURES], test_df["surge_multiplier"]

    model = XGBRegressor(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.75,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=4,
    )
    model.fit(X_train, y_train)

    test_df["raw_prediction"] = model.predict(X_test)
    test_df["fair_prediction"] = _apply_adaptive_fairness(test_df, "raw_prediction")

    mae = float(mean_absolute_error(y_test, test_df["raw_prediction"]))
    rmse = float(np.sqrt(mean_squared_error(y_test, test_df["raw_prediction"])))
    r2 = float(r2_score(y_test, test_df["raw_prediction"]))
    acc = float(
        accuracy_score(
            _surge_state(y_test).astype(str),
            _surge_state(test_df["raw_prediction"]).astype(str),
        )
    )

    raw_fairness = _fairness_metrics(test_df, "raw_prediction")
    adjusted_fairness = _fairness_metrics(test_df, "fair_prediction")
    revenue_loss = float(1 - (test_df["fair_prediction"].sum() / test_df["raw_prediction"].sum()))

    metrics = {
        "regression": {"MAE": mae, "RMSE": rmse, "R2": r2, "StateAccuracy": acc},
        "fairness_raw": raw_fairness,
        "fairness_adjusted": adjusted_fairness,
        "revenue_loss_fraction": revenue_loss,
    }

    test_df.to_csv(REPORTS_DIR / "predictions.csv", index=False)
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump({"model": model, "features": FEATURES}, MODELS_DIR / "xgb_surge_model.joblib")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
