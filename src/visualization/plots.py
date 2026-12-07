from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def make_plots() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = pd.read_csv(PROCESSED_DIR / "zone_hour_surge_dataset.csv")
    preds = pd.read_csv(REPORTS_DIR / "predictions.csv")

    # 1. Target distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(df["surge_multiplier"], bins=40, kde=True, color="#4c72b0")
    plt.title("Surge Multiplier Distribution")
    plt.xlabel("Surge Multiplier")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_surge_distribution.png", dpi=200)
    plt.close()

    # 2. Correlation heatmap
    corr_cols = ["surge_multiplier", "driver_utilization", "demand_pressure_index", "weather_severity", "income_percentile", "transit_access_score"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[corr_cols].corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_correlation_heatmap.png", dpi=200)
    plt.close()

    # 3. Time-series average
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    daily = preds.set_index("timestamp")[["raw_prediction", "fair_prediction"]].resample("D").mean().reset_index()
    plt.figure(figsize=(10, 4))
    plt.plot(daily["timestamp"], daily["raw_prediction"], label="Raw", linewidth=1.5)
    plt.plot(daily["timestamp"], daily["fair_prediction"], label="Fair-adjusted", linewidth=1.5)
    plt.title("Daily Surge Trend (Bengaluru)")
    plt.ylabel("Mean Surge")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_daily_surge_trend.png", dpi=200)
    plt.close()

    # 4. Residual plot
    residuals = preds["surge_multiplier"] - preds["raw_prediction"]
    plt.figure(figsize=(8, 4))
    sns.scatterplot(x=preds["raw_prediction"], y=residuals, s=8, alpha=0.35)
    plt.axhline(0, color="red", linestyle="--")
    plt.title("Residuals vs Predicted")
    plt.xlabel("Predicted Surge")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_residuals.png", dpi=200)
    plt.close()

    # 5. Fairness by income quintile
    tmp = preds.copy()
    tmp["income_quintile"] = pd.qcut(tmp["income_percentile"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
    grp = tmp.groupby("income_quintile")[["raw_prediction", "fair_prediction"]].mean().reset_index()
    grp_melt = grp.melt(id_vars="income_quintile", value_vars=["raw_prediction", "fair_prediction"], var_name="type", value_name="mean_surge")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=grp_melt, x="income_quintile", y="mean_surge", hue="type")
    plt.title("Income Quintile vs Surge")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_income_quintile_fairness.png", dpi=200)
    plt.close()

    # 6. Zone-level comparison
    zone_cmp = preds.groupby("zone")[["raw_prediction", "fair_prediction"]].mean().sort_values("raw_prediction", ascending=False).head(12)
    zone_cmp.plot(kind="bar", figsize=(12, 5))
    plt.title("Top Zones: Raw vs Fair-Adjusted Surge")
    plt.ylabel("Mean Surge")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_zone_comparison.png", dpi=200)
    plt.close()

    # 7. Proxy feature importance from absolute correlation with target.
    candidate_features = [
        "driver_utilization",
        "demand_pressure_index",
        "weather_severity",
        "income_percentile",
        "transit_access_score",
        "estimated_requests",
        "estimated_active_drivers",
        "is_peak_hour",
        "is_holiday",
        "monsoon_shock",
    ]
    importances = (
        df[candidate_features + ["surge_multiplier"]]
        .corr(numeric_only=True)["surge_multiplier"]
        .drop("surge_multiplier")
        .abs()
        .sort_values(ascending=False)
        .head(10)
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances.values, y=importances.index, orient="h")
    plt.title("Top Feature Correlation with Surge")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_feature_importance.png", dpi=200)
    plt.close()

    # 8. Hourly profile (raw vs adjusted)
    hourly_profile = preds.groupby("hour")[["raw_prediction", "fair_prediction"]].mean().reset_index()
    plt.figure(figsize=(8, 4))
    plt.plot(hourly_profile["hour"], hourly_profile["raw_prediction"], label="Raw")
    plt.plot(hourly_profile["hour"], hourly_profile["fair_prediction"], label="Fair-adjusted")
    plt.title("Average Hourly Surge Profile")
    plt.xlabel("Hour of day")
    plt.ylabel("Mean Surge")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_hourly_profile.png", dpi=200)
    plt.close()

    # 9. Fairness impact distribution
    preds["fairness_reduction"] = preds["raw_prediction"] - preds["fair_prediction"]
    plt.figure(figsize=(8, 4))
    sns.histplot(preds["fairness_reduction"], bins=40, kde=True, color="#dd8452")
    plt.title("Distribution of Fairness-Induced Reduction")
    plt.xlabel("Raw - Fair Adjusted")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_fairness_reduction_distribution.png", dpi=200)
    plt.close()

    # 10. Metrics board
    with open(REPORTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    text = (
        f"MAE: {metrics['regression']['MAE']:.4f}    "
        f"RMSE: {metrics['regression']['RMSE']:.4f}    "
        f"R2: {metrics['regression']['R2']:.4f}    "
        f"State Accuracy: {metrics['regression']['StateAccuracy']:.4f}\n"
        f"Revenue Loss (fairness): {100 * metrics['revenue_loss_fraction']:.2f}%"
    )
    ax.text(0.01, 0.7, text, fontsize=11, va="top")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_metrics_board.png", dpi=200)
    plt.close()

    print(f"Saved plots to: {FIG_DIR}")


if __name__ == "__main__":
    make_plots()
