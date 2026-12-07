from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _compute_weather_severity(df: pd.DataFrame) -> pd.Series:
    temp_norm = (df["temp_c"] - 15) / 20
    rain_norm = (df["precip_mm"] / 15).clip(0, 1)
    wind_norm = (df["wind_kmh"] / 40).clip(0, 1)
    severity = 0.2 * temp_norm.abs().clip(0, 1) + 0.5 * rain_norm + 0.3 * wind_norm
    return severity.clip(0, 1)


def _simulate_zone_hour_data(weather: pd.DataFrame, zones: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    weather = weather.copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    weather["date"] = weather["timestamp"].dt.date.astype(str)
    weather["hour"] = weather["timestamp"].dt.hour
    weather["day_of_week"] = weather["timestamp"].dt.dayofweek
    weather["month"] = weather["timestamp"].dt.month
    weather["is_weekend"] = (weather["day_of_week"] >= 5).astype(int)
    weather["is_peak_hour"] = weather["hour"].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    weather["weather_severity"] = _compute_weather_severity(weather)
    holiday_set = set(holidays["holiday_date"].astype(str))
    weather["is_holiday"] = weather["date"].isin(holiday_set).astype(int)

    weather["monsoon_shock"] = (
        weather["precip_mm"] - weather["precip_mm"].rolling(6, min_periods=1).mean()
    ).clip(lower=0)

    panel = weather.assign(key=1).merge(zones.assign(key=1), on="key").drop(columns=["key"])

    pressure_noise = rng.normal(0, 0.05, size=len(panel))
    panel["demand_pressure_index"] = (
        panel["base_demand_index"]
        * (1 + 0.35 * panel["is_peak_hour"] + 0.25 * panel["is_holiday"] + 0.15 * panel["is_weekend"])
        * (1 + 0.5 * panel["weather_severity"])
        + pressure_noise
    ).clip(0.4, 2.8)

    panel["estimated_requests"] = (
        70
        * panel["demand_pressure_index"]
        * (1 + 0.2 * panel["transit_access_score"])
        * (1 + rng.normal(0, 0.09, size=len(panel)))
    ).clip(10, None)

    panel["estimated_active_drivers"] = (
        58
        * panel["base_demand_index"]
        * (1 + 0.12 * panel["transit_access_score"])
        * (1 - 0.18 * panel["weather_severity"])
        * (1 + rng.normal(0, 0.08, size=len(panel)))
    ).clip(8, None)

    panel["driver_utilization"] = (
        panel["estimated_requests"] / panel["estimated_active_drivers"]
    ).clip(0.2, 2.2)
    panel["supply_shortage"] = (panel["driver_utilization"] > 0.9).astype(int)

    hour_angle = 2 * np.pi * panel["hour"] / 24
    panel["hour_sin"] = np.sin(hour_angle)
    panel["hour_cos"] = np.cos(hour_angle)

    base_surge = (
        1.0
        + 0.52 * (panel["driver_utilization"] - 0.8).clip(lower=0)
        + 0.18 * panel["is_peak_hour"]
        + 0.16 * panel["weather_severity"]
        + 0.10 * panel["demand_pressure_index"]
    )

    # Regressive artifact that hurts low-income zones (to be corrected by fairness layer).
    inequity_penalty = 0.22 * (1 - panel["income_percentile"]) * panel["is_peak_hour"]

    # Novel part #1: monsoon shock guard elevates short-term surge risk.
    monsoon_effect = 0.06 * (panel["monsoon_shock"] / 5).clip(0, 1)

    noise = rng.normal(0, 0.04, size=len(panel))
    panel["surge_multiplier"] = (base_surge + inequity_penalty + monsoon_effect + noise).clip(1.0, 4.5)

    panel.sort_values(["timestamp", "zone"], inplace=True)
    panel["zone_baseline_30d"] = (
        panel.groupby("zone")["surge_multiplier"]
        .transform(lambda s: s.rolling(24 * 30, min_periods=24).mean())
        .fillna(panel.groupby("zone")["surge_multiplier"].transform("mean"))
    )
    return panel


def preprocess() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    weather = pd.read_csv(RAW_DIR / "bengaluru_weather_hourly.csv")
    zones = pd.read_csv(RAW_DIR / "bengaluru_zones.csv")
    holidays = pd.read_csv(RAW_DIR / "india_public_holidays.csv")

    processed = _simulate_zone_hour_data(weather, zones, holidays)
    processed.to_csv(PROCESSED_DIR / "zone_hour_surge_dataset.csv", index=False)
    print(f"Saved processed dataset with {len(processed):,} records.")


if __name__ == "__main__":
    preprocess()
