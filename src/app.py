from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict]:
    preds = pd.read_csv(REPORTS_DIR / "predictions.csv")
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    with open(REPORTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return preds, metrics


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(r * c)


def estimate_road_distance_km(air_distance_km: float) -> float:
    # Bengaluru trips are typically much longer by road than straight-line distance.
    # Use a piecewise uplift to approximate routing without external map APIs.
    if air_distance_km < 3:
        factor = 1.45
    elif air_distance_km < 8:
        factor = 1.55
    else:
        factor = 1.75
    return float(max(1.0, air_distance_km * factor))


def adaptive_lambda(is_peak: bool, weather_severity: float, demand_pressure: float, transit_access: float) -> float:
    alpha = 1.0 + (0.5 if is_peak else 0.0)
    beta = 1.0 + 0.8 * weather_severity
    gamma = 1.0 + 0.6 * demand_pressure
    transit_boost = 1.0 + 0.4 * (1 - transit_access)
    return 0.30 * alpha * beta * gamma * transit_boost


def main() -> None:
    st.set_page_config(page_title="Bengaluru Fair Surge Demo", layout="wide")
    st.title("Bengaluru Fairness-Aware Surge Pricing Demo")
    st.caption("Trip-first dashboard for normal surge, ML surge, and fairness-corrected surge.")

    preds, metrics = load_data()

    st.subheader("Trip surge predictor (pickup, drop, day, time)")
    left, right = st.columns(2)
    pickup_zone = left.selectbox("Pickup zone", sorted(preds["zone"].unique()), index=0)
    drop_zone = right.selectbox("Drop zone", sorted(preds["zone"].unique()), index=1)

    date_col, time_col = st.columns(2)
    trip_date = date_col.date_input("Trip date")
    trip_time = time_col.time_input("Trip time")

    dow = pd.Timestamp(trip_date).dayofweek
    hour = int(trip_time.hour)
    inferred_peak = hour in {8, 9, 10, 17, 18, 19, 20}

    st.markdown("#### Live what-if inputs (applied directly to prediction)")
    c1, c2, c3, c4 = st.columns(4)
    is_peak = c1.checkbox("Peak hour", value=inferred_peak)
    weather_severity = c2.slider("Weather severity", 0.0, 1.0, 0.4, 0.05)
    demand_pressure = c3.slider("Demand pressure index", 0.4, 2.5, 1.2, 0.05)
    transit_access = c4.slider("Transit access", 0.3, 0.95, 0.7, 0.05)

    pickup_rows = preds[preds["zone"] == pickup_zone].copy()
    exact_bucket = pickup_rows[(pickup_rows["day_of_week"] == dow) & (pickup_rows["hour"] == hour)]
    if exact_bucket.empty:
        exact_bucket = pickup_rows[pickup_rows["hour"] == hour]
    if exact_bucket.empty:
        exact_bucket = pickup_rows

    # Use historical patterns from selected zone and requested hour/day.
    normal_surge = float(exact_bucket["surge_multiplier"].mean())
    ml_surge_base = float(exact_bucket["raw_prediction"].mean())
    zone_baseline = float(exact_bucket["zone_baseline_30d"].mean())

    zone_coords = preds.groupby("zone")[["lat", "lon"]].mean()
    if pickup_zone in zone_coords.index and drop_zone in zone_coords.index:
        p_lat, p_lon = zone_coords.loc[pickup_zone, ["lat", "lon"]]
        d_lat, d_lon = zone_coords.loc[drop_zone, ["lat", "lon"]]
        air_distance_km = haversine_km(float(p_lat), float(p_lon), float(d_lat), float(d_lon))
        trip_distance_km = estimate_road_distance_km(air_distance_km)
    else:
        air_distance_km = 3.0
        trip_distance_km = 5.0

    trip_multiplier = 1.0 + min(0.25, trip_distance_km / 40.0)
    normal_surge *= trip_multiplier
    ml_surge = ml_surge_base * trip_multiplier

    lambda_adapt = adaptive_lambda(is_peak, weather_severity, demand_pressure, transit_access)
    phi = max(0.0, ml_surge - zone_baseline)
    fair_surge = max(1.0, ml_surge - lambda_adapt * phi)

    lambda_off_peak = adaptive_lambda(False, weather_severity, demand_pressure, transit_access)
    fair_surge_off_peak = max(1.0, ml_surge - lambda_off_peak * phi)
    peak_delta_x = fair_surge - fair_surge_off_peak

    t1, t2, t3 = st.columns(3)
    t1.metric("Normal surge (before ML)", f"{normal_surge:.2f}x")
    t2.metric("Predicted surge (after ML)", f"{ml_surge:.2f}x")
    t3.metric("Corrected surge (after fairness)", f"{fair_surge:.2f}x")

    base_fare = 45.0 + 14.0 * trip_distance_km
    normal_price = base_fare * normal_surge
    ml_price = base_fare * ml_surge
    fair_price = base_fare * fair_surge

    p1, p2, p3 = st.columns(3)
    p1.metric("Estimated fare (before ML)", f"INR {normal_price:.0f}")
    p2.metric("Estimated fare (after ML)", f"INR {ml_price:.0f}")
    p3.metric("Estimated fare (after fairness)", f"INR {fair_price:.0f}")

    i1, i2, i3 = st.columns(3)
    i1.metric("Estimated road distance", f"{trip_distance_km:.1f} km")
    i2.metric("Adaptive lambda", f"{lambda_adapt:.3f}")
    i3.metric(
        "Peak impact on corrected surge",
        f"{peak_delta_x:+.2f}x",
        help="Difference in corrected surge between current peak toggle and off-peak scenario.",
    )
    st.caption(f"Straight-line distance between zones: {air_distance_km:.1f} km")

    st.subheader("What is adaptive lambda?")
    st.info(
        "Adaptive lambda controls how strongly surge is reduced for fairness. "
        "Higher lambda means stronger correction when predicted surge is above the zone baseline. "
        "In this project, lambda increases during peak hours, bad weather, higher demand pressure, "
        "and low transit access."
    )

    st.subheader("Model quality snapshot")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("MAE", f"{metrics['regression']['MAE']:.3f}")
    q2.metric("RMSE", f"{metrics['regression']['RMSE']:.3f}")
    q3.metric("R2", f"{metrics['regression']['R2']:.3f}")
    q4.metric("State Accuracy", f"{100 * metrics['regression']['StateAccuracy']:.1f}%")
    q5.metric("Revenue Loss", f"{100 * metrics['revenue_loss_fraction']:.2f}%")

    st.subheader("Novel additions used")
    st.markdown(
        "- **Monsoon Shock Guard**: extra surge risk signal when rainfall spikes suddenly.\n"
        "- **Transit Equity Booster**: stronger fairness correction in low-transit zones."
    )


if __name__ == "__main__":
    main()
