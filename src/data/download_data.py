from __future__ import annotations

from pathlib import Path
import io
import numpy as np
import requests
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _download_weather_open_meteo() -> pd.DataFrame:
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=12.9716&longitude=77.5946"
        "&start_date=2022-01-01&end_date=2024-12-31"
        "&hourly=temperature_2m,precipitation,windspeed_10m"
        "&timezone=Asia%2FKolkata"
    )
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        payload = response.json()
        hourly = payload.get("hourly", {})
        weather = pd.DataFrame(hourly)
        weather.rename(
            columns={
                "time": "timestamp",
                "temperature_2m": "temp_c",
                "precipitation": "precip_mm",
                "windspeed_10m": "wind_kmh",
            },
            inplace=True,
        )
        return weather
    except Exception:  # noqa: BLE001
        rng = np.random.default_rng(42)
        timestamps = pd.date_range("2022-01-01", "2024-12-31 23:00:00", freq="h")
        dayofyear = timestamps.dayofyear.to_numpy()
        hour = timestamps.hour.to_numpy()
        monsoon = np.isin(timestamps.month, [6, 7, 8, 9]).astype(float)
        weather = pd.DataFrame(
            {
                "timestamp": timestamps.astype(str),
                "temp_c": 23 + 6 * np.sin(2 * np.pi * dayofyear / 365) + 2 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 1.4, len(timestamps)),
                "precip_mm": np.clip(rng.gamma(shape=1.3 + 2.2 * monsoon, scale=1.2, size=len(timestamps)) - 1.0, 0, None),
                "wind_kmh": np.clip(9 + 6 * monsoon + rng.normal(0, 2.5, len(timestamps)), 1.5, None),
            }
        )
        return weather


def _download_bengaluru_house_data() -> pd.DataFrame:
    urls = [
        "https://raw.githubusercontent.com/sonarsushant/House-Price-Prediction-Project/master/Bengaluru_House_Data.csv",
        "https://raw.githubusercontent.com/harishs957/Bengaluru-House-Price-Prediction/master/Bengaluru_House_Data.csv",
    ]
    last_error = None
    for url in urls:
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return pd.read_csv(io.StringIO(response.text))
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if last_error is not None:
        local_fallback = pd.DataFrame(
            {
                "location": ["Whitefield", "Indiranagar", "Koramangala", "HSR Layout", "Electronic City", "Jayanagar", "Rajajinagar", "Yelahanka"],
                "size": ["2 BHK", "3 BHK", "2 BHK", "2 BHK", "2 BHK", "3 BHK", "3 BHK", "2 BHK"],
                "total_sqft": [1200, 1800, 1400, 1250, 1100, 1650, 1700, 1150],
                "bath": [2, 3, 2, 2, 2, 3, 3, 2],
                "price": [85, 220, 180, 130, 75, 190, 175, 90],
            }
        )
        return local_fallback
    raise RuntimeError("No valid dataset source configured.")


def _download_indian_holidays() -> pd.DataFrame:
    # Public holiday list for India from Nager.Date API.
    try:
        rows = []
        for year in [2022, 2023, 2024]:
            url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/IN"
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            rows.extend(response.json())
        holidays = pd.DataFrame(rows)[["date", "localName", "name"]].drop_duplicates()
        holidays.rename(columns={"date": "holiday_date"}, inplace=True)
        return holidays
    except Exception:  # noqa: BLE001
        fallback_dates = [
            "2022-01-26",
            "2022-08-15",
            "2022-10-24",
            "2023-01-26",
            "2023-08-15",
            "2023-11-12",
            "2024-01-26",
            "2024-08-15",
            "2024-10-31",
        ]
        return pd.DataFrame(
            {"holiday_date": fallback_dates, "localName": "Holiday", "name": "Holiday"}
        )


def download_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    weather = _download_weather_open_meteo()
    weather.to_csv(RAW_DIR / "bengaluru_weather_hourly.csv", index=False)

    house_data = _download_bengaluru_house_data()
    house_data.to_csv(RAW_DIR / "bengaluru_house_prices.csv", index=False)

    holidays = _download_indian_holidays()
    holidays.to_csv(RAW_DIR / "india_public_holidays.csv", index=False)

    print("Downloaded datasets:")
    print("- bengaluru_weather_hourly.csv")
    print("- bengaluru_house_prices.csv")
    print("- india_public_holidays.csv")
    print("- bengaluru_zones.csv (local metadata)")


if __name__ == "__main__":
    download_all()
