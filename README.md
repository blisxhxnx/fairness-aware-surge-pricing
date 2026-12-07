# Bengaluru Fairness-Aware Surge Pricing (ML + Web Demo)

This project implements an end-to-end fairness-aware surge pricing pipeline inspired by an adaptive fairness-aware surge pricing paper, adapted to **India (Bengaluru-focused)** data signals and deployment needs.

It covers:
- Dataset download (Bengaluru weather, Bengaluru locality socioeconomic proxy, India holidays)
- Preprocessing into zone-hour records
- ML pipeline training with XGBoost
- Accuracy + fairness metrics
- Rich visualization set
- Interactive web demo to show surge behavior and fairness correction

## 1) Project Structure

- `data/raw/` - downloaded raw datasets + Bengaluru zones metadata
- `data/processed/` - final processed training table
- `models/` - trained model artifact
- `reports/metrics.json` - accuracy and fairness metrics
- `reports/predictions.csv` - test predictions
- `reports/figures/` - generated plots
- `src/data/download_data.py` - dataset downloader
- `src/data/preprocess.py` - feature engineering + zone-hour dataset creation
- `src/models/train.py` - model training + fairness adjustment + evaluation
- `src/visualization/plots.py` - plotting module
- `src/app.py` - Streamlit web demo
- `src/pipeline.py` - runs full pipeline in sequence

## 2) Datasets Used

### A. Bengaluru hourly weather (downloaded)
- Source: Open-Meteo Archive API
- Variables: temperature, precipitation, wind speed
- Used for weather severity and monsoon surge effects

### B. Bengaluru locality socioeconomic proxy (downloaded)
- Source: public Bengaluru housing dataset from GitHub
- Used as socioeconomic proxy (location-level sensitivity)

### C. India public holidays (downloaded)
- Source: Nager.Date API (`IN`)
- Used to model demand spikes during holidays/festivals

### D. Bengaluru zone metadata (project file)
- Zones include: Indiranagar, Whitefield, Koramangala, HSR, Electronic City, etc.
- Includes income percentile, poverty percentile, transit access, baseline demand

## 3) Methodology

### Predictive model
- Regressor: `XGBoost`
- Target: `surge_multiplier`
- Temporal split:
  - Train: 2022-2023
  - Test: 2024

### Fairness adjustment
Base idea from paper:
`p_hat = max(1, y_hat - lambda(z,t) * phi(z,t))`,
where `phi(z,t) = max(0, y_hat - zone_baseline_30d)`.

Adaptive lambda:
- Peak-hour factor
- Weather severity factor
- Demand pressure factor

## 4) Novel Parts (Professor-facing)

This implementation includes **two novel additions** beyond the base adaptive-fairness framework:

1. **Monsoon Shock Guard**  
   Adds a high-frequency rainfall-change signal (`monsoon_shock`) so sudden downpours in Bengaluru are explicitly modeled as surge risk amplifiers.

2. **Transit Equity Booster**  
   Adds an extra fairness weight for low-transit-access zones, so surge correction is stronger where commuters have fewer fallback mobility options.

These are implemented in:
- `src/data/preprocess.py` (Monsoon Shock Guard signal creation)
- `src/models/train.py` (Transit Equity Booster in adaptive lambda)

## 5) Setup

```bash
cd fairness_surge_pricing
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 6) Run Full Pipeline

```bash
cd fairness_surge_pricing
source .venv/bin/activate
PYTHONPATH=src python src/pipeline.py
```

This will:
1. Download datasets
2. Preprocess and build zone-hour table
3. Train model
4. Compute accuracy/fairness metrics
5. Save all plots

## 7) Run Web Demo

```bash
cd fairness_surge_pricing
source .venv/bin/activate
streamlit run src/app.py
```

In the demo you can:
- Select Bengaluru zones
- See raw vs fairness-adjusted surge trend
- Try real-time what-if controls (peak/weather/demand/transit)
- View generated project plots

## 8) Metrics Reported

From `reports/metrics.json`:
- MAE
- RMSE
- R2
- Surge-state accuracy (`low/medium/high`)
- Fairness metrics:
  - RPV
  - PHPS
  - AFI
- Revenue loss fraction after fairness adjustment

## 9) Plots Generated

The project generates a broad set of visualizations:
- Surge distribution
- Correlation heatmap
- Daily trend (raw vs fair)
- Residual plot
- Income quintile fairness bar chart
- Zone-level comparison chart
- Feature importance chart
- SHAP summary (dot)
- SHAP summary (bar)
- Metrics board

## 10) Notes

- This project is Bengaluru-specific in geography and signal design.
- Public ride-hailing raw surge labels for Bengaluru are not openly available; therefore the pipeline builds a realistic zone-hour surge target from publicly available urban signals.
- The fairness framework is deployment-friendly and can be connected to live dispatch/ride APIs later.
- `data/processed/zone_hour_surge_dataset.csv` (~105 MB) and `reports/predictions.csv` (~39 MB) are not in this repository because of GitHub's file size limits. Running the pipeline (`PYTHONPATH=src python src/pipeline.py` or `./run_all.sh`) recreates them.
- A screen recording of the web demo is in `docs/demo.mp4`.
