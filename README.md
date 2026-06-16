# Pakistan Dengue Early Warning System

Climate-driven dengue outbreak risk model for Pakistani provinces using XGBoost, deployed live on AWS EC2.

## Live Demo

http://3.81.108.239:8502

## Overview

Integrates weekly dengue surveillance data (OpenDengue V1.3) with NASA POWER daily climate variables (temperature, humidity, precipitation) to predict province-week outbreak probability using lagged climate features.

## Key Results

- Province+Climate model: Accuracy 86.3%, F1 0.842, ROC-AUC 0.896
- Province-only baseline: Accuracy 85.5%, F1 0.821, ROC-AUC 0.889
- Majority class baseline: Accuracy 54.4%
- Climate variables add +0.7% AUC and +2.1% F1 beyond geographic location alone
- 1-2 week lagged temperature and humidity are the strongest climate predictors
- Seasonality (month encoding) ranks 4th in feature importance

## Finding

Geographic province is the dominant predictor of dengue outbreak risk in Pakistan. Climate variables (temperature, humidity, precipitation with 1-4 week lags) add consistent but modest improvement. The dataset covers 2020-2022 where structural province-level differences dominate; a longer multi-year time series would reveal stronger climate signal through inter-annual variation (e.g. flood years like 2022).

## Data Sources

- Dengue cases: OpenDengue V1.3 (Clarke et al., Sci Data 2024) — 248 province-week observations across 7 provinces, 2020-2022
- Climate: NASA POWER daily API — temperature (T2M), relative humidity (RH2M), precipitation (PRECTOTCORR) for 7 provincial capital coordinates

## Pipeline

1. `fetch_dengue_data.py` — downloads OpenDengue V1.3 national, spatial, and temporal extracts
2. `build_dengue_panel.py` — combines Admin1 and Admin2 weekly data into province-week panel
3. `fetch_climate_data.py` — fetches NASA POWER daily climate for 7 provinces (May 2020 - Apr 2022)
4. `merge_features.py` — computes lagged climate features (1-2 week and 2-4 week windows)
5. `train_dengue_model.py` — trains and evaluates XGBoost classifier, generates SHAP analysis
6. `app/dashboard.py` — 4-tab Streamlit dashboard deployed on AWS EC2

## Tech Stack

- Data: OpenDengue V1.3, NASA POWER API
- ML: XGBoost, scikit-learn, SHAP
- Dashboard: Streamlit, Plotly
- Cloud: AWS EC2 (t3.micro), port 8502

## Local Setup

git clone https://github.com/usamamanzoor1121-pixel/dengue-early-warning-pakistan.git
cd dengue-early-warning-pakistan
conda create -n dengue-forecast python=3.11 -y
conda activate dengue-forecast
pip install -r requirements.txt
python scripts/fetch_dengue_data.py
python scripts/build_dengue_panel.py
python scripts/fetch_climate_data.py
python scripts/merge_features.py
python scripts/train_dengue_model.py
streamlit run app/dashboard.py

## Limitations

- Dataset covers only 2020-2022 with most signal from the 2021 outbreak season
- Punjab and AJK have very low case counts in this window despite historically being high-burden provinces
- Province-level climate data uses provincial capital coordinates as a proxy for the whole province
- A longer time series and finer spatial resolution would substantially improve climate signal detection

## Author

Usama Manzoor
JSMU Diagnostic Laboratory and Blood Bank, Karachi, Pakistan
GitHub: https://github.com/usamamanzoor1121-pixel
LinkedIn: https://www.linkedin.com/in/usama-manzoor-042595182/
