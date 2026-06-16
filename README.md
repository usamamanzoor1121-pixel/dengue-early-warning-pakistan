# Pakistan Dengue Early Warning System

Climate-driven dengue outbreak risk model for Pakistani provinces using XGBoost, deployed live on AWS EC2.

## Live Demo

**http://3.81.108.239:8502**

![Dashboard Screenshot](screenshots/dashboard.png)

## Overview

Integrates weekly dengue surveillance data (OpenDengue V1.3) with NASA POWER daily climate variables to predict province-week outbreak probability using lagged climate features.

## Key Results

- Province+Climate model: Accuracy 86.3%, F1 0.842, ROC-AUC 0.896
- Province-only baseline: Accuracy 85.5%, F1 0.821, ROC-AUC 0.889
- Majority class baseline: Accuracy 54.4%
- Climate variables add +0.7% AUC and +2.1% F1 beyond geographic location alone
- 1-2 week lagged temperature and humidity are the strongest climate predictors

## Data Sources

- Dengue cases: OpenDengue V1.3 (Clarke et al., Sci Data 2024)
- Climate: NASA POWER daily API — temperature, humidity, precipitation for 7 provincial capitals

## Tech Stack

- Data: OpenDengue V1.3, NASA POWER API
- ML: XGBoost, scikit-learn, SHAP
- Dashboard: Streamlit, Plotly
- Cloud: AWS EC2 t3.micro, port 8502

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

## Author

Usama Manzoor
JSMU Diagnostic Laboratory and Blood Bank, Karachi, Pakistan
GitHub: https://github.com/usamamanzoor1121-pixel
LinkedIn: https://www.linkedin.com/in/usama-manzoor-042595182/
