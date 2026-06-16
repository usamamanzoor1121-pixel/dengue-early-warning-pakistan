"""
Script 4: Merge dengue panel with lagged climate features
Lag windows: 1-2 weeks prior, 2-4 weeks prior (mosquito breeding + transmission lag)
"""

import pandas as pd
import numpy as np
import os

OUTPUT_DIR = "data/processed"

dengue = pd.read_csv(f"{OUTPUT_DIR}/dengue_province_panel.csv")
dengue["calendar_start_date"] = pd.to_datetime(dengue["calendar_start_date"])

climate = pd.read_csv("data/raw/climate_daily.csv")
climate["date"] = pd.to_datetime(climate["date"])

def get_window_features(province, week_start, lag_start_days, lag_end_days):
    """Get climate stats for window [week_start - lag_end_days, week_start - lag_start_days)"""
    window_end = week_start - pd.Timedelta(days=lag_start_days)
    window_start = week_start - pd.Timedelta(days=lag_end_days)
    sub = climate[
        (climate["province"]==province) &
        (climate["date"] >= window_start) &
        (climate["date"] < window_end)
    ]
    if len(sub) == 0:
        return pd.Series({"temp": np.nan, "humidity": np.nan, "precip": np.nan})
    return pd.Series({
        "temp": sub["T2M"].mean(),
        "humidity": sub["RH2M"].mean(),
        "precip": sub["PRECTOTCORR"].sum(),
    })

print("Computing lag features...")

rows = []
for _, row in dengue.iterrows():
    province = row["province"]
    week_start = row["calendar_start_date"]
    
    lag1_2 = get_window_features(province, week_start, 7, 21)    # 1-2 weeks prior (7-day window)
    lag2_4 = get_window_features(province, week_start, 14, 28)   # 2-4 weeks prior (14-day window)
    current = get_window_features(province, week_start, -7, 0)   # current week itself
    
    rows.append({
        "province": province,
        "week_start": week_start,
        "dengue_total": row["dengue_total"],
        "month": week_start.month,
        "year": week_start.year,
        "temp_current": current["temp"],
        "humidity_current": current["humidity"],
        "precip_current": current["precip"],
        "temp_lag1_2": lag1_2["temp"],
        "humidity_lag1_2": lag1_2["humidity"],
        "precip_lag1_2": lag1_2["precip"],
        "temp_lag2_4": lag2_4["temp"],
        "humidity_lag2_4": lag2_4["humidity"],
        "precip_lag2_4": lag2_4["precip"],
    })

merged = pd.DataFrame(rows)

# Drop rows with missing lag data (early weeks without enough history)
before = len(merged)
merged = merged.dropna()
print(f"Dropped {before-len(merged)} rows with insufficient lag history")
print(f"Final dataset: {len(merged)} rows")

print("\nDengue total distribution:")
print(merged["dengue_total"].describe())
print(f"\nWeeks with zero cases: {(merged['dengue_total']==0).sum()} / {len(merged)}")
print(f"Weeks with cases > 0: {(merged['dengue_total']>0).sum()} / {len(merged)}")

print("\nBy province:")
print(merged.groupby("province").agg(
    n_weeks=("dengue_total","count"),
    mean_cases=("dengue_total","mean"),
    max_cases=("dengue_total","max"),
    pct_nonzero=("dengue_total", lambda x: (x>0).mean())
).round(2).to_string())

merged.to_csv(f"{OUTPUT_DIR}/merged_features.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR}/merged_features.csv")
