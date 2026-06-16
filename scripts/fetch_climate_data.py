"""
Script 3: Fetch NASA POWER climate data for Pakistani provinces
Temperature, humidity, precipitation - daily, for lag-feature construction
"""

import pandas as pd
import requests
import time
import os

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Province -> representative coordinates (provincial capital / major city)
PROVINCE_COORDS = {
    "SINDH":              (24.8607, 67.0011),   # Karachi
    "PUNJAB":             (31.5497, 74.3436),   # Lahore
    "KHYBER PAKHTUNKHWA": (34.0151, 71.5249),   # Peshawar
    "BALOCHISTAN":        (30.1798, 66.9750),   # Quetta
    "ICT":                (33.6844, 73.0479),   # Islamabad
    "AJK":                (34.3700, 73.4711),   # Muzaffarabad
    "TDS-KP":             (34.0151, 71.5249),   # Peshawar (proxy)
}

START = "20200501"
END   = "20220430"

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

all_data = []

for province, (lat, lon) in PROVINCE_COORDS.items():
    print(f"Fetching {province} ({lat}, {lon})...")
    params = {
        "parameters": "T2M,RH2M,PRECTOTCORR",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": START,
        "end": END,
        "format": "JSON",
    }
    try:
        r = requests.get(BASE_URL, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        params_data = data["properties"]["parameter"]
        
        dates = list(params_data["T2M"].keys())
        df = pd.DataFrame({
            "date": dates,
            "T2M": [params_data["T2M"][d] for d in dates],
            "RH2M": [params_data["RH2M"][d] for d in dates],
            "PRECTOTCORR": [params_data["PRECTOTCORR"][d] for d in dates],
        })
        df["province"] = province
        all_data.append(df)
        print(f"  Got {len(df)} days")
    except Exception as e:
        print(f"  Error: {e}")
    time.sleep(1)

combined = pd.concat(all_data, ignore_index=True)
combined["date"] = pd.to_datetime(combined["date"], format="%Y%m%d")
combined.to_csv(f"{OUTPUT_DIR}/climate_daily.csv", index=False)

print(f"\nTotal rows: {len(combined)}")
print(f"Date range: {combined['date'].min()} to {combined['date'].max()}")
print(f"\nSample:")
print(combined.head())
print(f"\nValue ranges (check for -999 missing data flags):")
print(combined[["T2M","RH2M","PRECTOTCORR"]].describe())
