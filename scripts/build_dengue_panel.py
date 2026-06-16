"""
Script 2: Build combined province-week dengue panel
Combines Admin1 (province) weekly data (Jul 2020 - Aug 2021)
with Admin2 (district) weekly data aggregated to province (Jun 2021 - Apr 2022)
"""

import pandas as pd
import numpy as np
import os

OUTPUT_DIR = "data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv("data/raw/temporal/Temporal_extract_V1_3.csv", low_memory=False)
pak = df[df["adm_0_name"].str.contains("Pakistan", case=False, na=False)].copy()
pak["calendar_start_date"] = pd.to_datetime(pak["calendar_start_date"])

# Standardize province names
PROVINCE_MAP = {
    "BALUCH": "BALOCHISTAN",
    "BALOCHISTAN": "BALOCHISTAN",
    "KPK": "KHYBER PAKHTUNKHWA",
    "KHYBER PAKHTUNKHWA": "KHYBER PAKHTUNKHWA",
    "TDS-KP": "TDS-KP",
    "SINDH": "SINDH",
    "PUNJAB": "PUNJAB",
    "ICT": "ICT",
    "AJK": "AJK",
}

# Admin1 weekly data
admin1 = pak[(pak["T_res"]=="Week") & (pak["S_res"]=="Admin1")].copy()
admin1["province"] = admin1["adm_1_name"].map(PROVINCE_MAP)
admin1_panel = admin1.groupby(["province","calendar_start_date"])["dengue_total"].sum().reset_index()
admin1_panel["source"] = "admin1"

# Admin2 weekly data, aggregated to province
admin2 = pak[(pak["T_res"]=="Week") & (pak["S_res"]=="Admin2")].copy()
admin2["province"] = admin2["adm_1_name"].map(PROVINCE_MAP)
admin2_panel = admin2.groupby(["province","calendar_start_date"])["dengue_total"].sum().reset_index()
admin2_panel["source"] = "admin2_agg"

print("Admin1 panel:", admin1_panel.shape, admin1_panel["calendar_start_date"].min(), "-", admin1_panel["calendar_start_date"].max())
print("Admin2 panel:", admin2_panel.shape, admin2_panel["calendar_start_date"].min(), "-", admin2_panel["calendar_start_date"].max())

# Combine - prefer admin1 where weeks overlap, fill gaps with admin2_agg
combined = pd.concat([admin1_panel, admin2_panel])
combined = combined.sort_values(["province","calendar_start_date","source"])
# Drop duplicates keeping admin1 first (admin1 source comes before admin2_agg alphabetically? no - need explicit priority)
combined["priority"] = combined["source"].map({"admin1":0,"admin2_agg":1})
combined = combined.sort_values(["province","calendar_start_date","priority"])
combined = combined.drop_duplicates(subset=["province","calendar_start_date"], keep="first")
combined = combined.drop(columns=["priority"])

print("\nCombined panel:")
print("Shape:", combined.shape)
print("Provinces:", sorted(combined["province"].dropna().unique()))
print("Date range:", combined["calendar_start_date"].min(), "-", combined["calendar_start_date"].max())
print("\nWeeks per province:")
print(combined.groupby("province").size().to_string())
print("\nTotal cases per province:")
print(combined.groupby("province")["dengue_total"].sum().to_string())

combined.to_csv(f"{OUTPUT_DIR}/dengue_province_panel.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR}/dengue_province_panel.csv")
