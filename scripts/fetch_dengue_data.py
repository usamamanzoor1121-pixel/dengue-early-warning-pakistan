"""
Script 1: Fetch OpenDengue V1.3 data and check Pakistan coverage
"""

import pandas as pd
import requests
import zipfile
import io
import os

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

URLS = {
    "national": "https://github.com/OpenDengue/master-repo/raw/main/data/releases/V1.3/National_extract_V1_3.zip",
    "spatial": "https://github.com/OpenDengue/master-repo/raw/main/data/releases/V1.3/Spatial_extract_V1_3.zip",
    "temporal": "https://github.com/OpenDengue/master-repo/raw/main/data/releases/V1.3/Temporal_extract_V1_3.zip",
}

def download_and_extract(name, url):
    print(f"\nDownloading {name}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    extract_dir = os.path.join(OUTPUT_DIR, name)
    z.extractall(extract_dir)
    print(f"  Extracted to {extract_dir}")
    print(f"  Files: {z.namelist()}")
    return extract_dir

for name, url in URLS.items():
    extract_dir = download_and_extract(name, url)
    
    # Find CSV files and check Pakistan coverage
    for f in os.listdir(extract_dir):
        if f.endswith(".csv"):
            path = os.path.join(extract_dir, f)
            print(f"\n  Checking {f}...")
            df = pd.read_csv(path, low_memory=False, nrows=5)
            print(f"  Columns: {list(df.columns)}")
            
            # Full load to check Pakistan
            df_full = pd.read_csv(path, low_memory=False)
            pak = df_full[df_full["adm_0_name"].str.contains("Pakistan", case=False, na=False)]
            print(f"  Total rows: {len(df_full):,}")
            print(f"  Pakistan rows: {len(pak):,}")
            if len(pak) > 0:
                print(f"  Pakistan date range: {pak['calendar_start_date'].min()} to {pak['calendar_end_date'].max()}")
                if "adm_1_name" in pak.columns:
                    print(f"  Pakistan admin1 units: {pak['adm_1_name'].unique()}")
                if "adm_2_name" in pak.columns:
                    print(f"  Pakistan admin2 units (sample): {pak['adm_2_name'].dropna().unique()[:10]}")
