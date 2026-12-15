"""Fetches real hourly weather observations for Ramat Gan's sea-breeze
hypothesis from the Israel Meteorological Service (IMS).

Two sources, combined:
1. QC'd hourly synoptic observations, via data.gov.il's public CKAN
   datastore API (no token needed -- the same public endpoint the IMS
   website's own "Meteorological Database" GUI calls). IMS's own QC
   pipeline delays this by ~2-3 months, so it only covers 2026-08-17
   through 2026-09-30 as of this run.
2. Real-time (not QC'd) 10-minute observations for the same station,
   manually exported via https://ims.gov.il/en/data_gov's "10 Minutes
   Observations" tab (no token needed either, but there's no public API
   endpoint for it the way there is for #1 -- see
   data/raw/ims_tel_aviv_coast_10min_realtime.csv) and resampled to
   hourly, to fill 2026-10-01 through 2026-11-15, where #1 has nothing yet.

Every row keeps a `quality_controlled` flag so downstream code can tell
which regime it's looking at, rather than silently treating both the same.

Station: Tel Aviv Coast (IMS stn_num 2410 / Envista station 178), the
closest IMS station to Ramat Gan with wind-direction/speed reporting.

Usage: python scripts/fetch_ims_ramat_gan.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "processed" / "ims_ramat_gan_hourly.parquet"
REALTIME_10MIN_PATH = REPO_ROOT / "data" / "raw" / "ims_tel_aviv_coast_10min_realtime.csv"

RESOURCE_ID = "c02e5c7d-0adb-4e04-a941-06e281180294"  # IMS hourly synoptic observations, data.gov.il
STATION_NUM = 2410  # Tel Aviv Coast
CKAN_URL = "https://data.gov.il/api/action/datastore_search"

START = "2026-08-17"
END = "2026-11-15"


def fetch_qc_hourly(station_num=STATION_NUM, start=START, end=END) -> pd.DataFrame:
    months = sorted({d.strftime("%m") for d in pd.date_range(start, end, freq="D")})
    years = sorted({d.strftime("%Y") for d in pd.date_range(start, end, freq="D")})
    params = {
        "resource_id": RESOURCE_ID,
        "limit": 150000,
        "fields": "stn_num,time_obs,tmp_air_dry,hmd_rlt,wind_dir,wind_spd",
        "filters": f'{{"year":{years!r},"month":{months!r},"stn_num":["{station_num}"]}}'.replace("'", '"'),
        "sort": "time_obs, stn_num",
    }
    resp = requests.get(CKAN_URL, params=params, timeout=60)
    resp.raise_for_status()
    records = resp.json()["result"]["records"]
    df = pd.DataFrame(records)
    df["time_local"] = pd.to_datetime(df["time_obs"])
    df = df.rename(columns={"tmp_air_dry": "temperature_2m", "hmd_rlt": "relative_humidity_2m"})
    for col in ("wind_dir", "wind_spd"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["windspeed_10m"] = df["wind_spd"]
    df["wind_dir_deg"] = df["wind_dir"]
    df["quality_controlled"] = True
    return df[["time_local", "temperature_2m", "relative_humidity_2m",
               "windspeed_10m", "wind_dir_deg", "quality_controlled"]]


def load_realtime_10min_hourly(path=REALTIME_10MIN_PATH) -> pd.DataFrame:
    """Manually exported (no public API for this one) real-time 10-min feed,
    resampled to hourly means -- used only where the QC'd hourly resource
    has nothing yet (see module docstring)."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw["time_local"] = pd.to_datetime(raw["Date & Time (Winter)"], format="%d/%m/%Y %H:%M")
    raw = raw.rename(columns={
        "Temperature (°C)": "temperature_2m",
        "Relative humidity (%)": "relative_humidity_2m",
        "Wind speed (m/s)": "windspeed_10m",
        "Wind direction (°)": "wind_dir_deg",
    })
    for col in ("temperature_2m", "relative_humidity_2m", "windspeed_10m", "wind_dir_deg"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    hourly = (
        raw.set_index("time_local")[
            ["temperature_2m", "relative_humidity_2m", "windspeed_10m", "wind_dir_deg"]
        ]
        .resample("1h").mean()
    )
    hourly["quality_controlled"] = False
    return hourly.reset_index()


def build_hourly_table(qc: pd.DataFrame, realtime: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([qc, realtime], ignore_index=True)
    combined = combined.sort_values(["time_local", "quality_controlled"], ascending=[True, False])
    combined = combined.drop_duplicates("time_local", keep="first")  # prefer QC'd when both exist

    wind_dir_rad = np.deg2rad(combined["wind_dir_deg"])
    combined["u_component_of_wind_10m"] = -combined["windspeed_10m"] * np.sin(wind_dir_rad)
    combined["v_component_of_wind_10m"] = -combined["windspeed_10m"] * np.cos(wind_dir_rad)

    full_range = pd.date_range(START, END + " 23:00", freq="1h")
    out = combined.set_index("time_local").reindex(full_range)
    out.index.name = "time_local"
    out["quality_controlled"] = out["quality_controlled"].fillna(False)
    return out.reset_index()


def main():
    qc = fetch_qc_hourly()
    realtime = load_realtime_10min_hourly()
    hourly = build_hourly_table(qc, realtime)

    n_valid = hourly["temperature_2m"].notna().sum()
    n_qc = hourly["quality_controlled"].sum()
    last_valid = hourly.loc[hourly["temperature_2m"].notna(), "time_local"].max()
    print(f"IMS Tel Aviv Coast: {n_valid}/{len(hourly)} hours have data "
          f"({n_qc} QC'd, {n_valid - n_qc} real-time-only); "
          f"last available reading: {last_valid}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
