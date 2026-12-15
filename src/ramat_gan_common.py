"""Ramat Gan data loading, parallel to (not merged into) urbansense_common.py
-- that module keeps Durham's reproduction (notebooks 01-09) byte-identical
by design, and Ramat Gan's inputs differ structurally: raw `Temperature`
instead of an ERA5-subtracted anomaly (there is no ERA5 feed for this city),
real IMS wind/radiation instead of ERA5, and day/night from measured
radiation via the IMS series rather than a pvlib-elevation proxy.

Run scripts/build_ramat_gan_data.py, scripts/fetch_ims_ramat_gan.py, and
scripts/build_static_features.py ramat_gan first to produce this module's
inputs.
"""
from __future__ import annotations

import pandas as pd
import pvlib

from city_config import RAMAT_GAN

HOURLY_PATH = "../data/processed/ramat_gan_hourly.parquet"
SENSOR_INFO_PATH = "../data/processed/sensor_info_ramat_gan.csv"
IMS_PATH = "../data/processed/ims_ramat_gan_hourly.parquet"
STATIC_GEO_PATH = "../" + RAMAT_GAN.processed_geo_path


def load_data(geo: bool = True) -> pd.DataFrame:
    hourly = pd.read_parquet(HOURLY_PATH)
    sensor_info = pd.read_csv(SENSOR_INFO_PATH)

    data = hourly.merge(sensor_info, on="Sensor_ID", how="left")

    ims = pd.read_parquet(IMS_PATH)
    ims_local = ims.rename(columns={"time_local": "local_datetime"})
    ims_local["local_datetime"] = ims_local["local_datetime"].dt.tz_localize(
        RAMAT_GAN.tz, ambiguous="NaT", nonexistent="shift_forward"
    )
    ims_local = ims_local[~ims_local["local_datetime"].isna()]
    data = data.merge(ims_local, on="local_datetime", how="left")

    if geo:
        geo_df = pd.read_parquet(STATIC_GEO_PATH).reset_index()
        overlap = (set(geo_df.columns) & set(data.columns)) - {"Sensor_ID"}
        if overlap:
            raise ValueError(f"geo feature table has columns colliding with the existing table: {overlap}")
        data = data.merge(geo_df, on="Sensor_ID", how="left")

    utc_datetime = data["local_datetime"].dt.tz_convert("UTC")
    solpos = pvlib.solarposition.get_solarposition(
        time=utc_datetime, latitude=RAMAT_GAN.lat, longitude=RAMAT_GAN.lon,
    )
    data["zenith_angle"] = solpos["zenith"].values

    # IMS doesn't report incoming shortwave radiation at this station (see
    # scripts/fetch_ims_ramat_gan.py) -- day/night falls back to solar
    # elevation, matching Durham's own radiation>1 threshold in spirit
    # (both are ~0 right around sunrise/sunset).
    data["is_day"] = (solpos["apparent_elevation"].values > 0).astype(int)

    return data


def split_day_night(data: pd.DataFrame):
    day = data[data["is_day"] == 1].copy().reset_index(drop=True)
    night = data[data["is_day"] == 0].copy().reset_index(drop=True)
    return day, night
