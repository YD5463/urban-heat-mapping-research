"""F1 — dynamics and thermo-history features, computed per sensor from its
own time series. These are "free" (column [0]: nothing beyond the existing
hourly table is needed) and purely causal (each row only looks backward in
time), so there's no train/test leakage risk to guard against here the way
there is for network features.

Column names default to Durham's ERA5 table (`temperature_2m`,
`surface_solar_radiation_downwards_hourly`, `total_precipitation_hourly`),
so every existing call site (notebooks 01-09) is unaffected. Ramat Gan has
no ERA5 feed, so its own call passes `temp_col="Temperature"` (each sensor's
own reading, a more physically meaningful local thermal history than a
shared regional value), `rad_col`/`precip_col` from its real IMS series
(scripts/fetch_ims_ramat_gan.py), and an explicit `is_day_col` since it has
no radiation column to threshold the way Durham's does.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_temporal_features(data: pd.DataFrame, id_col: str = "Sensor_ID",
                           time_col: str = "edt_datetime",
                           temp_col: str = "temperature_2m",
                           rad_col: str | None = "surface_solar_radiation_downwards_hourly",
                           precip_col: str | None = "total_precipitation_hourly",
                           is_day_col: str | None = None) -> pd.DataFrame:
    data = data.sort_values([id_col, time_col]).copy()
    g = data.groupby(id_col)

    temp = g[temp_col]
    data["dT2m_1h"] = temp.diff(1)
    data["dT2m_3h"] = temp.diff(3)

    if rad_col and rad_col in data.columns:
        rad = g[rad_col]
        data["rad_cum_24h"] = rad.transform(lambda s: s.rolling(24, min_periods=1).sum())

    # Previous day's peak temperature: urban materials store daytime heat
    # and release it overnight, so yesterday's Tmax — not today's
    # instantaneous value — is what should predict tonight's UHI.
    daily_date = data[time_col].dt.date
    daily_max = data.groupby([id_col, daily_date])[temp_col].transform("max")
    data["tmax_today"] = daily_max
    data["tmax_prev_day"] = data.groupby(id_col)["tmax_today"].shift(24)

    hour = data[time_col].dt.hour + data[time_col].dt.minute / 60.0
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    if is_day_col and is_day_col in data.columns:
        is_day = data[is_day_col].astype(int)
    elif rad_col and rad_col in data.columns:
        is_day = (data[rad_col] > 1).astype(int)
    else:
        is_day = None

    if is_day is not None:
        transition = is_day.groupby(data[id_col]).diff().fillna(0) != 0
        data["_transition_idx"] = np.where(transition, data.groupby(id_col).cumcount(), np.nan)
        data["_transition_idx"] = data.groupby(id_col)["_transition_idx"].ffill()
        row_idx = data.groupby(id_col).cumcount()
        data["hours_since_transition"] = (row_idx - data["_transition_idx"]).fillna(0)
        data.drop(columns=["_transition_idx"], inplace=True)

    if precip_col and precip_col in data.columns:
        precip = g[precip_col]
        data["precip_cum_24h"] = precip.transform(lambda s: s.rolling(24, min_periods=1).sum())
        data["precip_cum_72h"] = precip.transform(lambda s: s.rolling(72, min_periods=1).sum())

    return data
