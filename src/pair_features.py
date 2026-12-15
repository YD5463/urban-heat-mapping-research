"""Pair table for the Durham pairs experiment (notebooks 13-15).

One row = (target sensor X, partner sensor P, hour t). The model predicts X's
delta_t (= temp_anom = T - ERA5 temperature_2m) from X's own static features,
P's static features, the X - P differences, P's *measured* delta_t at t (and
its causal history), the X-P geometry, and the shared city-wide ERA5 weather.

Pairs are UNORDERED and every pair has exactly ONE direction for the whole
experiment (see make_splits): it is frozen once and saved in
data/results/pairs/splits.json, and no pair is ever trained on or predicted
in the reverse direction, in any fold or notebook.
`assert_pair_no_leakage` enforces this plus the sensor-level rule (a
held-out sensor never appears in a training row, as target or partner).

X's own measurement (current or lagged) is never a feature.
"""
from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from network_features import haversine_matrix

TARGET = "temp_anom"
TIME = "edt_datetime"
ID = "Sensor_ID"

# short name -> column in the merged hourly table
STATIC_SOURCE = {
    "NDBI": "NDBI_2024SummerMosaic",
    "NDVI": "NDVI_2024SummerMosaic",
    "NDMI": "NDMI",
    "ESA_50": "ESA_50",
    "Albedo": "Albedo_2024SummerMosaic",
    "SVF": "Tree_DSM_SVF",
    "MotorwayDist": "nearest_motorway_thru_primary_dist",
    "elev": "elev",
    "tpi_500": "tpi_500",
}
STATIC_DAY_ONLY = {"NDMI", "Albedo"}  # as in the paper's night feature list

METEO_DAY = [
    "zenith_angle", "temperature_2m", "relative_humidity_2m",
    "surface_solar_radiation_downwards_hourly",
    "surface_solar_radiation_downwards_accumulation",
    "surface_thermal_radiation_downwards_hourly",
    "surface_net_thermal_radiation_hourly",
    "u_component_of_wind_10m", "v_component_of_wind_10m", "windspeed_10m",
    "total_precipitation_hourly", "hour_sin", "hour_cos",
]
METEO_NIGHT = [c for c in METEO_DAY if c != "surface_solar_radiation_downwards_hourly"]

PARTNER_DYN = ["dT_P", "dT_P_lag1", "dT_P_lag3", "dT_P_mean24"]
GEOMETRY = ["dist_m", "log_dist", "bearing_sin", "bearing_cos", "upwind_cos"]


def static_names(period: str) -> list[str]:
    return [s for s in STATIC_SOURCE if period == "day" or s not in STATIC_DAY_ONLY]


def feature_groups(period: str) -> dict[str, list[str]]:
    """Feature groups G0-G5 as defined in the plan, for 'day' or 'night'."""
    st = static_names(period)
    return {
        "G0_meteo": METEO_DAY if period == "day" else METEO_NIGHT,
        "G1_static_X": st,
        "G2_static_P": [f"{s}_P" for s in st],
        "G3_diff": [f"d{s}" for s in st],
        "G4_partner_dT": PARTNER_DYN,
        "G5_geometry": GEOMETRY,
    }


def all_features(period: str) -> list[str]:
    return [c for cols in feature_groups(period).values() for c in cols]


def pair_id(a, b) -> str:
    a, b = sorted((int(a), int(b)))
    return f"{a}_{b}"


def _flip(pid: str, seed: int) -> bool:
    h = hashlib.sha256(f"{seed}:{pid}".encode()).digest()
    return h[0] & 1 == 1


def assign_directions(unordered_pairs, seed: int = 42) -> list[tuple[int, int]]:
    """(target, partner) for each unordered pair; direction is a deterministic
    pseudo-random function of (pair_id, seed), so a given pair always gets the
    same direction regardless of which fold or call it appears in."""
    out = []
    for a, b in unordered_pairs:
        lo, hi = sorted((int(a), int(b)))
        out.append((hi, lo) if _flip(pair_id(lo, hi), seed) else (lo, hi))
    return out


def train_pairs(sensor_ids, seed: int = 42) -> list[tuple[int, int]]:
    return assign_directions(combinations(sorted(int(s) for s in sensor_ids), 2), seed)


# ---------------------------------------------------------------- tables

class PairBuilder:
    """Precomputes everything needed to materialize a pair table quickly:
    per-sensor static vectors, the wide [hour x sensor] delta_t matrix and its
    causal partner-history transforms, the hourly ERA5 table and the distance /
    bearing matrices."""

    def __init__(self, data: pd.DataFrame, sensor_info: pd.DataFrame):
        data = data.copy()
        if "hour_sin" not in data.columns:
            hour = data[TIME].dt.hour
            data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
            data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        self.data = data

        # full hourly index so shift() means "1 hour earlier", not "previous row"
        t0, t1 = data[TIME].min(), data[TIME].max()
        self.times = pd.date_range(t0, t1, freq="h")
        wide = data.pivot_table(index=TIME, columns=ID, values=TARGET).reindex(self.times)
        wide.columns = wide.columns.astype(int)
        self.wide = {
            "dT_P": wide,
            "dT_P_lag1": wide.shift(1),
            "dT_P_lag3": wide.shift(3),
            "dT_P_mean24": wide.shift(1).rolling(24, min_periods=12).mean(),
        }

        meteo_cols = sorted(set(METEO_DAY))
        self.meteo = data.groupby(TIME)[meteo_cols].first().reindex(self.times)

        st = data.groupby(ID)[list(STATIC_SOURCE.values())].first()
        st.columns = list(STATIC_SOURCE.keys())
        st.index = st.index.astype(int)
        self.static = st.astype(float)

        info = sensor_info.copy()
        info[ID] = info[ID].astype(int)
        info = info.set_index(ID).loc[self.static.index].reset_index()
        self.dist = haversine_matrix(info)
        lat = np.radians(info["Lat"].values)
        lon = np.radians(info["Lon"].values)
        # initial bearing from sensor i to sensor j, radians clockwise from north
        dlon = lon[None, :] - lon[:, None]
        y = np.sin(dlon) * np.cos(lat[None, :])
        x = np.cos(lat[:, None]) * np.sin(lat[None, :]) - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(dlon)
        self.bearing = pd.DataFrame(np.arctan2(y, x), index=info[ID].values, columns=info[ID].values)

        # observed hours per sensor (target must be observed)
        self.observed = wide.notna()

    def build(self, pairs, period: str | None = None, time_mask: pd.Series | None = None) -> pd.DataFrame:
        """Materialize rows for the given (target, partner) list. Rows where the
        target or the partner's current reading is missing are dropped.
        `period` in {None, 'day', 'night'} uses the paper's radiation rule.
        `time_mask` (bool Series over self.times) optionally restricts hours."""
        keep_t = np.ones(len(self.times), dtype=bool)
        rad = self.meteo["surface_solar_radiation_downwards_hourly"].values
        if period == "day":
            keep_t &= rad > 1
        elif period == "night":
            keep_t &= rad < 1
        if time_mask is not None:
            keep_t &= np.asarray(time_mask, dtype=bool)
        t_idx = np.flatnonzero(keep_t)
        times = self.times[t_idx]

        wide_target = self.wide["dT_P"]  # same matrix, used for the label
        u = self.meteo["u_component_of_wind_10m"].values[t_idx]
        v = self.meteo["v_component_of_wind_10m"].values[t_idx]
        wind_from = np.arctan2(-u, -v)  # direction the wind blows FROM, clockwise from north

        blocks = []
        for x_id, p_id in pairs:
            y = wide_target[x_id].values[t_idx]
            dtp = self.wide["dT_P"][p_id].values[t_idx]
            ok = ~np.isnan(y) & ~np.isnan(dtp)
            if not ok.any():
                continue
            n = int(ok.sum())
            blk = {
                TIME: times[ok],
                "target": np.full(n, x_id), "partner": np.full(n, p_id),
                "pair_id": np.full(n, pair_id(x_id, p_id), dtype=object),
                TARGET: y[ok],
            }
            for k, w in self.wide.items():
                blk[k] = w[p_id].values[t_idx][ok]
            sx, sp = self.static.loc[x_id], self.static.loc[p_id]
            for s in STATIC_SOURCE:
                blk[s] = np.full(n, sx[s])
                blk[f"{s}_P"] = np.full(n, sp[s])
                blk[f"d{s}"] = np.full(n, sx[s] - sp[s])
            d = float(self.dist.loc[x_id, p_id])
            b_px = float(self.bearing.loc[p_id, x_id])  # direction from P to X
            b_xp = float(self.bearing.loc[x_id, p_id])  # direction from X to P
            blk["dist_m"] = np.full(n, d)
            blk["log_dist"] = np.full(n, np.log(d))
            blk["bearing_sin"] = np.full(n, np.sin(b_px))
            blk["bearing_cos"] = np.full(n, np.cos(b_px))
            blk["upwind_cos"] = np.cos(wind_from[ok] - b_xp)  # +1: P lies where the wind comes from
            blocks.append(pd.DataFrame(blk))
        out = pd.concat(blocks, ignore_index=True)
        met = self.meteo.iloc[t_idx]
        met = met.reset_index().rename(columns={"index": TIME})
        out = out.merge(met, on=TIME, how="left")
        out["is_day"] = out["surface_solar_radiation_downwards_hourly"] > 1
        # float32 halves memory (9 folds x 2 periods of ~270k rows are cached)
        num = [c for c in out.columns if out[c].dtype == np.float64]
        out[num] = out[num].astype(np.float32)
        out["target"] = out["target"].astype(np.int64)
        out["partner"] = out["partner"].astype(np.int64)
        return out


# ---------------------------------------------------------------- splits
#
# GLOBAL one-direction rule: every one of the 741 pairs has exactly one
# frozen direction for the whole experiment (all folds, all notebooks).
#   dev-dev pairs:          pseudo-random (hash of pair_id + seed)
#   lockbox-dev pairs:      target = lockbox sensor (it is the unmeasured one)
#   lockbox-lockbox pairs:  pseudo-random (unused)
# In a dev sensor fold, a test sensor t is predicted only from training
# partners s whose frozen direction is (t, s); pairs frozen as (s, t) are not
# used in that fold. So every dev pair is evaluated at most once overall.

def make_splits(data: pd.DataFrame, dev_ids, lockbox_ids, seed: int = 42,
                n_outer: int = 9, n_pair_folds: int = 5) -> dict:
    dev = sorted(int(s) for s in dev_ids)
    lock = sorted(int(s) for s in lockbox_ids)
    strata = data.groupby(ID)["strata"].first()
    strata.index = strata.index.astype(int)

    # outer sensor folds: deal dev sensors round-robin across strata
    rng = np.random.default_rng(seed)
    order = []
    for _, grp in sorted(strata.loc[dev].groupby(strata.loc[dev])):
        order.extend(int(s) for s in rng.permutation(grp.index.values))
    outer = {s: (i % n_outer) + 1 for i, s in enumerate(order)}

    directions = {}
    for a, b in combinations(dev + lock, 2):
        pid = pair_id(a, b)
        if (a in lock) != (b in lock):
            t = a if a in lock else b
            directions[pid] = (t, b if t == a else a)
        else:
            directions[pid] = assign_directions([(a, b)], seed)[0]

    dev_pids = sorted(pair_id(a, b) for a, b in combinations(dev, 2))
    kf = KFold(n_splits=n_pair_folds, shuffle=True, random_state=seed)
    pair_fold = {}
    for k, (_, te) in enumerate(kf.split(dev_pids), start=1):
        for i in te:
            pair_fold[dev_pids[i]] = k

    return {"seed": seed, "dev": dev, "lockbox": lock,
            "outer_fold": {str(s): k for s, k in sorted(outer.items())},
            "directions": {k: list(v) for k, v in sorted(directions.items())},
            "pair_fold": pair_fold}


def get_or_create_splits(path: str, data: pd.DataFrame, dev_ids, lockbox_ids, seed: int = 42) -> dict:
    """Write-once: creates `path` only if it does not exist; otherwise loads it
    and checks the stored dev/lockbox lists still match the caller's."""
    import json
    import os
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(make_splits(data, dev_ids, lockbox_ids, seed), f, indent=1)
    splits = load_splits(path)
    assert splits["dev"] == sorted(int(s) for s in dev_ids), "saved dev list differs from sensor_level_split"
    assert splits["lockbox"] == sorted(int(s) for s in lockbox_ids), "saved lockbox list differs"
    return splits


def load_splits(path: str) -> dict:
    import json
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dir(splits, a, b) -> tuple[int, int]:
    t, p = splits["directions"][pair_id(a, b)]
    return int(t), int(p)


def sensor_folds(splits: dict) -> list[dict]:
    """Main split. Train pairs: all pairs inside S in their frozen direction.
    Test pairs: (t, s) with t in T, s in S, kept only if frozen as (t, s)."""
    outer = {int(s): k for s, k in splits["outer_fold"].items()}
    folds = []
    for k in sorted(set(outer.values())):
        T = sorted(s for s, f in outer.items() if f == k)
        S = sorted(s for s, f in outer.items() if f != k)
        trp = [_dir(splits, a, b) for a, b in combinations(S, 2)]
        tep = [(t, s) for t in T for s in S if _dir(splits, t, s) == (t, s)]
        folds.append({"fold": k, "test_sensors": T, "train_sensors": S,
                      "train_pairs": trp, "test_pairs": tep})
    return folds


def pair_split_folds(splits: dict) -> list[dict]:
    """Memorization check: dev pairs (frozen direction) split by pair."""
    pf = splits["pair_fold"]
    folds = []
    for k in sorted(set(pf.values())):
        te = [tuple(map(int, splits["directions"][p])) for p, f in pf.items() if f == k]
        tr = [tuple(map(int, splits["directions"][p])) for p, f in pf.items() if f != k]
        folds.append({"fold": k, "train_pairs": tr, "test_pairs": te})
    return folds


def lockbox_split(splits: dict) -> dict:
    """Final run: train on all dev-dev pairs; test on lockbox-dev pairs
    (target = lockbox sensor)."""
    dev, lock = splits["dev"], splits["lockbox"]
    trp = [_dir(splits, a, b) for a, b in combinations(dev, 2)]
    tep = [_dir(splits, t, s) for t in lock for s in dev]
    assert all(t in lock for t, _ in tep)
    return {"test_sensors": lock, "train_sensors": dev, "train_pairs": trp, "test_pairs": tep}


def assert_pair_no_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame, test_sensors=None,
                           splits: dict | None = None):
    """Raises AssertionError if:
    - (with `splits`) any row's direction differs from the pair's global frozen direction,
    - any pair_id appears in both directions anywhere (train or test),
    - any pair_id appears in both train and test,
    - (sensor split) a test sensor appears in training as target or partner,
      a test row's target is not a test sensor, or a test row's partner is."""
    if splits is not None:
        for df in (train_df, test_df):
            used = df[["pair_id", "target", "partner"]].drop_duplicates()
            for pid, t, p in used.itertuples(index=False):
                assert tuple(splits["directions"][pid]) == (int(t), int(p)), \
                    f"pair {pid} used as ({t},{p}) but frozen as {splits['directions'][pid]}"
    both = pd.concat([train_df[["pair_id", "target"]].drop_duplicates(),
                      test_df[["pair_id", "target"]].drop_duplicates()])
    n_dir = both.drop_duplicates().groupby("pair_id")["target"].nunique()
    assert (n_dir <= 1).all(), f"pairs used in both directions: {list(n_dir[n_dir > 1].index[:5])}"
    overlap = set(train_df["pair_id"]) & set(test_df["pair_id"])
    assert not overlap, f"pair_ids in both train and test: {list(overlap)[:5]}"
    if test_sensors is not None:
        ts = {int(s) for s in test_sensors}
        assert not (set(train_df["target"]) & ts), "test sensor used as a training target"
        assert not (set(train_df["partner"]) & ts), "test sensor used as a training partner"
        assert set(test_df["target"]) <= ts, "test row whose target is not a test sensor"
        assert not (set(test_df["partner"]) & ts), "test sensor used as a partner at test time"
    return True
