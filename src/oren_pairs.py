"""Oren's pairwise microclimate-offset experiment (notebook 16).

Guideline: pairwise_microclimate_day_night_experiment_guideline.docx, plus
Oren's answers (2026-12-06) and the user's decisions:

- Target: dT_ij,t = T_i,t - T_j,t for every ORDERED pair (i, j), i != j.
  i = target sensor (the one we estimate), j = reference sensor (gives the
  reading). (i, j) and (j, i) are two different rows (Oren: "each pair appears
  twice, but these are two different rows").
- The reference sensor's reading is NOT an input feature.
- Day = zenith_angle < 90 deg, Night = zenith_angle >= 90 deg (Oren's rule,
  used consistently everywhere in this experiment; no twilight buffer).
- Validation: strict leave-one-station-out over all 39 stations. Fold q:
  train on pairs with i != q and j != q; test on (q, j) for all j != q
  (q is the unmeasured station). Pooled out-of-fold predictions.
- Configurations (nested, so each model holds its predecessor's features):
    B0  dT_hat = 0 (copy the reference sensor)
    B1  distance + bearing + hour of day
    M2  B1 + static site features (i, j, i-j), log motorway distance,
        ESA_50 (i, j, same_landcover), delta elevation
    M3  M2 + the regime's ERA5 weather / solar variables (no differences:
        a single ERA5 cell covers Durham)
- Learners: LightGBM, CatBoost, Ridge, XGBoost, all with library default
  hyperparameters, trained on a fixed-seed subsample of N_TRAIN rows per fold
  (the same subsample for every configuration and learner of that fold).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from network_features import haversine_matrix
from urbansense_common import SENSOR_INFO_PATH, load_data

RESULTS = "../data/results/oren_pairs"
ID, TIME = "Sensor_ID", "edt_datetime"
Y = "dT_ij"
REGIMES = ["day", "night"]
N_TRAIN = 300_000
N_JOBS = 12
SEED = 42

STATIC_SHARED = {"SVF": "Tree_DSM_SVF", "NDBI": "NDBI_2024SummerMosaic", "NDVI": "NDVI_2024SummerMosaic"}
STATIC_DAY = {"Albedo": "Albedo_2024SummerMosaic", "NDMI": "NDMI"}
ERA5 = {
    "day": ["zenith_angle", "surface_solar_radiation_downwards_hourly",
            "surface_solar_radiation_downwards_accumulation", "surface_net_thermal_radiation_hourly",
            "windspeed_10m", "u_component_of_wind_10m", "v_component_of_wind_10m",
            "relative_humidity_2m", "temperature_2m", "total_precipitation_hourly"],
    "night": ["surface_net_thermal_radiation_hourly", "surface_thermal_radiation_downwards_hourly",
              "surface_solar_radiation_downwards_accumulation", "windspeed_10m",
              "u_component_of_wind_10m", "v_component_of_wind_10m", "relative_humidity_2m",
              "temperature_2m", "total_precipitation_hourly"],
}
SPATIAL_TIME = ["dist_m", "bearing_sin", "bearing_cos", "hour_sin", "hour_cos"]
CONFIGS = ["B0", "B1", "M2", "M3"]
LEARNED = ["B1", "M2", "M3"]
LEARNERS = ["lgbm", "xgb", "ridge", "catboost"]
LEARNER_NAMES = {"lgbm": "LightGBM", "xgb": "XGBoost", "ridge": "Ridge", "catboost": "CatBoost"}


def static_short(regime: str) -> dict:
    return {**STATIC_SHARED, **(STATIC_DAY if regime == "day" else {})}


def site_features(regime: str) -> list[str]:
    f = []
    for s in static_short(regime):
        f += [f"{s}_i", f"{s}_j", f"d{s}"]
    return f + ["log_mw_i", "log_mw_j", "dlog_mw", "ESA_50_i", "ESA_50_j", "same_landcover", "delev"]


def configs(regime: str) -> dict[str, list[str]]:
    b1 = list(SPATIAL_TIME)
    m2 = b1 + site_features(regime)
    m3 = m2 + ERA5[regime]
    return {"B0": [], "B1": b1, "M2": m2, "M3": m3}


def _p(*parts):
    path = os.path.join(RESULTS, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


# ---------------------------------------------------------------- data

class OrenData:
    """Hourly sensor temperatures, ERA5, static site features and geometry,
    and the ordered-pair table of each regime."""

    def __init__(self):
        d = load_data(geo=True)
        d[ID] = d[ID].astype(int)
        self.sensors = np.array(sorted(d[ID].unique()))
        self.times = pd.DatetimeIndex(sorted(d[TIME].unique()))
        self.T = (d.pivot_table(index=TIME, columns=ID, values="Temperature")
                  .reindex(index=self.times, columns=self.sensors).values)
        met_cols = sorted(set(ERA5["day"]) | set(ERA5["night"]))
        self.meteo = d.groupby(TIME)[met_cols].first().reindex(self.times)
        hour = self.times.hour.values
        self.hour = hour
        self.hour_sin, self.hour_cos = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)

        cols = {**STATIC_SHARED, **STATIC_DAY, "mw": "nearest_motorway_thru_primary_dist",
                "ESA_50": "ESA_50", "elev": "elev"}
        st = d.groupby(ID)[list(cols.values())].first().loc[self.sensors]
        st.columns = list(cols)
        st["log_mw"] = np.log1p(st["mw"])
        self.static = st.astype(float)
        self.strata = d.groupby(ID)["strata"].first().loc[self.sensors]

        info = pd.read_csv(SENSOR_INFO_PATH)
        info[ID] = info[ID].astype(int)
        info = info.set_index(ID).loc[self.sensors].reset_index()
        self.dist = haversine_matrix(info).loc[self.sensors, self.sensors].values
        lat, lon = np.radians(info["Lat"].values), np.radians(info["Lon"].values)
        dlon = lon[None, :] - lon[:, None]
        y = np.sin(dlon) * np.cos(lat[None, :])
        x = np.cos(lat[:, None]) * np.sin(lat[None, :]) - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(dlon)
        self.bearing = np.arctan2(y, x)  # bearing[a, b]: direction from a to b, clockwise from north
        self._tables = {}

    def regime_hours(self, regime: str) -> np.ndarray:
        z = self.meteo["zenith_angle"].values
        return np.flatnonzero(z < 90 if regime == "day" else z >= 90)

    def table(self, regime: str) -> pd.DataFrame:
        if regime in self._tables:
            return self._tables[regime]
        t_idx = self.regime_hours(regime)
        W = self.T[t_idx]                                   # (n_hours, n_sensors)
        D = W[:, :, None] - W[:, None, :]                   # D[t, i, j] = T_i - T_j
        ns = len(self.sensors)
        off = ~np.eye(ns, dtype=bool)
        tt, ii, jj = np.nonzero(~np.isnan(D) & off[None])
        t = t_idx[tt]
        out = {TIME: self.times[t], "t": t, "hour": self.hour[t],
               "i": self.sensors[ii], "j": self.sensors[jj], Y: D[tt, ii, jj],
               "T_i": W[tt, ii], "T_j": W[tt, jj]}
        S = self.static
        for s in static_short(regime):
            v = S[s].values
            out[f"{s}_i"], out[f"{s}_j"], out[f"d{s}"] = v[ii], v[jj], v[ii] - v[jj]
        v = S["log_mw"].values
        out["log_mw_i"], out["log_mw_j"], out["dlog_mw"] = v[ii], v[jj], v[ii] - v[jj]
        e = S["ESA_50"].values
        out["ESA_50_i"], out["ESA_50_j"] = e[ii], e[jj]
        out["same_landcover"] = (e[ii] == e[jj]).astype(float)
        out["delev"] = S["elev"].values[ii] - S["elev"].values[jj]
        out["dist_m"] = self.dist[ii, jj]
        b = self.bearing[jj, ii]                            # direction from reference j to target i
        out["bearing_sin"], out["bearing_cos"] = np.sin(b), np.cos(b)
        out["hour_sin"], out["hour_cos"] = self.hour_sin[t], self.hour_cos[t]
        for c in self.meteo.columns:
            out[c] = self.meteo[c].values[t]
        df = pd.DataFrame(out)
        num = [c for c in df.columns if df[c].dtype == np.float64]
        df[num] = df[num].astype(np.float32)
        self._tables[regime] = df
        return df

    def folds(self, regime: str):
        """LOSO: [(q, train_row_idx (subsampled), test_row_idx)] for every station."""
        df = self.table(regime)
        i, j = df["i"].values, df["j"].values
        out = []
        for k, q in enumerate(self.sensors):
            tr = np.flatnonzero((i != q) & (j != q))
            te = np.flatnonzero(i == q)
            if len(tr) > N_TRAIN:
                rng = np.random.default_rng(SEED + k)
                tr = np.sort(rng.choice(tr, N_TRAIN, replace=False))
            assert_loso(df, tr, te, q)
            out.append((int(q), tr, te))
        return out


def assert_loso(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray, q):
    """Station q never appears in a training row (as target or reference); every
    test row has q as the target and another station as the reference."""
    trd, ted = df.iloc[tr], df.iloc[te]
    assert not (trd["i"] == q).any() and not (trd["j"] == q).any(), f"station {q} in training"
    assert (ted["i"] == q).all(), "test row whose target is not q"
    assert not (ted["j"] == q).any(), "q used as its own reference"
    assert not np.intersect1d(tr, te).size, "row in both train and test"
    return True


# ---------------------------------------------------------------- learners

def make_learner(name: str, seed: int = SEED):
    """Library default hyperparameters (only threads / seed / logging set)."""
    if name == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_jobs=N_JOBS, random_state=seed, verbose=-1)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", n_jobs=N_JOBS, random_state=seed)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(thread_count=N_JOBS, random_seed=seed, verbose=0, allow_writing_files=False)
    if name == "ridge":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    raise ValueError(name)


def builtin_importance(model, name: str, feats: list[str]) -> np.ndarray:
    """Gain importance (trees; CatBoost: PredictionValuesChange) or |coef| on
    standardized features (Ridge), normalized to sum to 1."""
    if name == "lgbm":
        v = model.booster_.feature_importance(importance_type="gain").astype(float)
    elif name == "xgb":
        g = model.get_booster().get_score(importance_type="gain")
        v = np.array([g.get(f, 0.0) for f in feats], dtype=float)
    elif name == "catboost":
        v = np.asarray(model.get_feature_importance(), dtype=float)
    else:
        v = np.abs(model[-1].coef_).astype(float)
    s = v.sum()
    return v / s if s > 0 else v


def fit_predict(name, train: pd.DataFrame, test: pd.DataFrame, feats, seed=SEED, return_model=False):
    m = make_learner(name, seed)
    m.fit(train[feats], train[Y].values)
    pred = m.predict(test[feats]).astype(np.float32)
    return (pred, m) if return_model else pred


# ---------------------------------------------------------------- LOSO runner

def oof_path(regime, cfg, learner):
    return _p("oof", f"{regime}_{cfg}_{learner}.npy")


def run_loso(od: OrenData, regime: str, cfg: str, learner: str, feats=None, log=print, force=False):
    """Out-of-fold predictions for every row of the regime table (each row is
    a test row in exactly one fold: the fold of its target station)."""
    path = oof_path(regime, cfg, learner)
    if os.path.exists(path) and not force:
        return np.load(path)
    df = od.table(regime)
    feats = feats or configs(regime)[cfg]
    pred = np.full(len(df), np.nan, dtype=np.float32)
    imps, t0 = [], time.time()
    for q, tr, te in od.folds(regime):
        p, m = fit_predict(learner, df.iloc[tr], df.iloc[te], feats, return_model=True)
        pred[te] = p
        imps.append(pd.DataFrame({"fold": q, "feature": feats, "importance": builtin_importance(m, learner, feats)}))
    assert not np.isnan(pred).any(), "some rows got no out-of-fold prediction"
    np.save(path, pred)
    pd.concat(imps).to_parquet(_p("importance", f"{regime}_{cfg}_{learner}.parquet"))
    log(f"loso done {regime} {cfg} {learner}  {time.time() - t0:.0f}s", flush=True)
    return pred


def load_oof(od: OrenData, regime: str, cfgs=CONFIGS, learners=LEARNERS) -> pd.DataFrame:
    """Regime table (key columns) + one prediction column per cfg/learner,
    named '<cfg>|<learner>'; B0 is a single column 'B0' (= 0)."""
    df = od.table(regime)
    keep = [TIME, "t", "hour", "i", "j", Y, "T_i", "T_j", "dist_m", "windspeed_10m"]
    out = df[keep].copy()
    for cfg in cfgs:
        if cfg == "B0":
            out["B0"] = np.float32(0.0)
            continue
        for lr in learners:
            if os.path.exists(oof_path(regime, cfg, lr)):
                out[f"{cfg}|{lr}"] = np.load(oof_path(regime, cfg, lr))
    out["regime"] = regime
    return out


# ---------------------------------------------------------------- metrics

def pooled(err: np.ndarray) -> dict:
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}


def per_station(df: pd.DataFrame, col: str, station="i") -> pd.DataFrame:
    e = df[col] - df[Y]
    g = pd.DataFrame({"st": df[station], "e": e, "e2": e ** 2, "ae": e.abs()}).groupby("st")
    return pd.DataFrame({"RMSE": np.sqrt(g["e2"].mean()), "MAE": g["ae"].mean(), "MBE": g["e"].mean(),
                         "n": g.size()})


def station_bootstrap_pooled(df: pd.DataFrame, cols: list[str], n_boot=2000, seed=SEED) -> pd.DataFrame:
    """95% CI of pooled RMSE by resampling target stations (the independent
    unit), and of the RMSE difference between the first column and the others."""
    st = df["i"].values
    ids, inv = np.unique(st, return_inverse=True)
    n = np.bincount(inv).astype(float)
    sse = {c: np.bincount(inv, weights=(df[c].values - df[Y].values).astype(float) ** 2) for c in cols}
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(n_boot)])
    boot = {c: np.sqrt((w @ sse[c]) / (w @ n)) for c in cols}
    rows = []
    for c in cols:
        r = {"model": c, "RMSE": float(np.sqrt(sse[c].sum() / n.sum())),
             "ci_low": float(np.quantile(boot[c], 0.025)), "ci_high": float(np.quantile(boot[c], 0.975))}
        if c != cols[0]:
            dlt = boot[cols[0]] - boot[c]
            r[f"diff_vs_{cols[0]}"] = float(np.sqrt(sse[cols[0]].sum() / n.sum()) - r["RMSE"])
            r["diff_ci_low"], r["diff_ci_high"] = float(np.quantile(dlt, 0.025)), float(np.quantile(dlt, 0.975))
        rows.append(r)
    return pd.DataFrame(rows)


def neighbour_aggregate(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Oren's next stage: T_hat_q,t = sum_j w_qj (T_j,t + dT_hat_qj,t), with equal
    and inverse-distance weights. Returns one row per (station q, hour)."""
    est = df["T_j"].astype(float) + df[col].astype(float)
    w = 1.0 / df["dist_m"].astype(float)
    g = pd.DataFrame({"q": df["i"], "t": df["t"], "T_q": df["T_i"].astype(float),
                      "est": est, "w": w, "we": w * est}).groupby(["q", "t"])
    out = pd.DataFrame({"T_q": g["T_q"].first(), "equal": g["est"].mean(),
                        "idw": g["we"].sum() / g["w"].sum(), "n_ref": g.size()}).reset_index()
    return out


def wind_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Oren's bins (<2, 2-4, >=4 m/s) and equal-size terciles of the regime's hours."""
    w = df["windspeed_10m"].values
    hours = df.drop_duplicates("t")["windspeed_10m"].values
    q1, q2 = np.quantile(hours, [1 / 3, 2 / 3])
    oren = np.where(w < 2, "low (<2 m/s)", np.where(w < 4, "mid (2-4 m/s)", "high (>=4 m/s)"))
    terc = np.where(w < q1, f"T1 (<{q1:.1f})", np.where(w < q2, f"T2 ({q1:.1f}-{q2:.1f})", f"T3 (>={q2:.1f})"))
    return pd.DataFrame({"oren_bin": oren, "tercile": terc}, index=df.index)


def save_json(obj, *parts):
    with open(_p(*parts), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
