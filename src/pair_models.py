"""Models, fold runner and aggregation for the Durham pairs experiment.

Every model sees exactly the same preprocessed matrix: median imputation (fit
on the fold's training rows only) followed by standardization (also fit on
training rows only). XGBoost/RF are scale-invariant, so the scaling only
matters for Ridge and TabNet, but using one pipeline keeps the comparison fair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from pair_features import TARGET, TIME

N_JOBS = 12
TABNET_THREADS = 16

DEFAULT_PARAMS = {
    "ridge": dict(alpha=10.0),
    "xgb": dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.7, min_child_weight=20, reg_lambda=10.0),
    "rf": dict(n_estimators=200, max_depth=None, min_samples_leaf=50, max_features=0.4,
               max_samples=0.2),
    "tabnet": dict(n_d=16, n_a=16, n_steps=4, gamma=1.5, lambda_sparse=1e-4, lr=2e-2,
                   max_epochs=40, patience=5, batch_size=16384, virtual_batch_size=2048),
}

# random-search spaces (section 2 of the plan)
SEARCH_SPACE = {
    "xgb": dict(n_estimators=[200, 400, 800], max_depth=[3, 4, 6, 8], learning_rate=[0.02, 0.05, 0.1],
                subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.4, 0.6, 0.8, 1.0],
                min_child_weight=[5, 20, 50, 100], reg_lambda=[1.0, 10.0, 50.0]),
    "rf": dict(n_estimators=[200], max_depth=[8, 12, 20, None], min_samples_leaf=[20, 50, 100, 200],
               max_features=[0.2, 0.4, 0.6, 1.0], max_samples=[0.1, 0.2, 0.3]),
    "tabnet": dict(n_d=[8, 16, 32], n_a=[8, 16, 32], n_steps=[3, 4, 5], gamma=[1.2, 1.5, 2.0],
                   lambda_sparse=[1e-5, 1e-4, 1e-3], lr=[1e-2, 2e-2, 4e-2], max_epochs=[40], patience=[5],
                   batch_size=[16384], virtual_batch_size=[2048]),
}


def sample_params(model: str, n: int, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    space = SEARCH_SPACE[model]
    out = [dict(DEFAULT_PARAMS[model])]
    while len(out) < n:
        p = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if p not in out:
            out.append(p)
    return out


class Prep:
    """Median imputation + standardization, fit on training rows only."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.med = X.median()
        Xf = X.fillna(self.med)
        self.mu = Xf.mean()
        self.sd = Xf.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols].fillna(self.med)
        return ((X - self.mu) / self.sd).values.astype(np.float32)


class _TabNet:
    def __init__(self, **p):
        self.p = p

    def fit(self, X, y, groups=None):
        import torch
        from pytorch_tabnet.tab_model import TabNetRegressor
        torch.set_num_threads(TABNET_THREADS)
        p = dict(self.p)
        self.m = TabNetRegressor(n_d=p["n_d"], n_a=p["n_a"], n_steps=p["n_steps"], gamma=p["gamma"],
                                 lambda_sparse=p["lambda_sparse"], seed=42, verbose=0,
                                 optimizer_params=dict(lr=p["lr"]),
                                 scheduler_fn=torch.optim.lr_scheduler.StepLR,
                                 scheduler_params=dict(step_size=10, gamma=0.7))
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        # early stopping on held-out *sensors* (never on random rows of the same sensors)
        if groups is not None:
            rng = np.random.default_rng(42)
            ug = np.unique(groups)
            val_g = rng.choice(ug, size=max(1, len(ug) // 8), replace=False)
            va = np.isin(groups, val_g)
        else:
            va = np.random.default_rng(42).random(len(y)) < 0.1
        self.m.fit(X[~va], y[~va], eval_set=[(X[va], y[va])], eval_metric=["rmse"],
                   max_epochs=p["max_epochs"], patience=p["patience"], batch_size=p["batch_size"],
                   virtual_batch_size=p["virtual_batch_size"], drop_last=False)
        return self

    def predict(self, X):
        return self.m.predict(X).ravel()

    @property
    def feature_importances_(self):
        return self.m.feature_importances_


def make_model(name: str, params: dict | None = None):
    p = dict(DEFAULT_PARAMS[name])
    if params:
        p.update(params)
    if name == "ridge":
        return Ridge(**p)
    if name == "xgb":
        return XGBRegressor(**{"objective": "reg:squarederror", "tree_method": "hist", "random_state": 42,
                               "n_jobs": N_JOBS, **p})
    if name == "rf":
        return RandomForestRegressor(**{"random_state": 42, "n_jobs": N_JOBS, **p})
    if name == "tabnet":
        return _TabNet(**p)
    raise ValueError(name)


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                params: dict | None = None, return_model: bool = False):
    prep = Prep().fit(train[features])
    Xtr, Xte = prep.transform(train[features]), prep.transform(test[features])
    model = make_model(name, params)
    if name == "tabnet":
        model.fit(Xtr, train[TARGET].values, groups=train["target"].values)
    else:
        model.fit(Xtr, train[TARGET].values)
    pred = model.predict(Xte)
    if return_model:
        return pred, model, prep
    return pred


# ---------------------------------------------------------------- aggregation

TRUST_FEATURES = ["dist_m", "log_dist", "upwind_cos", "hour_sin", "hour_cos", "windspeed_10m",
                  "surface_net_thermal_radiation_hourly", "dT_P"]


def trust_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[[c for c in TRUST_FEATURES if c in df.columns]].copy()
    for c in ["dNDVI", "dSVF", "delev", "dtpi_500", "dNDBI"]:
        if c in df.columns:
            out[f"abs_{c}"] = df[c].abs()
    return out


def fit_trust_model(oof: pd.DataFrame):
    """XGB predicting |pair error| from pair descriptors; trained on
    out-of-fold errors of *training* pairs only."""
    X = trust_features(oof)
    m = XGBRegressor(objective="reg:squarederror", tree_method="hist", n_estimators=200, max_depth=4,
                     learning_rate=0.05, min_child_weight=50, subsample=0.8, random_state=42, n_jobs=N_JOBS)
    m.fit(X.values, np.abs(oof["pred"].values - oof[TARGET].values))
    return m


def aggregate(test: pd.DataFrame, pred_col: str = "pred", trust_model=None) -> pd.DataFrame:
    """Combine per-partner predictions into one prediction per (target, hour)
    with four rules: mean, IDW (1/d), trust-weighted (1/err_hat^2), nearest."""
    df = test[["target", TIME, TARGET, "dist_m", pred_col]].copy()
    df["w_idw"] = 1.0 / df["dist_m"]
    if trust_model is not None:
        err = np.clip(trust_model.predict(trust_features(test).values), 0.05, None)
        df["w_trust"] = 1.0 / err ** 2
    g = df.groupby(["target", TIME], sort=False)
    out = g[TARGET].first().to_frame()
    out["n_partners"] = g.size()
    out["mean"] = g[pred_col].mean()
    df["_pw"] = df[pred_col] * df["w_idw"]
    out["idw"] = g["_pw"].sum() / g["w_idw"].sum()
    if trust_model is not None:
        df["_pt"] = df[pred_col] * df["w_trust"]
        out["trust"] = g["_pt"].sum() / g["w_trust"].sum()
    idx = df.groupby(["target", TIME], sort=False)["dist_m"].idxmin()
    out["nearest"] = df.loc[idx].set_index(["target", TIME])[pred_col]
    return out.reset_index()


AGG_METHODS = ["mean", "idw", "trust", "nearest"]


# ---------------------------------------------------------------- metrics

def per_sensor(agg: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    r = agg[pred_col] - agg[TARGET]
    g = r.groupby(agg["target"])
    return pd.DataFrame({"RMSE": np.sqrt((r ** 2).groupby(agg["target"]).mean()),
                         "MAE": r.abs().groupby(agg["target"]).mean(),
                         "MBE": g.mean(), "n": g.size()})


def median_rmse(agg: pd.DataFrame, pred_col: str) -> float:
    return float(per_sensor(agg, pred_col)["RMSE"].median())
