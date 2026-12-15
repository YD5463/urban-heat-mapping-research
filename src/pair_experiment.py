"""Experiment runner for notebooks 13-15 (Durham pairs experiment).

All heavy results are cached under data/results/pairs/ (paths relative to
notebooks/, like the rest of the project), so notebooks re-run quickly and
scripts/run_pairs_dev.py can pre-compute them in the background.
"""
from __future__ import annotations

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd

from pair_features import (PairBuilder, TARGET, TIME, all_features, feature_groups, pair_id,
                           sensor_folds, pair_split_folds, assert_pair_no_leakage,
                           get_or_create_splits, GEOMETRY, PARTNER_DYN, STATIC_SOURCE, static_names)
import pair_models as pm
from urbansense_common import (load_data, sensor_level_split, split_day_night, fit_xgb, SENSOR_INFO_PATH,
                               X_NAMES_AT_DAY, X_NAMES_AT_NIGHT, XGB_PARAMS_DAY, XGB_PARAMS_NIGHT)

RESULTS = "../data/results/pairs"
SPLITS_PATH = f"{RESULTS}/splits.json"
PERIODS = ["day", "night"]
MODELS = ["ridge", "xgb", "rf", "tabnet"]
TRUST_MODELS = {"ridge", "xgb", "rf"}  # TabNet: trust aggregation skipped (3 extra fits per fold)
N_TRIALS = {"xgb": 20, "rf": 10, "tabnet": 6}


class Ctx:
    """Loads data once and memoizes pair tables."""

    def __init__(self):
        self.data = load_data(geo=True)
        self.info = pd.read_csv(SENSOR_INFO_PATH)
        self.pb = PairBuilder(self.data, self.info)
        tr, lb = sensor_level_split(self.data)
        self.splits = get_or_create_splits(SPLITS_PATH, self.data, tr, lb)
        self.folds = sensor_folds(self.splits)
        self.strata = self.data.groupby("Sensor_ID")["strata"].first()
        self.strata.index = self.strata.index.astype(int)
        self._cache = {}

    def table(self, pairs, period, key=None):
        k = (key, period) if key else None
        if k and k in self._cache:
            return self._cache[k]
        t = self.pb.build(pairs, period)
        if k:
            self._cache[k] = t
        return t

    def fold_tables(self, fold, period):
        trn = self.table(fold["train_pairs"], period, key=("trn", fold["fold"]))
        tst = self.table(fold["test_pairs"], period, key=("tst", fold["fold"]))
        assert_pair_no_leakage(trn, tst, fold["test_sensors"], self.splits)
        return trn, tst


def _path(name):
    os.makedirs(RESULTS, exist_ok=True)
    return f"{RESULTS}/{name}"


def _inner_groups(sensors, k=3):
    s = sorted(sensors)
    return [s[i::k] for i in range(k)]


def _inner_split(ctx, S, g):
    """Train pairs inside S\\g; test pairs (t in g, s in S\\g) in frozen direction."""
    rest = [s for s in S if s not in g]
    d = ctx.splits["directions"]
    trp = [tuple(d[pair_id(a, b)]) for a, b in combinations(rest, 2)]
    tep = [(t, s) for t in g for s in rest if tuple(d[pair_id(t, s)]) == (t, s)]
    return trp, tep


# ---------------------------------------------------------------- tuning

def tune(ctx, model, period, force=False):
    """Random search on 3 inner sensor folds of the dev set (groups of outer
    folds {1-3},{4-6},{7-9}); score = mean over inner folds of the median
    per-sensor RMSE of mean-aggregated predictions."""
    path = _path(f"tune_{model}_{period}.json")
    if os.path.exists(path) and not force:
        return json.load(open(path))
    feats = all_features(period)
    outer = {int(s): k for s, k in ctx.splits["outer_fold"].items()}
    dev = sorted(outer)
    inner = [[s for s in dev if outer[s] in grp] for grp in ([1, 2, 3], [4, 5, 6], [7, 8, 9])]
    tables = []
    for g in inner:
        trp, tep = _inner_split(ctx, dev, g)
        tables.append((ctx.pb.build(trp, period), ctx.pb.build(tep, period)))
    trials = []
    for params in pm.sample_params(model, N_TRIALS[model]):
        scores = []
        for trn, tst in tables:
            tst = tst.copy()
            tst["pred"] = pm.fit_predict(model, trn, tst, feats, params)
            scores.append(pm.median_rmse(pm.aggregate(tst), "mean"))
        trials.append({"params": params, "score": float(np.mean(scores))})
        print(model, period, round(trials[-1]["score"], 4), params, flush=True)
    best = min(trials, key=lambda t: t["score"])
    out = {"best": best["params"], "best_score": best["score"], "trials": trials}
    json.dump(out, open(path, "w"), indent=1, default=str)
    return out


def tuned_params(model, period):
    if model == "ridge":
        return {}
    path = _path(f"tune_{model}_{period}.json")
    return json.load(open(path))["best"] if os.path.exists(path) else {}


# ---------------------------------------------------------------- main run

def _oof_trust(ctx, model, fold, period, feats, params):
    """Out-of-fold pair errors on the TRAINING sensors only (3 inner groups),
    used to fit the trust model for aggregation."""
    oofs = []
    for g in _inner_groups(fold["train_sensors"]):
        trp, tep = _inner_split(ctx, fold["train_sensors"], g)
        trn, tst = ctx.pb.build(trp, period), ctx.pb.build(tep, period)
        tst["pred"] = pm.fit_predict(model, trn, tst, feats, params)
        oofs.append(tst)
    return pm.fit_trust_model(pd.concat(oofs, ignore_index=True))


def b1_predictions(ctx, fold, period):
    day, night = split_day_night(ctx.data)
    df = day if period == "day" else night
    xn = X_NAMES_AT_DAY if period == "day" else X_NAMES_AT_NIGHT
    hp = XGB_PARAMS_DAY if period == "day" else XGB_PARAMS_NIGHT
    res = fit_xgb(df, TARGET, xn, hp, fold["train_sensors"], fold["test_sensors"])
    out = df.loc[res["test_mask"], ["Sensor_ID", TIME]].copy()
    out.columns = ["target", TIME]
    out["target"] = out["target"].astype(int)
    out["B1"] = res["pred_test"]
    return out


def run_main(ctx, models=MODELS, force=False):
    """Returns (pair-level predictions, sensor-hour aggregated predictions),
    over all 9 outer folds and both periods. Cached per (model, fold, period)."""
    pair_rows, agg_rows = [], []
    for period in PERIODS:
        feats = all_features(period)
        for fold in ctx.folds:
            k = fold["fold"]
            trn, tst = ctx.fold_tables(fold, period)
            keep = ["target", "partner", "pair_id", TIME, TARGET, "dist_m", "upwind_cos",
                    "delev", "dNDVI", "dSVF", "hour_sin", "hour_cos"]
            base = tst[keep].copy()
            aggs = None
            for model in models:
                path = _path(f"pred_{model}_{period}_f{k}.parquet")
                if os.path.exists(path) and not force:
                    pr = pd.read_parquet(path)
                else:
                    params = tuned_params(model, period)
                    pred, mdl, prep = pm.fit_predict(model, trn, tst, feats, params, return_model=True)
                    t2 = tst.copy()
                    t2["pred"] = pred
                    trust = _oof_trust(ctx, model, fold, period, feats, params) if model in TRUST_MODELS else None
                    a = pm.aggregate(t2, trust_model=trust)
                    train_pred = mdl.predict(prep.transform(trn[feats]))
                    pr = a.rename(columns={m: f"{model}__{m}" for m in pm.AGG_METHODS if m in a.columns})
                    pd.DataFrame({"pred": pred}).to_parquet(_path(f"pairpred_{model}_{period}_f{k}.parquet"))
                    pd.DataFrame({"train_rmse": [float(np.sqrt(np.mean((train_pred - trn[TARGET].values) ** 2)))]}) \
                        .to_parquet(_path(f"trainrmse_{model}_{period}_f{k}.parquet"))
                    if hasattr(mdl, "feature_importances_"):
                        pd.DataFrame({"feature": feats, "importance": np.asarray(mdl.feature_importances_)}) \
                            .to_parquet(_path(f"builtin_imp_{model}_{period}_f{k}.parquet"))
                    pr.to_parquet(path)
                    print("done", model, period, "fold", k, flush=True)
                base[model] = pd.read_parquet(_path(f"pairpred_{model}_{period}_f{k}.parquet"))["pred"].values
                cols = [c for c in pr.columns if c.startswith(f"{model}__")]
                aggs = pr if aggs is None else aggs.merge(pr[["target", TIME] + cols], on=["target", TIME])
            b1p = _path(f"pred_B1_{period}_f{k}.parquet")
            if os.path.exists(b1p) and not force:
                b1 = pd.read_parquet(b1p)
            else:
                b1 = b1_predictions(ctx, fold, period)
                b1.to_parquet(b1p)
            aggs = aggs.merge(b1, on=["target", TIME], how="left")
            aggs["Z0"] = 0.0
            aggs["period"], aggs["fold"] = period, k
            base["period"], base["fold"] = period, k
            agg_rows.append(aggs)
            pair_rows.append(base)
    return pd.concat(pair_rows, ignore_index=True), pd.concat(agg_rows, ignore_index=True)


# ---------------------------------------------------------------- statistics

def holm(pvals: pd.Series) -> pd.Series:
    order = pvals.sort_values()
    m = len(order)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(order.items()):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return pd.Series(adj).reindex(pvals.index)


def summary_table(agg: pd.DataFrame, pred_cols, refs=("Z0", "B1")):
    from spatial_cv import sensor_bootstrap_ci
    from scipy.stats import wilcoxon
    rows = []
    for period, a in agg.groupby("period"):
        a = a.dropna(subset=list(refs))
        ps = {c: pm.per_sensor(a, c) for c in list(pred_cols) + list(refs)}
        mse = {c: ((a[c] - a[TARGET]) ** 2).groupby(a["target"]).mean() for c in ps}
        for c in pred_cols + list(refs):
            ci = sensor_bootstrap_ci(ps[c]["RMSE"])
            r = {"period": period, "model": c, "median_RMSE": ci["median"], "ci_low": ci["ci_low"],
                 "ci_high": ci["ci_high"], "median_MAE": ps[c]["MAE"].median(), "median_MBE": ps[c]["MBE"].median(),
                 "n_sensors": len(ps[c])}
            for ref in refs:
                r[f"skill_vs_{ref}"] = float(1 - (mse[c] / mse[ref]).median())
                if c != ref:
                    r[f"p_vs_{ref}"] = float(wilcoxon(ps[c]["RMSE"], ps[ref]["RMSE"]).pvalue)
            rows.append(r)
    out = pd.DataFrame(rows)
    for ref in refs:
        col = f"p_vs_{ref}"
        for period in out["period"].unique():
            m = (out["period"] == period) & out[col].notna()
            out.loc[m, f"p_holm_vs_{ref}"] = holm(out.loc[m, col]).values
    return out


# ---------------------------------------------------------------- variants (P-XGB)

def run_variant(ctx, name, period, transform=None, features=None, test_filter=None,
                time_split=False, force=False):
    """Re-runs P-XGB (tuned params, mean + IDW aggregation) over the 9 sensor
    folds with a modification: `transform(trn, tst, rng) -> (trn, tst)`
    (negative controls), a feature subset, a test-time partner filter
    (buffered test), or a July->August time split."""
    path = _path(f"variant_{name}_{period}.parquet")
    if os.path.exists(path) and not force:
        return pd.read_parquet(path)
    feats = features or all_features(period)
    params = tuned_params("xgb", period)
    rng = np.random.default_rng(42)
    out = []
    for fold in ctx.folds:
        trn, tst = ctx.fold_tables(fold, period)
        trn, tst = trn.copy(), tst.copy()
        if time_split:
            trn = trn[trn[TIME].dt.month == 7]
            tst = tst[tst[TIME].dt.month == 8]
        if transform is not None:
            trn, tst = transform(trn, tst, rng)
        if test_filter is not None:
            tst = test_filter(tst)
            if len(tst) == 0:
                continue
        tst["pred"] = pm.fit_predict("xgb", trn, tst, feats, params)
        a = pm.aggregate(tst)
        a["fold"] = fold["fold"]
        out.append(a[["target", TIME, TARGET, "n_partners", "mean", "idw", "nearest", "fold"]])
    res = pd.concat(out, ignore_index=True)
    res["period"] = period
    res.to_parquet(path)
    print("variant done", name, period, flush=True)
    return res


# negative-control transforms ------------------------------------------------

def ctrl_time_shuffle(trn, tst, rng):
    """Partner's dT_P (and history) taken from a random other hour of the SAME partner."""
    for df in (trn, tst):
        for p, idx in df.groupby("partner").groups.items():
            perm = rng.permutation(len(idx))
            df.loc[idx, PARTNER_DYN] = df.loc[idx, PARTNER_DYN].values[perm]
    return trn, tst


def ctrl_geometry_shuffle(trn, tst, rng):
    for df in (trn, tst):
        perm = rng.permutation(len(df))
        df[GEOMETRY] = df[GEOMETRY].values[perm]
    return trn, tst


def ctrl_partner_identity(trn, tst, rng):
    """Partner site features (G2) replaced by those of a random other training
    sensor; differences (G3) recomputed accordingly."""
    names = list(STATIC_SOURCE)
    site = pd.concat([trn.groupby("target")[names].first(), trn.groupby("partner")[[f"{s}_P" for s in names]]
                      .first().set_axis(names, axis=1)]).groupby(level=0).first()
    ids = site.index.values
    fake = dict(zip(ids, rng.permutation(ids)))
    for df in (trn, tst):
        rep = site.loc[df["partner"].map(fake).values]
        for s in names:
            df[f"{s}_P"] = rep[s].values
            df[f"d{s}"] = df[s].values - rep[s].values
    return trn, tst


def ctrl_label_permutation(trn, tst, rng):
    """Training targets replaced by a different training sensor's delta_t at
    the same hour (sensor-level permutation); test labels untouched."""
    wide = trn.pivot_table(index=TIME, columns="target", values=TARGET)
    ids = wide.columns.values
    perm = dict(zip(ids, rng.permutation(ids)))
    vals = wide.stack()
    lookup = {(t, s): v for (t, s), v in vals.items()}
    new = [lookup.get((t, perm[s]), np.nan) for t, s in zip(trn[TIME], trn["target"])]
    trn = trn.assign(**{TARGET: new}).dropna(subset=[TARGET])
    return trn, tst


CONTROLS = {
    "ctrl_time_shuffle": ctrl_time_shuffle,
    "ctrl_geometry_shuffle": ctrl_geometry_shuffle,
    "ctrl_partner_identity": ctrl_partner_identity,
    "ctrl_label_permutation": ctrl_label_permutation,
}


def ablation_sets(period):
    g = feature_groups(period)
    return {
        "A_X_only (G0+G1)": g["G0_meteo"] + g["G1_static_X"],
        "B_+partner_dT (G4)": g["G0_meteo"] + g["G1_static_X"] + g["G4_partner_dT"],
        "C_+geometry (G5)": g["G0_meteo"] + g["G1_static_X"] + g["G4_partner_dT"] + g["G5_geometry"],
        "D_full (+G2,G3)": all_features(period),
    }


def buffered_filter(radius_m):
    return lambda tst: tst[tst["dist_m"] > radius_m]


def run_pair_split(ctx, period, force=False):
    """Memorization check: P-XGB on pair-level folds of the dev pairs."""
    path = _path(f"pairsplit_{period}.parquet")
    if os.path.exists(path) and not force:
        return pd.read_parquet(path)
    feats = all_features(period)
    params = tuned_params("xgb", period)
    out = []
    for f in pair_split_folds(ctx.splits):
        trn, tst = ctx.pb.build(f["train_pairs"], period), ctx.pb.build(f["test_pairs"], period)
        assert_pair_no_leakage(trn, tst, None, ctx.splits)
        tst["pred"] = pm.fit_predict("xgb", trn, tst, feats, params)
        tst["fold"] = f["fold"]
        out.append(tst[["target", "partner", "pair_id", TIME, TARGET, "pred", "fold"]])
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(path)
    return res
