"""Orchestration for notebook 14 (feature importance + selection, dev only).
Cached under data/results/pairs/selection/; scripts/run_pairs_select.py
pre-computes everything."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

import feature_selection as fs
import pair_experiment as pe
import pair_models as pm
from pair_features import TARGET, all_features

SEL = f"{pe.RESULTS}/selection"
SEEDS = [0, 1, 2]
ELIM_SUBSAMPLE = 0.5      # training-row subsample per refit during elimination (compute budget)
ELIM_REPEATS = 2          # permutation repeats per cluster during elimination
SELECTED_PATH = f"{pe.RESULTS}/selected_features.json"


def _p(name):
    os.makedirs(SEL, exist_ok=True)
    return f"{SEL}/{name}"


def _cached(path, fn):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def fold_tables(ctx, period):
    """Fresh (uncached) fold tables for one period: [(train, test)] x 9."""
    out = []
    for fold in ctx.folds:
        trn = ctx.pb.build(fold["train_pairs"], period)
        tst = ctx.pb.build(fold["test_pairs"], period)
        out.append((trn, tst))
    return out


def clusters(ctx, period, tables=None):
    def run():
        t = tables or fold_tables(ctx, period)
        df = pd.concat([t[0][0], t[0][1]], ignore_index=True)
        return fs.correlation_clusters(df, all_features(period), threshold=0.8)
    return _cached(_p(f"clusters_{period}.pkl"), run)


def importance(ctx, period, model, tables, cl, n_repeats):
    """Grouped permutation importance (with probes) on the 9 outer folds,
    full training rows, tuned params. For XGB also mean |SHAP| per feature."""
    def run():
        feats = all_features(period)
        tp = fs.add_probes(tables, seed=0)
        fitted, _ = fs._fit_all(tp, feats + fs.PROBES, model, pe.tuned_params(model, period))
        allc = {**cl, **{p: [p] for p in fs.PROBES}}
        imp = fs.permutation_importance(tp, fitted, feats + fs.PROBES, allc, n_repeats, seed=0)
        out = {"perm": imp, "summary": fs.summarize_importance(imp)}
        if model == "xgb":
            import shap
            rows = []
            for k, ((trn, tst), (mdl, prep)) in enumerate(zip(tp, fitted), start=1):
                s = tst.sample(min(3000, len(tst)), random_state=k)
                sv = shap.TreeExplainer(mdl).shap_values(prep.transform(s[feats + fs.PROBES]))
                rows.append(pd.Series(np.abs(sv).mean(0), index=feats + fs.PROBES, name=k))
            out["shap"] = pd.concat(rows, axis=1).mean(1).sort_values(ascending=False)
        return out
    return _cached(_p(f"importance_{model}_{period}.pkl"), run)


def tabnet_builtin(period, cl):
    """TabNet's attention-mask importance from the main run (notebook 13),
    averaged over folds and summed within clusters."""
    fr = [pd.read_parquet(f"{pe.RESULTS}/builtin_imp_tabnet_{period}_f{k}.parquet") for k in range(1, 10)]
    imp = pd.concat(fr).groupby("feature")["importance"].mean()
    return pd.Series({n: imp.reindex(c).sum() for n, c in cl.items()}).sort_values(ascending=False)


def elimination(ctx, period, seed, tables, cl):
    def run():
        return fs.backward_elimination(tables, cl, "xgb", pe.tuned_params("xgb", period),
                                       n_repeats=ELIM_REPEATS, seed=seed, subsample=ELIM_SUBSAMPLE,
                                       log=lambda m: print(period, m, flush=True))
    return _cached(_p(f"elim_{period}_seed{seed}.pkl"), run)


def agreement_table(xgb_sum, rf_sum, tab_imp, cl):
    """Rank of each cluster in each model; 'robust' = in the top half for at
    least 2 of the 3 models."""
    names = list(cl)
    r = pd.DataFrame({
        "xgb_perm": xgb_sum["mean"].reindex(names),
        "rf_perm": rf_sum["mean"].reindex(names),
        "tabnet_mask": tab_imp.reindex(names),
    })
    ranks = r.rank(ascending=False)
    top = (ranks <= len(names) / 2).sum(axis=1)
    r["n_models_top_half"] = top
    r["robust"] = top >= 2
    return r.sort_values("xgb_perm", ascending=False)


def select(ctx, period):
    """Final list = clusters chosen in >= 2 of 3 elimination seeds."""
    cl = clusters(ctx, period)
    res = [pickle.load(open(_p(f"elim_{period}_seed{s}.pkl"), "rb")) for s in SEEDS]
    keep, votes = fs.stable_selection(res, cl, min_votes=2)
    feats = [f for n in keep for f in cl[n]]
    return keep, feats, votes


def write_selected(ctx):
    """Write-once: the frozen feature lists used by notebook 15 and the
    attention model."""
    if os.path.exists(SELECTED_PATH):
        return json.load(open(SELECTED_PATH))
    out = {}
    for period in pe.PERIODS:
        _, feats, _ = select(ctx, period)
        out[period] = feats
    json.dump(out, open(SELECTED_PATH, "w"), indent=1)
    return out


def run_model_on_folds(ctx, model, period, feats, name, tables=None):
    """Any model on the 9 outer folds with a given feature list; mean/IDW/
    nearest aggregation. Used to confirm the reduced set."""
    path = _p(f"confirm_{name}_{model}_{period}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    tables = tables or fold_tables(ctx, period)
    out = []
    for fold, (trn, tst) in zip(ctx.folds, tables):
        t = tst.copy()
        t["pred"] = pm.fit_predict(model, trn, t, feats, pe.tuned_params(model, period))
        a = pm.aggregate(t)
        a["fold"] = fold["fold"]
        out.append(a[["target", "edt_datetime", TARGET, "n_partners", "mean", "idw", "nearest", "fold"]])
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(path)
    print("confirm done", name, model, period, flush=True)
    return res
