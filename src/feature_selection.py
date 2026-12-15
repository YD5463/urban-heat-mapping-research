"""Feature importance and selection on HELD-OUT sensors (plan section 5).

Works on a list of fold tables [(train_df, test_df), ...] whose test rows
belong to sensors unseen in training, so every importance number here is
"how much does this feature help predict an unseen sensor", not "how much
does the model use it on training data".

Steps: correlation clusters -> grouped permutation importance (+ random
probe features as a noise floor) -> backward elimination with the
one-standard-error rule -> stability across seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import pair_models as pm
from pair_features import TARGET

PROBE_ROW = ["probe_row_1", "probe_row_2", "probe_row_3"]
PROBE_SENSOR = ["probe_sensor_X", "probe_sensor_P"]
PROBES = PROBE_ROW + PROBE_SENSOR


# ---------------------------------------------------------------- clusters

def correlation_clusters(df: pd.DataFrame, features: list[str], threshold: float = 0.8,
                         n_sample: int = 50_000, seed: int = 0) -> dict[str, list[str]]:
    """Hierarchical clustering on 1-|Spearman rho| (average linkage); features
    with |rho| > threshold end up together. Cluster name = its members joined."""
    sub = df[features].sample(min(n_sample, len(df)), random_state=seed)
    rho = sub.rank().corr().abs().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(rho, 1.0)
    dist = squareform(1 - rho, checks=False)
    labels = fcluster(linkage(dist, method="average"), t=1 - threshold, criterion="distance")
    clusters: dict[str, list[str]] = {}
    for lab in np.unique(labels):
        members = [f for f, l in zip(features, labels) if l == lab]
        clusters["+".join(members)] = members
    return clusters


# ---------------------------------------------------------------- probes

def add_probes(tables, seed: int = 0):
    """3 per-row noise columns, and 2 per-sensor random constants (one keyed on
    the target, one on the partner) that mimic a static feature carrying no
    physics, only sensor identity."""
    rng = np.random.default_rng(seed)
    ids = set()
    for trn, tst in tables:
        ids |= set(trn["target"]) | set(trn["partner"]) | set(tst["target"]) | set(tst["partner"])
    const = {s: rng.normal() for s in sorted(ids)}
    const2 = {s: rng.normal() for s in sorted(ids)}
    out = []
    for trn, tst in tables:
        trn, tst = trn.copy(), tst.copy()
        for df in (trn, tst):
            for c in PROBE_ROW:
                df[c] = rng.normal(size=len(df)).astype(np.float32)
            df["probe_sensor_X"] = df["target"].map(const).astype(np.float32)
            df["probe_sensor_P"] = df["partner"].map(const2).astype(np.float32)
        out.append((trn, tst))
    return out


# ---------------------------------------------------------------- core

def _fit_all(tables, feats, model, params, subsample=None, seed=0):
    fitted, aggs = [], []
    rng = np.random.default_rng(seed)
    for trn, tst in tables:
        if subsample:
            trn = trn.iloc[np.sort(rng.choice(len(trn), int(subsample * len(trn)), replace=False))]
        p = dict(params or {})
        if model in ("xgb", "rf"):
            p["random_state"] = seed
        pred, mdl, prep = pm.fit_predict(model, trn, tst, feats, p, return_model=True)
        t = tst.copy()
        t["pred"] = pred
        aggs.append(pm.aggregate(t))
        fitted.append((mdl, prep))
    return fitted, pd.concat(aggs, ignore_index=True)


def _score(agg) -> pd.Series:
    return pm.per_sensor(agg, "mean")["RMSE"]


def boot_se_median(x: pd.Series, n_boot: int = 2000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    v = x.values
    return float(np.std(np.median(rng.choice(v, (n_boot, len(v))), axis=1)))


def permutation_importance(tables, fitted, feats, clusters: dict, n_repeats: int = 5, seed: int = 0):
    """For each fold and cluster: permute the cluster's columns jointly on the
    test rows, re-predict, re-aggregate per sensor, and record the increase in
    mean per-sensor RMSE of that fold's test sensors."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, ((trn, tst), (mdl, prep)) in enumerate(zip(tables, fitted), start=1):
        X = prep.transform(tst[feats])
        base_t = tst[["target", "edt_datetime", TARGET, "dist_m"]].copy()
        base_t["pred"] = mdl.predict(X)
        base = _score(pm.aggregate(base_t)).mean()
        for name, cols in clusters.items():
            idx = [feats.index(c) for c in cols if c in feats]
            if not idx:
                continue
            for r in range(n_repeats):
                Xp = X.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, idx] = Xp[perm][:, idx]
                t = base_t.copy()
                t["pred"] = mdl.predict(Xp)
                rows.append({"fold": k, "cluster": name, "repeat": r,
                             "delta_rmse": _score(pm.aggregate(t)).mean() - base})
    return pd.DataFrame(rows)


def summarize_importance(imp: pd.DataFrame) -> pd.DataFrame:
    per_fold = imp.groupby(["cluster", "fold"])["delta_rmse"].mean().reset_index()
    g = per_fold.groupby("cluster")["delta_rmse"]
    out = pd.DataFrame({"mean": g.mean(), "sd_over_folds": g.std(), "n_folds": g.size(),
                        "share_folds_positive": g.apply(lambda s: (s > 0).mean())})
    out["ci_low"] = out["mean"] - 1.96 * out["sd_over_folds"] / np.sqrt(out["n_folds"])
    out["ci_high"] = out["mean"] + 1.96 * out["sd_over_folds"] / np.sqrt(out["n_folds"])
    return out.sort_values("mean", ascending=False)


def backward_elimination(tables, clusters: dict, model: str = "xgb", params: dict | None = None,
                         n_repeats: int = 2, seed: int = 0, subsample: float | None = 0.8, log=print):
    """1) fit all real clusters + probes, drop every real cluster whose mean
    importance is not above the strongest probe; 2) repeatedly refit, score
    (median per-sensor RMSE over all test sensors) and drop the least
    important cluster; 3) pick the smallest set within 1 SE of the best."""
    probe_clusters = {p: [p] for p in PROBES}
    tables_p = add_probes(tables, seed)
    feats_all = [c for cols in clusters.values() for c in cols]

    fitted, _ = _fit_all(tables_p, feats_all + PROBES, model, params, subsample, seed)
    imp0 = summarize_importance(permutation_importance(tables_p, fitted, feats_all + PROBES,
                                                       {**clusters, **probe_clusters}, n_repeats, seed))
    probe_max = imp0.loc[PROBES, "mean"].max()
    current = {n: c for n, c in clusters.items() if imp0.loc[n, "mean"] > probe_max}
    dropped_by_probe = [n for n in clusters if n not in current]
    log(f"[seed {seed}] probe threshold {probe_max:.4f}: dropped {len(dropped_by_probe)} clusters, "
        f"{len(current)} remain")

    curve = []
    # score of the full set (no probes) as the first point of the curve
    _, agg_full = _fit_all(tables, feats_all, model, params, subsample, seed)
    s = _score(agg_full)
    curve.append({"step": 0, "n_clusters": len(clusters), "n_features": len(feats_all),
                  "clusters": list(clusters), "median_RMSE": s.median(), "se": boot_se_median(s),
                  "dropped": "(full set)"})
    step = 1
    while current:
        feats = [c for cols in current.values() for c in cols]
        fitted, agg = _fit_all(tables, feats, model, params, subsample, seed)
        s = _score(agg)
        rec = {"step": step, "n_clusters": len(current), "n_features": len(feats), "clusters": list(current),
               "median_RMSE": s.median(), "se": boot_se_median(s)}
        if len(current) == 1:
            rec["dropped"] = None
            curve.append(rec)
            break
        imp = summarize_importance(permutation_importance(tables, fitted, feats, current, n_repeats, seed))
        worst = imp["mean"].idxmin()
        rec["dropped"] = worst
        curve.append(rec)
        log(f"[seed {seed}] step {step}: {len(feats)} feats, median RMSE {s.median():.4f}, drop {worst}")
        current.pop(worst)
        step += 1

    curve = pd.DataFrame(curve)
    best = curve.loc[curve["median_RMSE"].idxmin()]
    ok = curve[curve["median_RMSE"] <= best["median_RMSE"] + best["se"]]
    chosen = ok.loc[ok["n_features"].idxmin()]
    return {"curve": curve, "importance_step0": imp0, "probe_threshold": probe_max,
            "dropped_by_probe": dropped_by_probe, "chosen_clusters": chosen["clusters"],
            "chosen_step": int(chosen["step"])}


def stable_selection(results: list[dict], clusters: dict, min_votes: int = 2) -> list[str]:
    votes = pd.Series(0, index=list(clusters))
    for r in results:
        votes[r["chosen_clusters"]] += 1
    keep = votes[votes >= min_votes].index.tolist()
    return keep, votes
