"""Feature selection for Oren's Model 3 (notebook 16), measured on HELD-OUT
stations with Oren's metric (pooled pair-level RMSE of dT_ij).

Same procedure as notebook 14, adapted to the ordered-pair / LOSO setting:
1. correlation clusters (|Spearman rho| > 0.8 treated as one unit);
2. grouped permutation importance on held-out stations, with 4 probe
   features as a noise floor: 3 random per row, and 1 random constant per
   TARGET station (mimics a static feature that only identifies the target;
   for a held-out station its value was never seen in training). No probe is
   keyed on the reference station j: j is a measured station in training AND
   at test time, so a j-identity constant carries real (if non-transferable)
   information - in a pilot it beat most real features - and it would both
   raise the noise floor and mask j's own site features;
3. backward elimination: drop every cluster not above the strongest probe,
   then drop the least important cluster one at a time, refitting each time;
   choose the smallest set within 1 SE of the best pooled RMSE;
4. stability: 3 seeds; a cluster is kept if chosen in >= 2 of them.

Compute budget (documented deviations from the main LOSO protocol):
- the learner is LightGBM (CatBoost is ~20x slower per fit);
- folds are 13 groups of 3 held-out stations (strict: a held-out station
  never appears in a training row), not 39 single stations;
- each refit uses a 150k-row training subsample; permutation importance is
  scored on a 40k-row sample of each fold's test rows, 2 repeats.
The reduced set is then re-run under the full 39-fold LOSO with all four
learners (config 'M3sel'). Because the set is chosen on the same stations it
is evaluated on, M3sel is slightly optimistic; the decision rule uses M3.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

import oren_pairs as op
from feature_selection import correlation_clusters

SEL_LEARNER = "lgbm"
SEEDS = [0, 1, 2]
N_GROUPS = 13
SEL_N = 150_000
SEL_TEST_N = 40_000
SEL_REPEATS = 2
PROBE_ROW = ["probe_row_1", "probe_row_2", "probe_row_3"]
PROBE_STATION = ["probe_station_i"]
PROBES = PROBE_ROW + PROBE_STATION


def _cached(name, fn):
    path = op._p("selection", name)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def station_groups(od: op.OrenData) -> list[list[int]]:
    """13 groups of 3 stations, dealt round-robin across Landcover x Shade strata."""
    rng = np.random.default_rng(op.SEED)
    order = []
    for _, grp in sorted(od.strata.groupby(od.strata)):
        order.extend(int(s) for s in rng.permutation(grp.index.values))
    groups = [[] for _ in range(N_GROUPS)]
    for k, s in enumerate(order):
        groups[k % N_GROUPS].append(s)
    return groups


def sel_tables(od, regime, seed):
    df = od.table(regime)
    i, j = df["i"].values, df["j"].values
    out = []
    for g, G in enumerate(station_groups(od)):
        held = np.isin(i, G) | np.isin(j, G)
        tr = np.flatnonzero(~held)
        te = np.flatnonzero(np.isin(i, G) & ~np.isin(j, G))
        rng = np.random.default_rng(1000 * seed + g)
        tr = np.sort(rng.choice(tr, min(SEL_N, len(tr)), replace=False))
        te = np.sort(rng.choice(te, min(SEL_TEST_N, len(te)), replace=False))
        trd = df.iloc[tr]
        assert not (trd["i"].isin(G).any() or trd["j"].isin(G).any()), "held-out station in training"
        out.append((tr, te))
    return out


def with_probes(od, regime, seed):
    df = od.table(regime).copy()
    rng = np.random.default_rng(seed)
    for c in PROBE_ROW:
        df[c] = rng.normal(size=len(df)).astype(np.float32)
    ci = dict(zip(od.sensors, rng.normal(size=len(od.sensors))))
    df["probe_station_i"] = df["i"].map(ci).astype(np.float32)
    return df


def _fit_score(df, tables, feats, seed):
    """Fit one model per fold; return models, pooled RMSE and its station-bootstrap SE."""
    models, frames = [], []
    for tr, te in tables:
        m = op.make_learner(SEL_LEARNER, seed)
        m.fit(df.iloc[tr][feats], df[op.Y].values[tr])
        models.append(m)
        frames.append(pd.DataFrame({"i": df["i"].values[te], op.Y: df[op.Y].values[te],
                                    "pred": m.predict(df.iloc[te][feats])}))
    allp = pd.concat(frames, ignore_index=True)
    bs = op.station_bootstrap_pooled(allp, ["pred"], n_boot=500)
    rmse = float(bs["RMSE"].iloc[0])
    se = float((bs["ci_high"].iloc[0] - bs["ci_low"].iloc[0]) / (2 * 1.96))
    return models, rmse, se


def _perm_importance(df, tables, models, feats, clusters, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for k, ((tr, te), m) in enumerate(zip(tables, models)):
        X = df.iloc[te][feats].to_numpy(copy=True)
        y = df[op.Y].values[te]
        base = np.sqrt(np.mean((m.predict(X) - y) ** 2))
        for name, cols in clusters.items():
            idx = [feats.index(c) for c in cols if c in feats]
            if not idx:
                continue
            d = 0.0
            for _ in range(SEL_REPEATS):
                Xp = X.copy()
                Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
                d += np.sqrt(np.mean((m.predict(Xp) - y) ** 2)) - base
            rows.append({"fold": k, "cluster": name, "delta_rmse": d / SEL_REPEATS})
    imp = pd.DataFrame(rows).groupby("cluster")["delta_rmse"]
    out = pd.DataFrame({"mean": imp.mean(), "sd": imp.std(), "n_folds": imp.size()})
    out["ci_low"] = out["mean"] - 1.96 * out["sd"] / np.sqrt(out["n_folds"])
    out["ci_high"] = out["mean"] + 1.96 * out["sd"] / np.sqrt(out["n_folds"])
    return out.sort_values("mean", ascending=False)


def clusters(od, regime):
    def run():
        df = od.table(regime)
        return correlation_clusters(df, op.configs(regime)["M3"], threshold=0.8)
    return _cached(f"clusters_{regime}.pkl", run)


def elimination(od, regime, seed, log=print):
    def run():
        cl = clusters(od, regime)
        df = with_probes(od, regime, seed)
        tables = sel_tables(od, regime, seed)
        feats_all = [c for cols in cl.values() for c in cols]
        models, _, _ = _fit_score(df, tables, feats_all + PROBES, seed)
        imp0 = _perm_importance(df, tables, models, feats_all + PROBES,
                                {**cl, **{p: [p] for p in PROBES}}, seed)
        probe_max = float(imp0.loc[PROBES, "mean"].max())
        current = {n: c for n, c in cl.items() if imp0.loc[n, "mean"] > probe_max}
        dropped_by_probe = [n for n in cl if n not in current]
        log(f"{regime} seed {seed}: probe threshold {probe_max:.4f}, dropped {len(dropped_by_probe)}, "
            f"{len(current)} clusters remain", flush=True)
        _, r0, s0 = _fit_score(df, tables, feats_all, seed)
        curve = [{"step": 0, "n_clusters": len(cl), "n_features": len(feats_all), "clusters": list(cl),
                  "RMSE": r0, "se": s0, "dropped": "(full set)"}]
        step = 1
        while current:
            feats = [c for cols in current.values() for c in cols]
            models, r, s = _fit_score(df, tables, feats, seed)
            rec = {"step": step, "n_clusters": len(current), "n_features": len(feats),
                   "clusters": list(current), "RMSE": r, "se": s}
            if len(current) == 1:
                rec["dropped"] = None
                curve.append(rec)
                break
            imp = _perm_importance(df, tables, models, feats, current, seed)
            worst = imp["mean"].idxmin()
            rec["dropped"] = worst
            curve.append(rec)
            log(f"{regime} seed {seed} step {step}: {len(feats)} feats, RMSE {r:.4f}, drop {worst}", flush=True)
            current.pop(worst)
            step += 1
        curve = pd.DataFrame(curve)
        best = curve.loc[curve["RMSE"].idxmin()]
        ok = curve[curve["RMSE"] <= best["RMSE"] + best["se"]]
        chosen = ok.loc[ok["n_features"].idxmin()]
        return {"curve": curve, "importance_step0": imp0, "probe_threshold": probe_max,
                "dropped_by_probe": dropped_by_probe, "chosen_clusters": list(chosen["clusters"]),
                "chosen_step": int(chosen["step"])}
    return _cached(f"elim_{regime}_seed{seed}.pkl", run)


def select(od, regime):
    cl = clusters(od, regime)
    res = [elimination(od, regime, s) for s in SEEDS]
    votes = pd.Series(0, index=list(cl))
    for r in res:
        votes[r["chosen_clusters"]] += 1
    keep = votes[votes >= 2].index.tolist()
    feats = [f for n in keep for f in cl[n]]
    order = op.configs(regime)["M3"]
    return sorted(feats, key=order.index), votes.sort_values(ascending=False)


def write_selected(od):
    out = {r: select(od, r)[0] for r in op.REGIMES}
    with open(op._p("selected_features_M3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out
