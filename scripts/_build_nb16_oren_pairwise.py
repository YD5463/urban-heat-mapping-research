"""Generator for notebooks/16_durham_oren_pairwise.ipynb.

Oren's pairwise microclimate-offset experiment (Day & Night models, LOSO).
Heavy parts are pre-computed by scripts/run_oren_pairs.py."""
import nbformat as nbf

cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# 16 — Oren's pairwise offset experiment (ΔT_ij, Day & Night, leave-one-station-out)

Implements the lecturer's guideline (`pairwise_microclimate_day_night_experiment_guideline.docx`)
with his answers of 6 Dec 2026 and the decisions taken with the user.

**Question:** do static urban/surface features and ERA5 weather carry genuine,
transferable signal for predicting the temperature *difference* between two
sensors, beyond distance and time alone?

| Item | Choice |
|---|---|
| Target | ΔT_ij,t = T_i,t − T_j,t for every **ordered** pair, i = target (estimated), j = reference (gives the reading). (i,j) and (j,i) are two different rows. |
| Reference reading as input | **No** |
| Day / Night | Day = zenith < 90°, Night = zenith ≥ 90° (Oren: any rule, as long as it is consistent). No twilight buffer. Separate models. |
| Validation | Strict leave-one-station-out over **all 39** stations. Fold q trains on pairs with i ≠ q and j ≠ q, and tests on (q, j) for every j ≠ q. Out-of-fold predictions are pooled. |
| Configurations | **B0** ΔT̂ = 0 (copy the neighbour) · **B1** distance + bearing + hour · **M2** = B1 + static site features (i, j, i−j), log1p motorway distance, ESA_50 (i, j, same_landcover), Δelevation · **M3** = M2 + the regime's ERA5 variables. Each model holds all features of the one before it (Oren: "great"). |
| Learners | LightGBM, CatBoost, Ridge, XGBoost. Library default hyperparameters; each fold trains on the same fixed-seed 300k-row subsample for every configuration and learner. |
| Primary metric | Oren's: pooled pair-level RMSE and MAE (°C) on Day, Night and Combined. Secondary: per-station RMSE. |
| Decision rule | Best learner on M3 vs best learner on B1, per regime. Significance is reported, but we move on to the N−1 aggregation stage either way (user's decision). |
| Wind | Oren's bins (< 2, 2–4, ≥ 4 m/s) plus equal-size terciles (only ~2% of hours have wind ≥ 4 m/s). |
| Feature selection | On M3, after the main run (section 7). |

Notes:
- ESA_50 is binary in Durham (built-up or not), so numeric coding is the same as categorical.
- There are no missing values in the features, so NaN handling never comes into play.
- Durham lies in a single ERA5 grid cell, so Δtemperature_2m is always 0 and is not used.
""")

code("""import sys
sys.path.insert(0, "../src")
import warnings
warnings.filterwarnings("ignore")
import json, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

import oren_pairs as op
import oren_selection as osel
from oren_pairs import Y, TIME

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 40, "display.width", 220, "display.max_colwidth", 90)
od = op.OrenData()
for r in op.REGIMES:
    df = od.table(r)
    print(f"{r}: {len(od.regime_hours(r))} hours, {len(df):,} ordered-pair rows, "
          f"{df[['i', 'j']].drop_duplicates().shape[0]} ordered pairs; LOSO folds: {len(od.sensors)}")
""")

md("""## 1. Features of each configuration""")

code("""for r in op.REGIMES:
    c = op.configs(r)
    print(f"--- {r}")
    prev = []
    for k in ["B1", "M2", "M3"]:
        new = [f for f in c[k] if f not in prev]
        print(f"  {k} ({len(c[k])} features) adds: {new}")
        prev = c[k]
""")

md("""## 2. LOSO accuracy table (Oren deliverable 1)

Pooled over every out-of-fold test pair-hour. Each row of the regime table is
a test row in exactly one fold: the fold of its target station.""")

code("""CFGS = op.CONFIGS + ["M3sel"]
OOF = {r: op.load_oof(od, r, cfgs=CFGS) for r in op.REGIMES}
OOF["combined"] = pd.concat([OOF["day"], OOF["night"]], ignore_index=True)
SLICES = {"Day": "day", "Night": "night", "Combined": "combined"}
pred_cols = [c for c in OOF["day"].columns if "|" in c or c == "B0"]

rows = []
for sl, key in SLICES.items():
    df = OOF[key]
    for c in pred_cols:
        if c not in df or df[c].isna().any():
            continue
        cfg, lr = (c.split("|") + ["-"])[:2]
        rows.append({"slice": sl, "config": cfg, "learner": op.LEARNER_NAMES.get(lr, "-"),
                     **op.pooled((df[c] - df[Y]).values)})
ACC = pd.DataFrame(rows)
for m in ["RMSE", "MAE"]:
    print(f"--- pooled {m} (°C)")
    display(ACC[ACC["config"] != "M3sel"].pivot_table(index=["config", "learner"], columns="slice", values=m)
            [list(SLICES)].round(3))
""")

code("""# best learner per configuration and slice (lowest pooled RMSE)
BEST = (ACC[ACC["config"] != "M3sel"].sort_values("RMSE").groupby(["slice", "config"]).head(1)
        .set_index(["slice", "config"]).sort_index())
display(BEST.round(3))
best_col = {(sl, cfg): ("B0" if cfg == "B0" else f"{cfg}|{[k for k, v in op.LEARNER_NAMES.items() if v == row.learner][0]}")
            for (sl, cfg), row in BEST.iterrows()}

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
for ax, sl in zip(axes, SLICES):
    d = ACC[(ACC["slice"] == sl) & (ACC["config"].isin(["B1", "M2", "M3"]))]
    sns.barplot(data=d, x="config", y="RMSE", hue="learner", ax=ax)
    b0 = ACC[(ACC["slice"] == sl) & (ACC["config"] == "B0")]["RMSE"].iloc[0]
    ax.axhline(b0, ls="--", c="k", label=f"B0 {b0:.2f}")
    ax.set_title(f"{sl}: pooled RMSE"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""### 2.1 Per-station view (secondary)
Median of the 39 per-station RMSEs (each station = all its out-of-fold test rows as target).""")

code("""rows = []
for sl, key in SLICES.items():
    for cfg in op.CONFIGS:
        c = best_col[(sl, cfg)]
        ps = op.per_station(OOF[key], c)
        rows.append({"slice": sl, "config": cfg, "model": c, "median_station_RMSE": ps["RMSE"].median(),
                     "IQR_low": ps["RMSE"].quantile(.25), "IQR_high": ps["RMSE"].quantile(.75)})
pd.DataFrame(rows).pivot(index="config", columns="slice", values="median_station_RMSE")[list(SLICES)].round(3)
""")

md("""## 3. Decision rule: does M3 beat B1?

For each regime: best learner on M3 vs best learner on B1, both chosen by
pooled RMSE. Uncertainty comes from resampling the 39 target stations (2000
bootstrap draws). The paired Wilcoxon test is run on the 39 per-station RMSEs.
Following the user's decision, we move on to the aggregation stage (section 8)
whatever the outcome.

Caveat: the learner is chosen on the same LOSO results it is reported on, so
"best of four" is slightly optimistic. No held-out set remains (the old
lockbox was dropped).""")

code("""DECISION = {}
rows = []
for sl, key in SLICES.items():
    df = OOF[key]
    m3, b1, m2 = best_col[(sl, "M3")], best_col[(sl, "B1")], best_col[(sl, "M2")]
    bs = op.station_bootstrap_pooled(df, [b1, m3, m2, "B0"])
    ps_m3, ps_b1 = op.per_station(df, m3)["RMSE"], op.per_station(df, b1)["RMSE"]
    p = wilcoxon(ps_m3, ps_b1.loc[ps_m3.index]).pvalue
    r = bs.set_index("model").loc[m3]
    DECISION[sl] = {"M3": m3, "B1": b1, "RMSE_M3": float(r["RMSE"]), "RMSE_B1": float(bs.set_index("model").loc[b1, "RMSE"]),
                    "gain": float(r[f"diff_vs_{b1}"]), "gain_ci": [float(r["diff_ci_low"]), float(r["diff_ci_high"])],
                    "stations_M3_better": int((ps_m3 < ps_b1.loc[ps_m3.index]).sum()), "wilcoxon_p": float(p)}
    display(bs.assign(slice=sl).round(4))
dec = pd.DataFrame(DECISION).T
dec["M3_beats_B1"] = dec["gain"] > 0
dec["significant"] = (dec["gain_ci"].apply(lambda v: v[0] > 0)) & (dec["wilcoxon_p"] < 0.05)
display(dec)
op.save_json(DECISION, "decision.json")
""")

md("""## 4. Wind regime breakdown (Oren deliverable 2)

`skill_vs_B0` = 1 − MSE / MSE_B0. If the absolute error falls with wind but
the skill stays flat, wind makes the *task* easier (sensors converge) without
making the *model* better or worse at it.""")

code("""rows = []
for r in op.REGIMES:
    df = OOF[r]
    lab = op.wind_bins(df)
    sl = "Day" if r == "day" else "Night"
    cols = {"B0": "B0", "B1": best_col[(sl, "B1")], "M2": best_col[(sl, "M2")], "M3": best_col[(sl, "M3")]}
    for kind in ["oren_bin", "tercile"]:
        for b, g in df.groupby(lab[kind]):
            rec = {"regime": r, "binning": kind, "wind_bin": b, "n_hours": g["t"].nunique(), "n_rows": len(g)}
            for name, c in cols.items():
                rec[f"RMSE_{name}"] = op.pooled((g[c] - g[Y]).values)["RMSE"]
            rec["skill_M3_vs_B0"] = 1 - rec["RMSE_M3"] ** 2 / rec["RMSE_B0"] ** 2
            rec["skill_M3_vs_B1"] = 1 - rec["RMSE_M3"] ** 2 / rec["RMSE_B1"] ** 2
            rows.append(rec)
WIND = pd.DataFrame(rows)
WIND.round(3)
""")

md("""## 5. Top 10 features of Model 3 (Oren deliverable 3)

Built-in importance of the fitted models, averaged over the 39 LOSO folds
(each fold's importances normalized to sum to 1). The importance types are:
- LightGBM and XGBoost: gain;
- CatBoost: PredictionValuesChange;
- Ridge: |coefficient| on standardized features.

Shown for the best M3 learner of each regime and for every learner, so you can
check that the ranking is not one model's quirk. Built-in importance is
measured on training rows; section 7 measures importance on held-out stations.""")

code("""def top10(r, lr):
    imp = pd.read_parquet(f"{op.RESULTS}/importance/{r}_M3_{lr}.parquet")
    return imp.groupby("feature")["importance"].mean().sort_values(ascending=False).head(10)

for r in op.REGIMES:
    sl = "Day" if r == "day" else "Night"
    best_lr = best_col[(sl, "M3")].split("|")[1]
    tbl = {f"{op.LEARNER_NAMES[lr]}{' (best)' if lr == best_lr else ''}":
           [f"{f} ({v:.3f})" for f, v in top10(r, lr).items()] for lr in op.LEARNERS}
    print(f"--- {r} Model 3")
    display(pd.DataFrame(tbl, index=range(1, 11)))
""")

md("""## 6. Best and worst examples (Oren deliverable 4) and per-station residuals""")

code("""show = ["kind", "i", "j", TIME, "hour", "dist_m", "windspeed_10m", Y, "pred", "abs_err",
        "i_stratum", "j_stratum", "i_MBE"]
for r in op.REGIMES:
    sl = "Day" if r == "day" else "Night"
    c = best_col[(sl, "M3")]
    df = OOF[r].copy()
    df["pred"] = df[c]
    df["abs_err"] = (df["pred"] - df[Y]).abs()
    mbe = op.per_station(df, "pred")["MBE"]
    s = df.sort_values("abs_err")
    ex = pd.concat([s.head(3).assign(kind="best"), s.tail(3).assign(kind="worst")])
    ex["i_stratum"], ex["j_stratum"] = ex["i"].map(od.strata), ex["j"].map(od.strata)
    ex["i_MBE"] = ex["i"].map(mbe)
    print(f"=== {r} ({c}): pair-hours"); display(ex[show].round(3))
    pr = df.groupby(["i", "j"]).agg(RMSE=("abs_err", lambda e: float(np.sqrt((e ** 2).mean()))),
                                    dist_m=("dist_m", "first"), n_hours=("abs_err", "size")).reset_index().sort_values("RMSE")
    pp = pd.concat([pr.head(3).assign(kind="best"), pr.tail(3).assign(kind="worst")])
    pp["i_stratum"], pp["j_stratum"] = pp["i"].map(od.strata), pp["j"].map(od.strata)
    pp["i_MBE"] = pp["i"].map(mbe)
    print(f"=== {r}: whole ordered pairs"); display(pp.round(3))
""")

code("""# Per-station residuals (Oren: inspect before concluding). Station as target i.
rows = []
for r in op.REGIMES:
    sl = "Day" if r == "day" else "Night"
    a = op.per_station(OOF[r], best_col[(sl, "M3")]).add_suffix("_M3")
    b = op.per_station(OOF[r], best_col[(sl, "B1")])[["RMSE", "MBE"]].add_suffix("_B1")
    t = a.join(b)
    t["regime"], t["stratum"] = r, t.index.map(od.strata)
    rows.append(t)
STATIONS = pd.concat(rows)
for r in op.REGIMES:
    t = STATIONS[STATIONS["regime"] == r]
    print(f"--- {r}: stations with the largest |mean bias| under M3")
    display(t.reindex(t["MBE_M3"].abs().sort_values(ascending=False).index).head(6).round(3))
""")

md("""**Hypotheses from the cases above** (not yet tested):

- **Worst day hours are one station, one hour.** All three worst day rows are
  station 2558026 at 16:00 on 5 July 2024, reading 11–14 °C warmer than every
  reference. No site or weather feature can produce that, and the same hour
  shows up against every partner. Most likely a sensor artefact (sun on the
  housing, or a logging error) or a very local heat source. Worth checking the
  raw series and dropping such hours with a robust outlier rule before any
  model comparison.
- **Worst night hours are the dusk transition.** The worst night rows are at
  20:00 on 29 Aug 2024, right after the zenith crosses 90°. Station 2503418 is
  4.8–6.3 °C cooler than its partners while the model expects a small offset.
  A passing shower or gust front that hit part of the city fits this, and so
  does a station that cools faster after sunset. ERA5 has one cell for all of
  Durham, so it cannot see a local storm.
- **Persistent station bias = something the site features miss.** 2799158
  (impervious, unshaded) is 1.5 °C cooler by day than M3 expects, on every
  partner. The model reads "impervious + open sky = hot". The station may be
  shaded by something the tree/building SVF misses, or mounted differently.
  At night 2953645 (impervious, shaded) is 1.1 °C cooler than expected, and M3
  is *worse* than B1 there (1.41 vs 1.21). Its site features may be pulling it
  towards the urban mean.
- **Wind lowers the error but not the skill.** By day RMSE falls from 1.33
  (< 2 m/s) to 0.53 (≥ 4 m/s), but skill against B0 stays about 0.33 in every
  tercile. Wind mixes the air so stations differ less; it does not make the
  remaining offset easier to predict. Only 16 day hours and 13 night hours have
  ≥ 4 m/s, so the high bin is thin.
- **Ridge cannot use the weather.** Ridge M3 equals Ridge M2: its predictions
  differ by at most 0.06 °C, with correlation 0.99997. ERA5 values are the same
  for (i, j) and (j, i), while the label flips sign, so a linear term in a
  shared variable cancels. Weather only helps through interactions with site
  differences, which trees learn and Ridge does not.""")

md("""## 7. Feature selection on Model 3 (dev of Oren's feature lists)

The procedure, from notebook 14, adapted to ordered pairs and Oren's metric:
1. Group correlated features (|ρ| > 0.8) into clusters.
2. Measure grouped permutation importance on held-out stations, against probe
   features (3 per-row noise columns and 1 random constant per target station).
3. Backward elimination with the one-standard-error rule.
4. Stability: keep a cluster if it is chosen in at least 2 of 3 seeds.

Documented compute deviations: the learner is LightGBM; the folds are 13 groups
of 3 held-out stations; each refit uses a 150k-row subsample. The chosen set is
then re-run under the full 39-fold LOSO with all four learners (config M3sel).

**No probe is keyed on the reference station j.** In a pilot such a constant
beat most real features. The reason is that j is a measured station in training
and at test time, so a j-ID lets the model learn j's typical offset. That would
set the noise floor too high and hide j's own site features.

**Caveat:** M3sel is chosen on the same stations it is scored on, so it is
optimistic. The decision rule in section 3 uses the full M3.""")

code("""SEL = {}
for r in op.REGIMES:
    cl = osel.clusters(od, r)
    res = [osel.elimination(od, r, s) for s in osel.SEEDS]
    feats, votes = osel.select(od, r)
    SEL[r] = (cl, res, feats, votes)
    print(f"--- {r}: {len(op.configs(r)['M3'])} M3 features -> {len(cl)} clusters; multi-feature clusters:",
          [v for v in cl.values() if len(v) > 1])
    print(f"    seed 0 probe threshold {res[0]['probe_threshold']:.4f}; dropped by probes: {res[0]['dropped_by_probe']}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, r in zip(axes, op.REGIMES):
    for s, res in zip(osel.SEEDS, SEL[r][1]):
        c = res["curve"]
        n_ch = c.loc[c["step"] == res["chosen_step"], "n_features"].iloc[0]
        ax.errorbar(c["n_features"], c["RMSE"], yerr=c["se"], marker="o", ms=3, capsize=2,
                    label=f"seed {s} (chosen: {n_ch} features)")
    ax.set_xlabel("number of features"); ax.set_ylabel("pooled RMSE, held-out stations (°C)")
    ax.set_title(f"{r}: backward elimination (LightGBM)"); ax.legend()
plt.tight_layout(); plt.show()
""")

code("""for r in op.REGIMES:
    cl, res, feats, votes = SEL[r]
    imp0 = res[0]["importance_step0"]
    print(f"--- {r}: permutation importance on held-out stations, seed 0 (with probes), top 15")
    display(imp0.head(15).round(4))
    print(f"    votes (of 3 seeds):")
    display(votes[votes > 0].to_frame("votes").T)
    print(f"    SELECTED ({len(feats)} of {len(op.configs(r)['M3'])}): {feats}")
""")

code("""rows = []
for sl, key in SLICES.items():
    df = OOF[key]
    for lr in op.LEARNERS:
        full, red = f"M3|{lr}", f"M3sel|{lr}"
        if red not in df or df[red].isna().any():
            continue
        a, b = op.per_station(df, full)["RMSE"], op.per_station(df, red)["RMSE"]
        rows.append({"slice": sl, "learner": op.LEARNER_NAMES[lr],
                     "RMSE_M3_full": op.pooled((df[full] - df[Y]).values)["RMSE"],
                     "RMSE_M3_selected": op.pooled((df[red] - df[Y]).values)["RMSE"],
                     "wilcoxon_p": wilcoxon(a, b.loc[a.index]).pvalue})
pd.DataFrame(rows).round(4)
""")

md("""## 8. Next stage: aggregate the N−1 neighbour estimates

Oren's decision rule: T̂_q,t = Σ_j w_qj (T_j,t + ΔT̂_qj,t), using every other
station j that reports at hour t. Two weightings are used:
- equal weights;
- inverse-distance weights (w ∝ 1/d_qj).

The result is one estimate per station and hour, scored against the station's
own reading. ERA5 (T̂ = temperature_2m) is shown for reference. B0 + equal
weights is simply the mean of the neighbours' readings.

The comparison with Regression Kriging and the attention model is left for the
next stage.""")

code("""rows = []
for sl, key in SLICES.items():
    df = OOF[key]
    era5 = od.meteo["temperature_2m"].values
    cand = {"B0": "B0", **{cfg: best_col[(sl, cfg)] for cfg in ["B1", "M2", "M3"]}}
    if f"M3sel|{best_col[(sl, 'M3')].split('|')[1]}" in df:
        cand["M3sel"] = f"M3sel|{best_col[(sl, 'M3')].split('|')[1]}"
    for name, c in cand.items():
        a = op.neighbour_aggregate(df, c)
        for w in ["equal", "idw"]:
            e = (a[w] - a["T_q"]).values
            st = pd.DataFrame({"q": a["q"], "e2": e ** 2}).groupby("q")["e2"].mean() ** 0.5
            rows.append({"slice": sl, "model": f"{name} ({c})", "weights": w, **op.pooled(e),
                         "median_station_RMSE": st.median(), "n_station_hours": len(a)})
    e = era5[a["t"].values] - a["T_q"].values
    st = pd.DataFrame({"q": a["q"], "e2": e ** 2}).groupby("q")["e2"].mean() ** 0.5
    rows.append({"slice": sl, "model": "ERA5 temperature_2m (reference)", "weights": "-", **op.pooled(e),
                 "median_station_RMSE": st.median(), "n_station_hours": len(a)})
AGG = pd.DataFrame(rows)
AGG.round(3)
""")

md("""## 9. Summary""")

code("""for sl in SLICES:
    d = DECISION[sl]
    print(f"{sl}: best M3 {d['M3']} RMSE {d['RMSE_M3']:.3f} vs best B1 {d['B1']} {d['RMSE_B1']:.3f}; "
          f"gain {d['gain']:+.3f} °C [95% CI {d['gain_ci'][0]:+.3f}, {d['gain_ci'][1]:+.3f}], "
          f"better on {d['stations_M3_better']}/39 stations, Wilcoxon p={d['wilcoxon_p']:.2g}")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
with open("notebooks/16_durham_oren_pairwise.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote notebook 16 with", len(cells), "cells")
