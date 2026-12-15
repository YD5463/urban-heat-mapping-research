"""Generator for notebooks/13_durham_pairs.ipynb (dev set only).

Heavy computation lives in src/pair_experiment.py and is cached under
data/results/pairs/; scripts/run_pairs_dev.py pre-computes it.
"""
import nbformat as nbf

cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# 13 — Durham pairs experiment (development set)

**Question.** Can we predict a sensor's `delta_t = T − ERA5 temperature_2m`
from its own site features, plus the site features **and same-hour measured
delta_t** of one partner sensor, plus the distance/geometry between them?

**Rules (see the plan, `C:/Users/yosef/.claude/plans/delegated-forging-rose.md`):**
- **Target** X (treated as unmeasured), **partner** P (its reading is given).
  No reading of X, current or lagged, is ever a feature.
- **Pairs are unordered, and each of the 741 pairs has exactly one direction
  for the whole experiment.** It is frozen once in `data/results/pairs/splits.json`
  (dev–dev pairs: pseudo-random; lockbox–dev pairs: target = lockbox sensor).
  No pair is ever trained on or predicted in the reverse direction, in any
  fold. So a dev test sensor is predicted only from training partners for
  which it is the frozen target (7–15 partners, median 12).
- **Main split: by sensor.** 27 dev sensors in 9 outer folds of 3. A test
  sensor never appears in a training row, as target or partner. The 12
  lockbox sensors are not touched here (notebook 15).
- **Baseline Z0** = predict 0 (= ERA5). **B1** = the paper's single-sensor
  XGBoost (own features only), re-fit on the same folds.
- Day and night are separate models (paper's rule: solar radiation > 1 W/m²).

**Documented deviations from the plan (compute budget):** TabNet random search
uses 6 trials (plan: 10); trust-weighted aggregation is computed for Ridge,
XGB and RF but not TabNet (it needs 3 extra fits per fold); negative controls,
ablations, buffered, time and pair-split checks are run with P-XGB (the main
model) only.
""")

code("""import sys
sys.path.insert(0, "../src")
import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

import pair_experiment as pe
import pair_models as pm
from pair_features import feature_groups, all_features, TARGET, TIME

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 40, "display.width", 200)

ctx = pe.Ctx()
print("dev sensors:", len(ctx.splits["dev"]), " lockbox sensors:", len(ctx.splits["lockbox"]),
      " frozen pair directions:", len(ctx.splits["directions"]))
for f in ctx.folds:
    n = pd.Series([t for t, _ in f["test_pairs"]]).value_counts()
    print(f"fold {f['fold']}: test {f['test_sensors']}  train pairs {len(f['train_pairs'])}  "
          f"test pairs {len(f['test_pairs'])}  partners per test sensor {n.to_dict()}")
""")

md("""## 1. Feature groups (pre-registered)""")

code("""for period in pe.PERIODS:
    print(f"--- {period}: {len(all_features(period))} features")
    for g, cols in feature_groups(period).items():
        print(f"  {g:15s} ({len(cols):2d}) {cols}")
""")

md("""## 2. Hyperparameter tuning (inner 3-fold sensor split of the dev set)

Score = mean over the 3 inner folds of the median per-sensor RMSE (mean
aggregation). The best setting is frozen for all 9 outer folds.""")

code("""rows = []
for m in ["xgb", "rf", "tabnet"]:
    for period in pe.PERIODS:
        t = pe.tune(ctx, m, period)
        sc = [x["score"] for x in t["trials"]]
        rows.append({"model": m, "period": period, "n_trials": len(sc), "best_score": t["best_score"],
                     "worst_score": max(sc), "default_score": sc[0], "best_params": t["best"]})
tuning = pd.DataFrame(rows)
tuning
""")

md("""## 3. Main results — sensor-level (primary metric)

Each test sensor-hour has one prediction per usable partner; these are
combined by **mean**, **IDW** (1/distance), **trust** (1/predicted-error²,
trust model trained on out-of-fold errors of training pairs only) and
**nearest**. Every model, Z0 and B1 are scored on exactly the same
sensor-hours. Primary metric: median per-sensor RMSE (day), 95% bootstrap CI
over sensors. Skill = 1 − MSE_model/MSE_ref (median over sensors). p-values:
paired Wilcoxon over the 27 sensors, Holm-corrected within each period.""")

code("""pairs, agg = pe.run_main(ctx)
pred_cols = [c for c in agg.columns if "__" in c]
summary = pe.summary_table(agg, pred_cols)
summary["model"] = summary["model"].str.replace("__", " / ")
cols = ["period", "model", "median_RMSE", "ci_low", "ci_high", "median_MBE", "skill_vs_Z0", "skill_vs_B1",
        "p_holm_vs_Z0", "p_holm_vs_B1"]
summary.sort_values(["period", "median_RMSE"])[cols].round(4)
""")

md("""**Reference (not re-run here):** M1-net, notebook 06, inner LOSO on the
same 27 dev sensors: day median RMSE **0.891**, B1 (fast params) 1.043.
Night: no significant network gain. The pair numbers above use 9-fold
sensor CV with fewer partners per sensor, so the comparison is indicative,
not exact.""")

code("""plot = summary[summary["model"].str.contains("mean|Z0|B1", regex=True)].copy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, period in zip(axes, pe.PERIODS):
    s = plot[plot["period"] == period].sort_values("median_RMSE")
    ax.barh(s["model"], s["median_RMSE"], xerr=[s["median_RMSE"] - s["ci_low"], s["ci_high"] - s["median_RMSE"]],
            color=["#888" if m in ("Z0", "B1") else "#3a7" for m in s["model"]])
    ax.set_title(f"{period}: median per-sensor RMSE (°C), 95% CI")
    ax.invert_yaxis()
plt.tight_layout(); plt.show()
""")

md("""### 3.1 Aggregation methods compared (per model)""")

code("""pv = summary.assign(base=summary["model"].str.split(" / ").str[0],
                    agg=summary["model"].str.split(" / ").str[1])
pv[pv["agg"].notna()].pivot_table(index=["period", "base"], columns="agg", values="median_RMSE").round(3)
""")

md("""## 4. Pair-level diagnostics (before aggregation)

Does the pair error grow with distance, as physics says it should? A flat
curve would mean the model ignores distance.""")

code("""pairs["abs_err_xgb"] = (pairs["xgb"] - pairs[TARGET]).abs()
pairs["dist_bin"] = pd.cut(pairs["dist_m"], [0, 500, 1000, 2000, 5000, 1e9],
                           labels=["<0.5km", "0.5-1", "1-2", "2-5", ">5km"])
rmse = lambda s: float(np.sqrt(np.mean(s ** 2)))
rows = []
for (period, b), g in pairs.groupby(["period", "dist_bin"], observed=True):
    r = {"period": period, "dist_bin": b, "n_rows": len(g), "n_pairs": g["pair_id"].nunique()}
    for m in pe.MODELS:
        r[m] = rmse(g[m] - g[TARGET])
    r["Z0"] = rmse(g[TARGET])
    rows.append(r)
by_dist = pd.DataFrame(rows)
display(by_dist.round(3))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, period in zip(ax, pe.PERIODS):
    s = by_dist[by_dist["period"] == period]
    for m in pe.MODELS:
        a.plot(s["dist_bin"].astype(str), s[m], marker="o", label=m)
    a.set_title(f"{period}: pair-level RMSE vs distance"); a.set_ylabel("RMSE (°C)"); a.legend()
plt.tight_layout(); plt.show()
""")

code("""pairs["elev_bin"] = pd.cut(pairs["delev"].abs(), [-1, 5, 15, 30, 1e9], labels=["<5m", "5-15", "15-30", ">30m"])
pairs["wind_side"] = np.where(pairs["upwind_cos"] > 0, "P upwind of X", "P downwind of X")
for col in ["elev_bin", "wind_side"]:
    t = pairs.groupby(["period", col], observed=True).apply(
        lambda g: pd.Series({"n": len(g), "xgb": rmse(g["xgb"] - g[TARGET]), "Z0": rmse(g[TARGET])}))
    display(t.round(3))
""")

md("""## 5. Did real learning happen?

### 5.1 Negative controls (P-XGB, same folds and hyperparameters; each should destroy the gain)
- **time shuffle:** partner's `dT_P` and history taken from a random other hour of the same partner.
- **geometry shuffle:** G5 columns permuted across rows.
- **partner identity:** partner site features replaced by a random other sensor's (differences recomputed).
- **label permutation:** training targets swapped between sensors at the same hour.""")

code("""real = agg[["target", TIME, "period", TARGET, "xgb__mean"]].rename(columns={"xgb__mean": "real"})
rows = []
for period in pe.PERIODS:
    r = real[real["period"] == period]
    ps_real = pm.per_sensor(r, "real")["RMSE"]
    ps_z0 = pm.per_sensor(r.assign(z=0.0), "z")["RMSE"]
    rows.append({"period": period, "variant": "REAL (P-XGB mean)", "median_RMSE": ps_real.median()})
    for name in pe.CONTROLS:
        v = pe.run_variant(ctx, name, period)
        ps = pm.per_sensor(v, "mean")["RMSE"]
        rows.append({"period": period, "variant": name, "median_RMSE": ps.median(),
                     "worse_than_real_%": 100 * (ps.median() / ps_real.median() - 1),
                     "p_vs_real": wilcoxon(ps.loc[ps_real.index], ps_real).pvalue})
    rows.append({"period": period, "variant": "Z0 (reference)", "median_RMSE": ps_z0.median()})
controls = pd.DataFrame(rows)
controls.round(4)
""")

md("""### 5.2 Feature-group ablation (P-XGB, mean aggregation)
A = X only (G0+G1, a pair-table version of B1) → B = + partner reading (G4)
→ C = + geometry (G5) → D = + partner site and differences (G2, G3) = full.""")

code("""rows = []
for period in pe.PERIODS:
    for name in pe.ablation_sets(period):
        v = pe.run_variant(ctx, "abl_" + name.split("_")[0], period)
        ps = pm.per_sensor(v, "mean")["RMSE"]
        rows.append({"period": period, "set": name, "n_features": len(pe.ablation_sets(period)[name]),
                     "median_RMSE": ps.median(), "_ps": ps})
abl = pd.DataFrame(rows)
for period in pe.PERIODS:
    s = abl[abl["period"] == period].reset_index(drop=True)
    for i in range(1, len(s)):
        a, b = s.loc[i - 1, "_ps"], s.loc[i, "_ps"]
        abl.loc[(abl["period"] == period) & (abl["set"] == s.loc[i, "set"]), "p_vs_previous"] = wilcoxon(a, b.loc[a.index]).pvalue
abl.drop(columns="_ps").round(4)
""")

md("""### 5.3 Memorization check: pair split vs. sensor split
In the pair split, the sensors of a test pair still appear in training
through other pairs. The gap shows how much performance comes from knowing
the sensor rather than learning the relationship. Both are scored at pair
level (no aggregation) with the same P-XGB settings.""")

code("""rows = []
for period in pe.PERIODS:
    ps = pe.run_pair_split(ctx, period)
    ss = pairs[pairs["period"] == period]
    per_t = lambda d, c: np.sqrt(((d[c] - d[TARGET]) ** 2).groupby(d["target"]).mean()).median()
    rows.append({"period": period,
                 "sensor_split_pair_RMSE": rmse(ss["xgb"] - ss[TARGET]),
                 "pair_split_pair_RMSE": rmse(ps["pred"] - ps[TARGET]),
                 "sensor_split_median_per_target": per_t(ss, "xgb"),
                 "pair_split_median_per_target": per_t(ps, "pred")})
mem = pd.DataFrame(rows)
mem["gap_%"] = 100 * (mem["sensor_split_pair_RMSE"] / mem["pair_split_pair_RMSE"] - 1)
mem.round(3)
""")

md("""### 5.4 Time check (train July → test August) and buffered test
The time check trains on July rows only and tests on August rows only. It is
compared with the main model scored on the same August rows. The buffered
test removes, at prediction time, partners within r km of the test sensor.""")

code("""rows = []
for period in pe.PERIODS:
    v = pe.run_variant(ctx, "time_jul_aug", period)
    main_aug = agg[(agg["period"] == period) & (agg[TIME].dt.month == 8)]
    rows.append({"period": period, "check": "main model, August rows", "median_RMSE": pm.median_rmse(main_aug, "xgb__mean"),
                 "n_sensors": main_aug["target"].nunique()})
    rows.append({"period": period, "check": "train July -> test August", "median_RMSE": pm.median_rmse(v, "mean"),
                 "n_sensors": v["target"].nunique()})
    for r in (500, 1000, 2000):
        b = pe.run_variant(ctx, f"buffer_{r}", period)
        rows.append({"period": period, "check": f"buffer: partners > {r} m only", "median_RMSE": pm.median_rmse(b, "mean"),
                     "n_sensors": b["target"].nunique()})
pd.DataFrame(rows).round(4)
""")

md("""## 6. Physical sanity diagnostics""")

md("""### 6.1 Does the model trust a far partner less? (SHAP, P-XGB, fold 1)""")

code("""import shap
fold = ctx.folds[0]
feats_day = all_features("day")
trn, tst = ctx.fold_tables(fold, "day")
_, mdl, prep = pm.fit_predict("xgb", trn, tst, feats_day, pe.tuned_params("xgb", "day"), return_model=True)
sample = tst.sample(4000, random_state=0)
Xs = prep.transform(sample[feats_day])
sv = shap.TreeExplainer(mdl).shap_values(Xs)
i_dt = feats_day.index("dT_P")
fig, ax = plt.subplots(figsize=(7, 4.5))
sc = ax.scatter(sample["dT_P"], sv[:, i_dt], c=np.log10(sample["dist_m"]), s=5, cmap="viridis")
plt.colorbar(sc, label="log10 distance (m)")
ax.set_xlabel("partner dT_P (°C)"); ax.set_ylabel("SHAP of dT_P (°C)")
ax.set_title("Effect of the partner reading, coloured by distance (day, fold 1)")
plt.show()
# slope of SHAP(dT_P) vs dT_P by distance bin: should shrink with distance
sample["shap_dT"] = sv[:, i_dt]
sample["db"] = pd.qcut(sample["dist_m"], 4)
sample.groupby("db", observed=True).apply(lambda g: np.polyfit(g["dT_P"], g["shap_dT"], 1)[0]).rename("slope (weight on partner)")
""")

code("""imp = pd.Series(np.abs(sv).mean(0), index=feats_day).sort_values(ascending=False)
imp.head(15).round(4)
""")

md("""### 6.2 Orientation check, train/test gap, hour of day, stratum""")

code("""pairs["orientation"] = np.where(pairs["dNDVI"] > 0, "target greener than partner", "target less green")
display(pairs.groupby(["period", "orientation"]).apply(lambda g: rmse(g["xgb"] - g[TARGET])).rename("pair RMSE").round(3))

gap = []
for period in pe.PERIODS:
    for m in pe.MODELS:
        tr = np.mean([pd.read_parquet(f"{pe.RESULTS}/trainrmse_{m}_{period}_f{k}.parquet")["train_rmse"][0] for k in range(1, 10)])
        te = rmse(pairs.loc[pairs["period"] == period, m] - pairs.loc[pairs["period"] == period, TARGET])
        gap.append({"period": period, "model": m, "train_pair_RMSE": tr, "test_pair_RMSE": te, "ratio": te / tr})
display(pd.DataFrame(gap).round(3))

agg["hour"] = agg[TIME].dt.hour
by_hour = agg.groupby("hour").apply(lambda g: pd.Series({m: rmse(g[m] - g[TARGET]) for m in ["xgb__mean", "B1", "Z0"]}))
by_hour.plot(marker="o", figsize=(9, 4), title="Sensor-level RMSE by hour of day"); plt.ylabel("RMSE (°C)"); plt.show()

agg["stratum"] = agg["target"].map(ctx.strata)
agg.groupby(["period", "stratum"]).apply(lambda g: pd.Series({m: rmse(g[m] - g[TARGET]) for m in ["xgb__mean", "B1", "Z0"]})).round(3)
""")

md("""## 7. Verdict ladder and the choice frozen for the lockbox

The model+aggregation with the lowest dev median **day** RMSE is recorded
now, before notebook 15 opens the lockbox. The feature list is frozen in
notebook 14.""")

code("""day = summary[(summary["period"] == "day") & summary["model"].str.contains(" / ")].sort_values("median_RMSE")
best = day.iloc[0]
print("best on dev (day):", best["model"], "median RMSE", round(best["median_RMSE"], 4))
b1 = summary[(summary["period"] == "day") & (summary["model"] == "B1")].iloc[0]
z0 = summary[(summary["period"] == "day") & (summary["model"] == "Z0")].iloc[0]
c_day = controls[controls["period"] == "day"].set_index("variant")
print(f"1. beats Z0?  {best['median_RMSE']:.3f} vs {z0['median_RMSE']:.3f}  (Holm p={best['p_holm_vs_Z0']:.2g})")
print(f"2. beats B1?  {best['median_RMSE']:.3f} vs {b1['median_RMSE']:.3f}  (Holm p={best['p_holm_vs_B1']:.2g}); "
      f"time-shuffle control worse by {c_day.loc['ctrl_time_shuffle', 'worse_than_real_%']:.1f}%")
print(f"3. vs M1-net (nb06 reference 0.891): {best['median_RMSE']:.3f}")
model, aggm = best["model"].split(" / ")
choice = {"model": model, "aggregation": aggm, "dev_day_median_RMSE": float(best["median_RMSE"]),
          "params": {p: pe.tuned_params(model, p) for p in pe.PERIODS}}
import os
path = f"{pe.RESULTS}/dev_choice.json"
if not os.path.exists(path):
    json.dump(choice, open(path, "w"), indent=1, default=str)
print(json.load(open(path)))
""")

md("""## 8. Oren's required diagnostics, applied to this experiment

Added after the lecturer's guideline (`pairwise_microclimate_day_night_experiment_guideline.docx`).
Notebook 16 runs Oren's own design; this section applies his four required
deliverables to the experiment above so the two can be compared.

- **Why the numbers are comparable.** Here the model predicts the target's
  dT_X given the partner's measured dT_P. Since both share the same ERA5
  value, the error on dT_X equals, row by row, the error on Oren's target
  ΔT_XP = T_X − T_P. So pair-level RMSE/MAE below is Oren's metric.
- **Oren's Baseline 0** (copy the neighbour, ΔT̂ = 0) is dT̂_X = dT_P.
- **Differences from Oren's design** (kept as they were in this experiment):
  the partner's reading is an input; each pair is used in one frozen direction;
  9 folds of 3 dev sensors instead of leave-one-station-out on 39; day/night by
  the radiation rule (> 1 W/m²) instead of zenith < 90°.""")

code("""# partner reading (for Oren's B0) and wind speed for every pair row
wide = ctx.pb.wide["dT_P"]
pos_t = wide.index.get_indexer(pairs[TIME])
pos_p = wide.columns.get_indexer(pairs["partner"])
assert (pos_t >= 0).all() and (pos_p >= 0).all()
pairs["dT_P"] = wide.values[pos_t, pos_p]
pairs["windspeed_10m"] = ctx.pb.meteo["windspeed_10m"].values[pos_t]
pairs["B0_copy"] = pairs["dT_P"]
pairs["Z0"] = 0.0
OREN_COLS = {"B0 (copy neighbour)": "B0_copy", "Z0 (ERA5)": "Z0", "Ridge": "ridge",
             "XGBoost": "xgb", "RF": "rf", "TabNet": "tabnet"}

def pooled(df, col):
    e = df[col] - df[TARGET]
    return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(e.abs().mean())}

rows = []
for sl, df in [("1 Day", pairs[pairs["period"] == "day"]), ("2 Night", pairs[pairs["period"] == "night"]),
               ("3 Combined", pairs)]:
    for name, col in OREN_COLS.items():
        rows.append({"slice": sl, "model": name, **pooled(df, col)})
oren_acc = pd.DataFrame(rows)
print("8.1 Accuracy table, pooled over all test pair-hours (°C)")
oren_acc.pivot(index="model", columns="slice", values=["RMSE", "MAE"]).round(3)
""")

md("""### 8.2 Wind regime breakdown
Oren's bins (< 2 m/s, 2–4, ≥ 4) and, because only ~2% of hours reach 4 m/s,
three equal-size bins (terciles of the period's hours). `skill_XGB_vs_B0` =
1 − MSE_XGB / MSE_B0 separates "the model got worse" from "the task itself
got harder" (in strong wind sensors read closer to each other, so B0 itself
improves).""")

code("""def wind_labels(df):
    w = df["windspeed_10m"]
    hrs = df.drop_duplicates(TIME)["windspeed_10m"]
    q1, q2 = hrs.quantile([1 / 3, 2 / 3])
    oren = pd.cut(w, [-np.inf, 2, 4, np.inf], right=False, labels=["a low <2", "b mid 2-4", "c high >=4"])
    terc = pd.cut(w, [-np.inf, q1, q2, np.inf], right=False,
                  labels=[f"T1 <{q1:.1f}", f"T2 {q1:.1f}-{q2:.1f}", f"T3 >={q2:.1f}"])
    return oren, terc

rows = []
for period, df in pairs.groupby("period"):
    oren, terc = wind_labels(df)
    for kind, lab in [("Oren bins", oren), ("terciles", terc)]:
        for b, g in df.groupby(lab, observed=True):
            r = {"period": period, "binning": kind, "wind_bin": str(b), "n_hours": g[TIME].nunique(), "n_rows": len(g)}
            for name, col in [("B0", "B0_copy"), ("XGB", "xgb"), ("Ridge", "ridge")]:
                r[f"RMSE_{name}"] = float(np.sqrt(((g[col] - g[TARGET]) ** 2).mean()))
            r["skill_XGB_vs_B0"] = 1 - r["RMSE_XGB"] ** 2 / r["RMSE_B0"] ** 2
            rows.append(r)
pd.DataFrame(rows).round(3)
""")

md("""### 8.3 Top 10 features by gain (P-XGB, mean share over the 9 folds)""")

code("""top10 = {}
for period in pe.PERIODS:
    imp = pd.concat([pd.read_parquet(f"{pe.RESULTS}/builtin_imp_xgb_{period}_f{k}.parquet") for k in range(1, 10)])
    top10[period] = imp.groupby("feature")["importance"].mean().sort_values(ascending=False).head(10)
pd.DataFrame({p: [f"{f} ({v:.3f})" for f, v in s.items()] for p, s in top10.items()}, index=range(1, 11))
""")

md("""### 8.4 Best and worst predicted pairs and hours (P-XGB)""")

code("""pairs["abs_err_xgb"] = (pairs["xgb"] - pairs[TARGET]).abs()
bias = pm.per_sensor(agg.assign(m=agg["xgb__mean"]), "m")["MBE"]
show = ["kind", "target", "partner", TIME, "dist_m", "windspeed_10m", TARGET, "dT_P", "xgb", "abs_err_xgb",
        "target_stratum", "partner_stratum", "target_MBE"]
for period, df in pairs.groupby("period"):
    s = df.sort_values("abs_err_xgb")
    ex = pd.concat([s.head(3).assign(kind="best"), s.tail(3).assign(kind="worst")])
    ex["target_stratum"], ex["partner_stratum"] = ex["target"].map(ctx.strata), ex["partner"].map(ctx.strata)
    ex["target_MBE"] = ex["target"].map(bias)
    print(f"=== {period}: pair-hours"); display(ex[show].round(3))
    pr = df.groupby(["target", "partner"]).agg(RMSE=("abs_err_xgb", lambda e: float(np.sqrt((e ** 2).mean()))),
                                               dist_m=("dist_m", "first"), n_hours=("abs_err_xgb", "size")).reset_index()
    pr = pr.sort_values("RMSE")
    pe2 = pd.concat([pr.head(3).assign(kind="best"), pr.tail(3).assign(kind="worst")])
    pe2["target_stratum"], pe2["partner_stratum"] = pe2["target"].map(ctx.strata), pe2["partner"].map(ctx.strata)
    pe2["target_MBE"] = pe2["target"].map(bias)
    print(f"=== {period}: whole pairs (RMSE over all their hours)"); display(pe2.round(3))
print("per-sensor mean bias (P-XGB, mean aggregation), most extreme:")
display(bias.reindex(bias.abs().sort_values(ascending=False).index).head(6).round(3).to_frame("MBE"))
""")

md("""**Hypotheses for the largest errors** (written after looking at the tables above; hypotheses, not verified):

- **Daytime worst pair-hours: local convective events.** The worst day errors are
  single-sensor drops of 6–9 °C in the afternoon. One example is 2968894 at −8.7 °C on
  5 July 16:00. At the same hour 2974173 read −5.9 °C, while 2401086 read +4.4 °C, so
  sensors in one city disagreed by about 10 °C. This fits a thunderstorm or rain-cooled
  outflow hitting part of the city. A single ERA5 cell (one precipitation value for all
  of Durham) cannot see that, and no site feature can predict it.
- **Night worst cases: one station, 2974173.** On 26 Aug 00:00 it stayed at +1.9 °C
  while all its partners were at −2.3 to −3.4 °C. All three worst whole pairs at night
  have it as the target. Possible causes:
  - a local heat source near this impervious, shaded site;
  - a microclimate effect the 10 m features miss;
  - a sensor or timestamp artifact.

  Its per-station residuals should be checked before drawing conclusions.
- **Daytime worst whole pairs: a station bias.** All three have 2799158 as the target
  (impervious, non-shaded). Its mean bias is −0.60 °C: it reads cooler than its features
  imply, from every partner and at every distance. That points to the station itself,
  not to the pairing. Possible causes:
  - unmapped shade or irrigation;
  - siting, such as height or a radiation shield;
  - a calibration offset.
- **Best cases.** Individual near-zero errors are partly luck. The best whole pairs
  share a stable target: 2968888 by day (vegetation, shaded) and 2253106 at night.
  Their anomaly varies little, so any reasonable partner predicts them well.
- **Wind.** Error falls as wind rises, for both B0 and the model, because mixing brings
  sensors closer together. The model's skill over B0 stays roughly constant (day
  0.61–0.63, night 0.56–0.61). So wind makes the task easier but does not change how
  much the model adds. The ≥ 4 m/s bin has only 14–15 hours.""")


nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
with open("notebooks/13_durham_pairs.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote notebook 13 with", len(cells), "cells")
