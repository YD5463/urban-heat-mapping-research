"""Generator for notebooks/14_durham_pairs_feature_selection.ipynb (dev only).
Heavy parts are pre-computed by scripts/run_pairs_select.py."""
import nbformat as nbf

cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# 14 — Pairs experiment: feature importance and feature selection (dev only)

Goal: find which of the pre-registered pair features help predict an
**unseen** sensor, drop the rest, and freeze a smaller feature list
(`data/results/pairs/selected_features.json`, write-once) for the lockbox run
(notebook 15) and the future attention model.

Every importance number here is measured on **held-out sensors** (the 9 outer
sensor folds of notebook 13). Built-in training importance is not used,
because with 27 sensors a static feature can look important just by letting
the model recognise a sensor.

Steps:
1. **Correlation clusters**: features with |Spearman ρ| > 0.8 are grouped and
   treated as one unit (otherwise two correlated features hide each other).
2. **Importance, three ways**: grouped permutation importance (XGB, primary;
   RF), mean |SHAP| (XGB), TabNet's attention-mask importance.
3. **Probe features**: 3 per-row noise columns and 2 per-sensor random
   constants. A real cluster must beat the strongest probe.
4. **Backward elimination** (P-XGB): drop everything below the probe threshold,
   then drop the least important cluster one at a time, refitting each time.
   Choose the smallest set within 1 SE of the best RMSE (one-standard-error rule).
5. **Stability**: repeated with 3 seeds (training-row subsample and
   permutation randomness; the fold assignment itself stays frozen, as
   `splits.json` requires). A cluster is kept if chosen in ≥ 2 of 3 seeds.
6. **Confirmation**: XGB, RF and TabNet re-run on the reduced set, plus the
   negative controls.

Compute-budget settings (documented): elimination refits use a 50% subsample
of training rows and 2 permutation repeats per cluster; the step-2 importance
uses full rows with 5 repeats (XGB) and 3 repeats (RF).

**Honest-number caveat:** the reduced set is chosen on the same dev sensors it
is evaluated on, so its dev RMSE is slightly optimistic. The unbiased number
is the lockbox (notebook 15).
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
import pair_selection as ps
import feature_selection as fs
from pair_features import feature_groups, all_features, TARGET, TIME

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 40, "display.width", 200, "display.max_colwidth", 80)
ctx = pe.Ctx()
""")

md("""## 1. Correlation clusters""")

code("""CL = {p: ps.clusters(ctx, p) for p in pe.PERIODS}
for p in pe.PERIODS:
    multi = {k: v for k, v in CL[p].items() if len(v) > 1}
    print(f"{p}: {len(all_features(p))} features -> {len(CL[p])} clusters; multi-feature clusters:")
    for k, v in multi.items():
        print("   ", v)
""")

md("""## 2–3. Importance on held-out sensors, with probes

Bars: mean increase in per-sensor RMSE (°C) when the cluster is scrambled on
the test sensors, with a 95% CI over the 9 folds. Dashed line = strongest
probe (noise floor).""")

code("""IMP = {}
for p in pe.PERIODS:
    xgb = pd.read_pickle(f"{ps.SEL}/importance_xgb_{p}.pkl")
    rf = pd.read_pickle(f"{ps.SEL}/importance_rf_{p}.pkl")
    IMP[p] = (xgb, rf)
    s = xgb["summary"]
    probe_max = s.loc[fs.PROBES, "mean"].max()
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(s) + 1))
    colors = ["#c44" if n in fs.PROBES else ("#3a7" if m > probe_max else "#aaa") for n, m in zip(s.index, s["mean"])]
    ax.barh(s.index, s["mean"], xerr=[s["mean"] - s["ci_low"], s["ci_high"] - s["mean"]], color=colors)
    ax.axvline(probe_max, ls="--", c="#c44", label="strongest probe")
    ax.invert_yaxis(); ax.set_xlabel("increase in per-sensor RMSE (°C)")
    ax.set_title(f"{p}: grouped permutation importance (P-XGB, held-out sensors)"); ax.legend()
    plt.tight_layout(); plt.show()
""")

code("""for p in pe.PERIODS:
    print(f"--- {p}: mean |SHAP| (P-XGB, test rows), top 20")
    display(IMP[p][0]["shap"].head(20).round(4).to_frame("mean_abs_shap").T)
""")

md("""### Cross-model agreement
Rank of each cluster under XGB permutation, RF permutation and TabNet's
attention mask. **robust** = in the top half for at least 2 of the 3 models.
This is reported as a check on the final list; it does not override the
elimination result.""")

code("""AGREE = {}
for p in pe.PERIODS:
    AGREE[p] = ps.agreement_table(IMP[p][0]["summary"], IMP[p][1]["summary"], ps.tabnet_builtin(p, CL[p]), CL[p])
    print(p); display(AGREE[p].round(4))
""")

md("""## 4. Backward elimination (3 seeds)""")

code("""ELIM = {p: [pd.read_pickle(f"{ps.SEL}/elim_{p}_seed{s}.pkl") for s in ps.SEEDS] for p in pe.PERIODS}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, p in zip(axes, pe.PERIODS):
    for s, r in zip(ps.SEEDS, ELIM[p]):
        c = r["curve"]
        ax.errorbar(c["n_features"], c["median_RMSE"], yerr=c["se"], marker="o", ms=3, capsize=2,
                    label=f"seed {s} (chosen: {c.loc[c['step'] == r['chosen_step'], 'n_features'].iloc[0]} features)")
    ax.set_xlabel("number of features"); ax.set_ylabel("median per-sensor RMSE (°C)")
    ax.set_title(f"{p}: RMSE vs. number of features"); ax.legend()
plt.tight_layout(); plt.show()
for p in pe.PERIODS:
    r = ELIM[p][0]
    print(f"{p} seed 0: probe threshold {r['probe_threshold']:.4f}; dropped by probes: {r['dropped_by_probe']}")
    display(r["curve"][["step", "n_features", "median_RMSE", "se", "dropped"]].round(4))
""")

md("""## 5. Stable selection and the frozen feature list""")

code("""selected = ps.write_selected(ctx)
for p in pe.PERIODS:
    keep, feats, votes = ps.select(ctx, p)
    print(f"--- {p}: {len(feats)} of {len(all_features(p))} features kept")
    v = votes.sort_values(ascending=False).to_frame("votes (of 3 seeds)")
    v["robust_across_models"] = AGREE[p]["robust"].reindex(v.index)
    display(v)
    not_robust = [k for k in keep if not AGREE[p].loc[k, "robust"]]
    if not_robust:
        print("  kept but NOT robust across models (flag):", not_robust)
print(json.dumps(selected, indent=1))
""")

md("""### How the kept features split into tokens for the attention model
Target token = the target's own site + the weather. Partner token = partner
reading, partner site, differences, geometry.""")

code("""for p in pe.PERIODS:
    g = feature_groups(p)
    tgt = [f for f in selected[p] if f in g["G0_meteo"] + g["G1_static_X"]]
    prt = [f for f in selected[p] if f not in tgt]
    print(f"{p}\\n  target token : {tgt}\\n  partner token: {prt}")
""")

md("""## 6. Confirmation: full vs. reduced feature set (dev)""")

code("""def main_agg(model, period):
    fr = [pd.read_parquet(f"{pe.RESULTS}/pred_{model}_{period}_f{k}.parquet") for k in range(1, 10)]
    return pd.concat(fr, ignore_index=True).rename(columns={f"{model}__mean": "mean"})

rows = []
for p in pe.PERIODS:
    for m in ["xgb", "rf", "tabnet"]:
        full = pm.per_sensor(main_agg(m, p), "mean")["RMSE"]
        red = pm.per_sensor(ps.run_model_on_folds(ctx, m, p, selected[p], "reduced"), "mean")["RMSE"]
        rows.append({"period": p, "model": m, "full_median_RMSE": full.median(), "reduced_median_RMSE": red.median(),
                     "n_features_full": len(all_features(p)), "n_features_reduced": len(selected[p]),
                     "p_wilcoxon": wilcoxon(full, red.loc[full.index]).pvalue})
pd.DataFrame(rows).round(4)
""")

code("""rows = []
for p in pe.PERIODS:
    real = pm.per_sensor(ps.run_model_on_folds(ctx, "xgb", p, selected[p], "reduced"), "mean")["RMSE"]
    rows.append({"period": p, "variant": "REAL (reduced set)", "median_RMSE": real.median()})
    for name in pe.CONTROLS:
        v = pm.per_sensor(pe.run_variant(ctx, "sel_" + name, p, features=selected[p]), "mean")["RMSE"]
        rows.append({"period": p, "variant": name, "median_RMSE": v.median(),
                     "worse_than_real_%": 100 * (v.median() / real.median() - 1),
                     "p_vs_real": wilcoxon(v.loc[real.index], real).pvalue})
pd.DataFrame(rows).round(4)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
with open("notebooks/14_durham_pairs_feature_selection.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote notebook 14 with", len(cells), "cells")
