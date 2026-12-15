"""Generator for notebooks/15_durham_pairs_lockbox.ipynb.

Opens the 12-sensor lockbox ONCE with the frozen choice from notebook 13
(dev_choice.json: model + aggregation) and the frozen feature list from
notebook 14 (selected_features.json). The result is written once to
lockbox_result.json; re-running the notebook only re-displays it."""
import nbformat as nbf

cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md("""# 15 — Pairs experiment: lockbox (opened once)

- **Train:** all 351 dev–dev pairs (each in its frozen direction), 27 dev sensors.
- **Test:** the 12 lockbox sensors, each predicted from all 27 dev partners
  (lockbox–dev pairs are frozen with target = lockbox sensor).
- **Frozen before opening:** model + aggregation (`dev_choice.json`, notebook 13),
  feature list (`selected_features.json`, notebook 14), hyperparameters (tuned on dev).
- **Compared with:** Z0 (= ERA5) and B1 (paper's single-sensor XGBoost),
  both trained on the same 27 dev sensors and scored on the same sensor-hours.
- Reference only: M1-net lockbox day RMSE 1.101 (notebook 07).
""")

code("""import sys
sys.path.insert(0, "../src")
import warnings
warnings.filterwarnings("ignore")
import json, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import pair_experiment as pe
import pair_models as pm
from pair_features import lockbox_split, assert_pair_no_leakage, TARGET, TIME
from spatial_cv import sensor_bootstrap_ci

RESULT = f"{pe.RESULTS}/lockbox_result.json"
choice = json.load(open(f"{pe.RESULTS}/dev_choice.json"))
selected = json.load(open(f"{pe.RESULTS}/selected_features.json"))
print("frozen choice:", choice["model"], "/", choice["aggregation"])
print({p: len(v) for p, v in selected.items()}, "features")
""")

code("""if os.path.exists(RESULT):
    print("Lockbox already opened -- showing the stored result, not re-fitting.")
    result = json.load(open(RESULT))
else:
    ctx = pe.Ctx()
    lb = lockbox_split(ctx.splits)
    model, aggm = choice["model"], choice["aggregation"]
    result = {"choice": choice, "periods": {}}
    for period in pe.PERIODS:
        feats = selected[period]
        params = pe.tuned_params(model, period)
        trn = ctx.pb.build(lb["train_pairs"], period)
        tst = ctx.pb.build(lb["test_pairs"], period)
        assert_pair_no_leakage(trn, tst, lb["test_sensors"], ctx.splits)
        tst["pred"] = pm.fit_predict(model, trn, tst, feats, params)
        trust = None
        if aggm == "trust":
            oofs = []
            for g in pe._inner_groups(lb["train_sensors"]):
                trp, tep = pe._inner_split(ctx, lb["train_sensors"], g)
                a, b = ctx.pb.build(trp, period), ctx.pb.build(tep, period)
                b["pred"] = pm.fit_predict(model, a, b, feats, params)
                oofs.append(b)
            trust = pm.fit_trust_model(pd.concat(oofs, ignore_index=True))
        agg = pm.aggregate(tst, trust_model=trust)[["target", TIME, TARGET, "n_partners", aggm]]
        agg = agg.rename(columns={aggm: "P"})
        fold = {"train_sensors": lb["train_sensors"], "test_sensors": lb["test_sensors"]}
        agg = agg.merge(pe.b1_predictions(ctx, fold, period), on=["target", TIME], how="left").dropna(subset=["B1"])
        agg["Z0"] = 0.0
        per = {c: pm.per_sensor(agg, c) for c in ["P", "B1", "Z0"]}
        mse = {c: ((agg[c] - agg[TARGET]) ** 2).groupby(agg["target"]).mean() for c in per}
        res = {}
        for c in per:
            ci = sensor_bootstrap_ci(per[c]["RMSE"])
            res[c] = {"median_RMSE": ci["median"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                      "median_MBE": float(per[c]["MBE"].median())}
        for ref in ["Z0", "B1"]:
            res["P"][f"skill_vs_{ref}"] = float(1 - (mse["P"] / mse[ref]).median())
            res["P"][f"p_vs_{ref}"] = float(wilcoxon(per["P"]["RMSE"], per[ref]["RMSE"]).pvalue)
        res["per_sensor"] = pd.DataFrame({c: per[c]["RMSE"] for c in per}).round(4).reset_index().to_dict("records")
        res["n_sensor_hours"] = int(len(agg))
        result["periods"][period] = res
    json.dump(result, open(RESULT, "w"), indent=1, default=float)

for period, res in result["periods"].items():
    print(f"=== {period}  ({res['n_sensor_hours']} sensor-hours)")
    display(pd.DataFrame({c: res[c] for c in ["P", "B1", "Z0"]}).T.round(4))
    display(pd.DataFrame(res["per_sensor"]))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
with open("notebooks/15_durham_pairs_lockbox.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote notebook 15 with", len(cells), "cells")
