"""Pre-computes notebook 16 (Oren's pairwise LOSO experiment). Cached and
safe to re-run:

    .venv/Scripts/python scripts/run_oren_pairs.py

Order: fast learners (LightGBM, XGBoost, Ridge) on B1/M2/M3 -> feature
selection on M3 -> CatBoost on B1/M2/M3 -> reduced M3 ('M3sel') with all
four learners."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))

import warnings
warnings.filterwarnings("ignore")

import oren_pairs as op
import oren_selection as osel

od = op.OrenData()
for learner in ["lgbm", "xgb", "ridge"]:
    for regime in op.REGIMES:
        for cfg in op.LEARNED:
            op.run_loso(od, regime, cfg, learner)
print("FAST LEARNERS DONE", flush=True)

for regime in op.REGIMES:
    osel.clusters(od, regime)
    for seed in osel.SEEDS:
        osel.elimination(od, regime, seed)
selected = osel.write_selected(od)
print("SELECTED", {r: len(v) for r, v in selected.items()}, flush=True)

for regime in op.REGIMES:
    for cfg in op.LEARNED:
        op.run_loso(od, regime, cfg, "catboost")
print("CATBOOST DONE", flush=True)

for regime in op.REGIMES:
    for learner in op.LEARNERS:
        op.run_loso(od, regime, "M3sel", learner, feats=selected[regime])
print("ALL DONE", flush=True)
