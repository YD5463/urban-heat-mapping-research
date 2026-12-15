"""Pre-computes notebook 14 (feature importance and selection, dev only).
Needs notebook 13's results (tuned params, TabNet importances) first:
run scripts/run_pairs_dev.py before this. Safe to re-run (cached).

    .venv/Scripts/python scripts/run_pairs_select.py
"""
import gc
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))

import pair_experiment as pe
import pair_selection as ps

ctx = pe.Ctx()
for period in pe.PERIODS:
    tables = ps.fold_tables(ctx, period)
    cl = ps.clusters(ctx, period, tables)
    print(period, len(cl), "clusters", flush=True)
    ps.importance(ctx, period, "xgb", tables, cl, n_repeats=5)
    ps.importance(ctx, period, "rf", tables, cl, n_repeats=3)
    for seed in ps.SEEDS:
        ps.elimination(ctx, period, seed, tables, cl)
    del tables
    gc.collect()

selected = ps.write_selected(ctx)
for period in pe.PERIODS:
    tables = ps.fold_tables(ctx, period)
    for model in ["xgb", "rf", "tabnet"]:
        ps.run_model_on_folds(ctx, model, period, selected[period], "reduced", tables)
    del tables
    gc.collect()
    for name, fn in pe.CONTROLS.items():
        pe.run_variant(ctx, "sel_" + name, period, transform=fn, features=selected[period])
print("SELECTION DONE", flush=True)
