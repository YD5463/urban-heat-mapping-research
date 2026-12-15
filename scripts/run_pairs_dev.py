"""Pre-computes every cached result notebook 13 reads (dev set only; the
lockbox is never touched here). Safe to re-run: finished pieces are cached
under data/results/pairs/ and skipped.

    .venv/Scripts/python scripts/run_pairs_dev.py            # everything
    .venv/Scripts/python scripts/run_pairs_dev.py tune main  # selected stages
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))

import pair_experiment as pe

stages = sys.argv[1:] or ["tune", "main", "variants"]
ctx = pe.Ctx()

if "tune" in stages:
    for model in ["xgb", "rf", "tabnet"]:
        for period in pe.PERIODS:
            pe.tune(ctx, model, period)

if "main" in stages:
    pe.run_main(ctx)

if "variants" in stages:
    for period in pe.PERIODS:
        for name, fn in pe.CONTROLS.items():
            pe.run_variant(ctx, name, period, transform=fn)
        for name, feats in pe.ablation_sets(period).items():
            pe.run_variant(ctx, "abl_" + name.split("_")[0], period, features=feats)
        for r in (500, 1000, 2000):
            pe.run_variant(ctx, f"buffer_{r}", period, test_filter=pe.buffered_filter(r))
        pe.run_variant(ctx, "time_jul_aug", period, time_split=True)
        pe.run_pair_split(ctx, period)

print("ALL STAGES DONE", stages, flush=True)
