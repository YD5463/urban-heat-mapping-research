"""Self-test for src/pair_features.py (plan section 7, checks 1-2).

Run from the repo root:  .venv/Scripts/python scripts/_selftest_pair_features.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))  # urbansense_common paths are notebooks/-relative

import numpy as np
import pandas as pd

from urbansense_common import load_data, sensor_level_split, SENSOR_INFO_PATH
from pair_features import (PairBuilder, train_pairs, pair_id, get_or_create_splits, sensor_folds,
                           pair_split_folds, lockbox_split, assert_pair_no_leakage, all_features, TARGET)

data = load_data(geo=True)
info = pd.read_csv(SENSOR_INFO_PATH)
pb = PairBuilder(data, info)

# --- 1. three sensors: one row per unordered pair per hour
three = sorted(data["Sensor_ID"].unique())[:3]
tp = train_pairs(three)
assert len(tp) == 3 and len({tuple(sorted(p)) for p in tp}) == 3
tab = pb.build(tp)
assert not tab.duplicated(["pair_id", "edt_datetime"]).any(), "pair appears twice in one hour"
assert tab.groupby("pair_id")["target"].nunique().max() == 1, "pair seen in two directions"
# per hour: at most 3 rows
assert tab.groupby("edt_datetime").size().max() <= 3

# values match raw data
raw = data.set_index(["Sensor_ID", "edt_datetime"])[TARGET]
row = tab.sample(1, random_state=0).iloc[0]
t = row["edt_datetime"]
assert np.isclose(row[TARGET], raw.loc[(row["target"], t)])
assert np.isclose(row["dT_P"], raw.loc[(row["partner"], t)])
lag = raw.get((row["partner"], t - pd.Timedelta(hours=1)), np.nan)
assert (np.isnan(lag) and np.isnan(row["dT_P_lag1"])) or np.isclose(lag, row["dT_P_lag1"])
assert np.isclose(row["dNDVI"], row["NDVI"] - row["NDVI_P"])
assert np.isclose(row["delev"], row["elev"] - row["elev_P"])
# distance symmetric, bearing flips by pi
x, p = int(row["target"]), int(row["partner"])
assert np.isclose(pb.dist.loc[x, p], pb.dist.loc[p, x])
diff = (pb.bearing.loc[x, p] - pb.bearing.loc[p, x]) % (2 * np.pi)
assert abs(diff - np.pi) < 0.01
# the target's own measurement is never a feature
for f in all_features("day"):
    assert not np.allclose(tab[f].values, tab[TARGET].values), f"{f} equals the target"
print("check 1 passed: pair table structure and values")

# --- splits: global frozen directions, write-once file
import tempfile, json
assert train_pairs(three) == tp
tr, lb = sensor_level_split(data)
dev = [int(s) for s in tr]
tmp = os.path.join(tempfile.mkdtemp(), "splits.json")
splits = get_or_create_splits(tmp, data, tr, lb)
mtime = os.path.getmtime(tmp)
splits2 = get_or_create_splits(tmp, data, tr, lb)
assert os.path.getmtime(tmp) == mtime and splits2 == splits, "splits file was rewritten"
assert len(splits["directions"]) == 741
folds = sensor_folds(splits)
assert len(folds) == 9 and all(len(f["test_sensors"]) == 3 and len(f["train_pairs"]) == 276 for f in folds)
assert sorted(s for f in folds for s in f["test_sensors"]) == sorted(dev), "each dev sensor tested once"
seen = {}
for f in folds:
    for t, p in f["train_pairs"] + f["test_pairs"]:
        k = pair_id(t, p)
        assert seen.setdefault(k, (t, p)) == (t, p), "pair used in two directions across folds"
test_uses = [pair_id(t, p) for f in folds for t, p in f["test_pairs"]]
assert len(test_uses) == len(set(test_uses)), "a dev pair is evaluated more than once"
n_partners = pd.Series({t: sum(1 for tt, _ in f["test_pairs"] if tt == t) for f in folds for t in f["test_sensors"]})
print("partners per dev test sensor: min", n_partners.min(), "median", n_partners.median(), "max", n_partners.max())
lbx = lockbox_split(splits)
assert len(lbx["test_pairs"]) == 12 * 27 and all(t in splits["lockbox"] for t, _ in lbx["test_pairs"])
flip_share = np.mean([a > b for a, b in train_pairs(dev)])
print(f"share of dev pairs where target has the larger id: {flip_share:.2f} (should be ~0.5)")

# --- 2. leakage assert
f = folds[0]
trn = pb.build(f["train_pairs"][:20])
tst = pb.build(f["test_pairs"][:10])
assert_pair_no_leakage(trn, tst, f["test_sensors"], splits)

bad = pb.build([(f["train_sensors"][0], f["test_sensors"][0])])
try:
    assert_pair_no_leakage(pd.concat([trn, bad]), tst, f["test_sensors"])
    raise SystemExit("FAIL: test sensor as a training partner was not caught")
except AssertionError:
    pass
a, b = f["train_pairs"][0]
rev = pb.build([(b, a)])
try:
    assert_pair_no_leakage(pd.concat([trn, rev]), tst, f["test_sensors"])
    raise SystemExit("FAIL: reversed copy of a pair was not caught")
except AssertionError:
    pass
for pf in pair_split_folds(splits):
    assert not (set(pf["train_pairs"]) & set(pf["test_pairs"]))
    assert len(pf["train_pairs"]) + len(pf["test_pairs"]) == 351
print("check 2 passed: leakage asserts catch both violations")
print("ALL PAIR SELF-TESTS PASSED")
