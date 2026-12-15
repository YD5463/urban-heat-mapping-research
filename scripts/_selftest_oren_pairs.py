"""Self-test for src/oren_pairs.py (run from the repo root):

    .venv/Scripts/python scripts/_selftest_oren_pairs.py

Checks the ordered-pair table, the day/night partition, the nested feature
sets and the leave-one-station-out leakage rule in all 39 folds."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import oren_pairs as op

od = op.OrenData()
ns = len(od.sensors)
assert ns == 39, ns

# day/night partition of hours
d, n = od.regime_hours("day"), od.regime_hours("night")
assert not np.intersect1d(d, n).size and len(d) + len(n) == len(od.times)
print(f"hours: day {len(d)}, night {len(n)}")

for regime in op.REGIMES:
    df = od.table(regime)
    # row count = number of observed ordered pairs (i != j) per hour
    W = od.T[od.regime_hours(regime)]
    obs = (~np.isnan(W)).sum(1)
    assert len(df) == int((obs * (obs - 1)).sum()), "row count"
    assert (df["i"] != df["j"]).all()
    # target matches the raw readings
    assert np.allclose(df[op.Y], df["T_i"] - df["T_j"], atol=1e-4)
    # (i, j) and (j, i) are both present and antisymmetric
    a = df.set_index(["t", "i", "j"])[op.Y]
    b = df.set_index(["t", "j", "i"])[op.Y]
    b.index.names = ["t", "i", "j"]
    assert np.allclose(a.sort_index().values, -b.sort_index().values, atol=1e-4)
    # differences, symmetric/antisymmetric geometry
    for s in op.static_short(regime):
        assert np.allclose(df[f"d{s}"], df[f"{s}_i"] - df[f"{s}_j"], atol=1e-5)
    g = df.drop_duplicates(["i", "j"]).set_index(["i", "j"])
    g2 = g.copy()
    g2.index = g2.index.swaplevel()
    g2 = g2.loc[g.index]
    assert np.allclose(g["dist_m"], g2["dist_m"]) and np.allclose(g["delev"], -g2["delev"], atol=1e-4)
    assert (g["same_landcover"] == g2["same_landcover"]).all()
    assert np.corrcoef(g["bearing_sin"], -g2["bearing_sin"])[0, 1] > 0.99, "bearing should flip by ~pi"
    # day/night rule
    z = df["zenith_angle"] if regime == "day" else od.meteo["zenith_angle"].values[df["t"]]
    assert ((np.asarray(z) < 90) == (regime == "day")).all()
    # nested configurations; no reference reading among the features
    c = op.configs(regime)
    assert set(c["B1"]) < set(c["M2"]) < set(c["M3"])
    assert not {"T_j", "T_i", op.Y} & set(c["M3"])
    if regime == "night":
        assert not {"Albedo_i", "NDMI_i", "surface_solar_radiation_downwards_hourly"} & set(c["M3"])
    # LOSO: asserts run inside folds(); also check every row is tested exactly once
    folds = od.folds(regime)
    cover = np.zeros(len(df), int)
    for q, tr, te in folds:
        cover[te] += 1
        assert len(tr) == min(op.N_TRAIN, int(((df["i"] != q) & (df["j"] != q)).sum()))
    assert (cover == 1).all(), "each row must be a test row exactly once"
    print(f"{regime}: {len(df):,} rows, {df[['i','j']].drop_duplicates().shape[0]} ordered pairs, "
          f"{len(c['M3'])} M3 features; 39 LOSO folds OK")

# a deliberate leak must be caught
df = od.table("day")
q, tr, te = od.folds("day")[0]
bad = np.append(tr, np.flatnonzero(df["j"].values == q)[:1])
try:
    op.assert_loso(df, bad, te, q)
    raise SystemExit("leak not detected")
except AssertionError:
    print("leak check OK")
print("SELFTEST PASSED")
