"""Self-test for src/feature_selection.py: on a synthetic pair table with 3
informative features and 10 pure-noise features, backward elimination must
keep the 3 informative ones and drop all noise.

    .venv/Scripts/python scripts/_selftest_feature_selection.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd

import feature_selection as fs


def synthetic_tables(n_folds=5, n_train=15, n_test=3, n_hours=150, seed=0):
    rng = np.random.default_rng(seed)
    sensors = np.arange(n_folds * n_test + n_train)
    tables = []
    for k in range(n_folds):
        test_s = sensors[k * n_test:(k + 1) * n_test]
        train_s = np.setdiff1d(sensors, test_s)[:n_train]

        def rows(targets, partners):
            # like the real table: the target's features and label are shared by
            # all partner rows of the same target-hour; only partner-side noise differs
            out = []
            n = n_hours
            for t in targets:
                base = pd.DataFrame({"edt_datetime": pd.date_range("2024-07-01", periods=n, freq="h")})
                for j in range(1, 4):
                    base[f"inf{j}"] = rng.normal(size=n)
                for j in range(1, 6):
                    base[f"noise{j}"] = rng.normal(size=n)
                base["temp_anom"] = (2 * base["inf1"] + np.sin(2 * base["inf2"]) + 0.8 * base["inf3"] * base["inf1"]
                                     + 0.3 * rng.normal(size=n))
                for p in rng.choice([q for q in partners if q != t], 4, replace=False):
                    df = base.copy()
                    df["target"], df["partner"], df["dist_m"] = t, p, rng.uniform(100, 5000)
                    for j in range(6, 11):
                        df[f"noise{j}"] = rng.normal(size=n)  # partner-side noise
                    out.append(df)
            return pd.concat(out, ignore_index=True)

        tables.append((rows(train_s, train_s), rows(test_s, train_s)))
    return tables


tables = synthetic_tables()
feats = [f"inf{j}" for j in range(1, 4)] + [f"noise{j}" for j in range(1, 11)]
clusters = fs.correlation_clusters(tables[0][0], feats)
assert len(clusters) == 13, f"independent features should each be their own cluster, got {len(clusters)}"
res = fs.backward_elimination(tables, clusters, "xgb",
                              dict(n_estimators=150, max_depth=4, learning_rate=0.1), n_repeats=2, seed=0)
print(res["curve"][["step", "n_features", "median_RMSE", "se", "dropped"]].to_string())
chosen = sorted(res["chosen_clusters"])
print("chosen:", chosen)
assert chosen == ["inf1", "inf2", "inf3"], chosen
print("FEATURE-SELECTION SELF-TEST PASSED")
