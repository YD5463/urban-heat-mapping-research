"""Generator for notebooks/12_ramat_gan_baselines.ipynb.

Adapts notebooks/02_baselines.ipynb's harness to Ramat Gan's cleaned data
(Phases A-E of the data-adaptation plan), and runs it twice: on the full
26-sensor network, and on just the dense ~700m cluster identified in
notebook 11, via LOSO (small-N, same protocol as notebooks 05-09) --
comparing whether the dense cluster alone predicts noticeably better than
the full, spatially-skewed network.
"""
import nbformat as nbf

cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

md("""# 12 — Ramat Gan baselines: full network vs. dense cluster

Runs an adapted version of notebook 02's baseline harness on Ramat Gan's
cleaned data (26 sensors, hourly, after dropping sensors 12/13/16 -- see
`scripts/build_ramat_gan_data.py`), real coastal-distance / sea-breeze
features (`src/coastal_features.py`), and real IMS wind data
(`scripts/fetch_ims_ramat_gan.py`) feeding the dynamic wind-exposure
features and the day/night split.

Two deliberate departures from Durham's notebook 02, both explained where
they first matter below:
- **Baselines**: global mean, hour-of-day climatology mean (replaces the
  landcover-stratified mean -- no landcover source exists for Ramat Gan
  yet), and linear regression on a small, pre-registered feature set.
  Durham's literal zero-model doesn't translate here (it's only a strong
  baseline because Durham's target is an ERA5-subtracted anomaly; Ramat
  Gan has no ERA5 feed, so the target is raw temperature).
- **Evaluation protocol**: leave-one-sensor-out (LOSO), the same small-N
  protocol notebooks 05-09 use for Durham's own network-signal work,
  instead of a single random train/test split -- more stable with only
  26 (or fewer, in the cluster-only run) independent sensors.
""")

code("""import sys
sys.path.append("../src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from ramat_gan_common import load_data, split_day_night
from temporal_features import add_temporal_features
from spatial_cv import loso, per_sensor_metrics, sensor_bootstrap_ci

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 60)
""")

md("""## 1. Load data and build the feature set

`load_data(geo=True)` chains Phase A's cleaned hourly readings, Phase B's
real IMS series (used here for the day/night split), and Phase C/D's static
geo + coastal-distance table (`data/processed/static_geo_ramat_gan.parquet`).
""")

code("""data = load_data(geo=True)
data = add_temporal_features(
    data, time_col="local_datetime", temp_col="Temperature",
    rad_col=None, precip_col=None, is_day_col="is_day",
)
print(f"{len(data):,} rows, {data['Sensor_ID'].nunique()} sensors")
print("date range:", data["local_datetime"].min(), "to", data["local_datetime"].max())
""")

md("""**Feature set.** `static_geo_ramat_gan.parquet` has 45 geo columns, but
6 are unusable (all-NaN) because Ramat Gan's already-downloaded Sentinel-2
bands turned out to be all-zero (`roof_albedo_250`, `roof_dark_frac_250`,
`roof_bright_100`, `roof_dark_frac_100`, `roof_solar_frac_100`,
`fetch_ndvi_500_mean` -- a pre-existing data-fetch issue, not something
from this pass; re-fetching Sentinel-2 for Ramat Gan is a separate
follow-up). Of the 39 remaining, most are per-sensor **constants** with
only 26 unique sensors behind them -- exactly the small-N, many-collinear-columns
risk Durham's own geo-ablation (`report/summary.tex`, "Extending to
Geo-Morphological Features") hit and deliberately worked around by
pre-registering a small feature subset per family rather than using every
computed column. We do the same here: one or two features per family,
weighted toward the project's own stated hypothesis for this city (sea
breeze / coastal proximity dominant, topography/morphology expected to
matter little, unlike flat inland Durham).""")

code("""X_NAMES_RAMAT_GAN = [
    # Coastal / sea-breeze exposure -- the primary hypothesis for this city
    "dist_to_coast", "wnw_exposure", "wind_eff_mean", "fai_upwind_250_mean",
    # One control column per other family (pre-registered, not cherry-picked)
    "svf_full", "elev", "lp_100",
    # Solar position + causal thermo-history (F1), same role as in Durham
    "zenith_angle", "hour_sin", "hour_cos",
    "dT2m_1h", "dT2m_3h", "tmax_prev_day", "hours_since_transition",
]
missing = [c for c in X_NAMES_RAMAT_GAN if c not in data.columns]
print("missing columns:", missing)
data[X_NAMES_RAMAT_GAN].isna().mean().sort_values(ascending=False)
""")

md("""## 2. Baseline-fitting harness (LOSO)

Mirrors notebook 02's `fit_eval_baselines`, adapted: LOSO folds instead of
one split, global-mean / hour-of-day-climatology / linear-regression models
instead of Durham's zero-model / landcover-stratified-mean / linear
regression, and `sensor_bootstrap_ci` (same utility notebooks 05-09 use)
for a confidence interval on the median per-sensor RMSE.""")

code("""def fit_eval_baselines(data, sensor_ids, X_names, target_col="Temperature"):
    day, night = split_day_night(data)
    rows = []
    for period_name, df in [("day", day), ("night", night)]:
        df = df.dropna(subset=[target_col] + X_names).reset_index(drop=True)
        folds = loso([s for s in sensor_ids if s in df["Sensor_ID"].unique()])

        y_true_all, pred_global, pred_clim, pred_lr, sensor_all = [], [], [], [], []
        for train_ids, test_ids in folds:
            train_mask = df["Sensor_ID"].isin(train_ids)
            test_mask = df["Sensor_ID"].isin(test_ids)
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue
            y_train = df.loc[train_mask, target_col]
            y_test = df.loc[test_mask, target_col]

            pred_global.append(np.full(len(y_test), y_train.mean()))

            train_hour = df.loc[train_mask, "local_datetime"].dt.hour
            clim = y_train.groupby(train_hour).mean()
            test_hour = df.loc[test_mask, "local_datetime"].dt.hour
            pred_clim.append(test_hour.map(clim).fillna(y_train.mean()).values)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(df.loc[train_mask, X_names].values)
            X_test = scaler.transform(df.loc[test_mask, X_names].values)
            lr = LinearRegression().fit(X_train, y_train)
            pred_lr.append(lr.predict(X_test))

            y_true_all.append(y_test.values)
            sensor_all.append(df.loc[test_mask, "Sensor_ID"].values)

        y_true_all = np.concatenate(y_true_all)
        sensor_all = np.concatenate(sensor_all)
        for model_name, preds in [
            ("Global mean", np.concatenate(pred_global)),
            ("Hour-of-day climatology", np.concatenate(pred_clim)),
            ("Linear regression (pre-registered features)", np.concatenate(pred_lr)),
        ]:
            per_sensor = per_sensor_metrics(y_true_all, preds, sensor_all)
            ci = sensor_bootstrap_ci(per_sensor["RMSE"])
            rows.append({
                "period": period_name, "model": model_name,
                "median_RMSE": ci["median"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                "n_sensors": per_sensor["sensor"].nunique(), "n_rows": len(y_true_all),
            })
    return pd.DataFrame(rows)
""")

md("""## 3. Run A — full network (26 sensors)""")

code("""all_sensor_ids = sorted(data["Sensor_ID"].unique())
results_full = fit_eval_baselines(data, all_sensor_ids, X_NAMES_RAMAT_GAN)
results_full
""")

md("""## 4. Run B — dense cluster only

Identifies the dense cluster the same way notebook 11 did: sensors within
150m of their nearest neighbor (not a hardcoded serial list), rather than
an arbitrary k-means split.""")

code("""sensor_info = data.groupby("Sensor_ID")[["Lat", "Lon"]].first().reset_index()
# metres-accurate enough at this scale via a local equirectangular approx (city is ~5km across)
lat0 = np.radians(sensor_info["Lat"].mean())
x_m = (sensor_info["Lon"] - sensor_info["Lon"].mean()) * 111_320 * np.cos(lat0)
y_m = (sensor_info["Lat"] - sensor_info["Lat"].mean()) * 110_540
tree = cKDTree(np.c_[x_m, y_m])
dist, _ = tree.query(np.c_[x_m, y_m], k=2)
sensor_info["nn_dist_m"] = dist[:, 1]
dense_ids = sensor_info.loc[sensor_info["nn_dist_m"] < 150, "Sensor_ID"].tolist()
print(f"{len(dense_ids)} / {len(sensor_info)} sensors in the dense cluster")

data_dense = data[data["Sensor_ID"].isin(dense_ids)]
results_dense = fit_eval_baselines(data_dense, dense_ids, X_NAMES_RAMAT_GAN)
results_dense
""")

md("""## 5. Full network vs. dense cluster — side by side""")

code("""compare = pd.concat(
    [results_full.assign(network="full"), results_dense.assign(network="dense_cluster")],
    ignore_index=True,
)
compare = compare.sort_values(["period", "model", "network"])
compare[["period", "model", "network", "n_sensors", "median_RMSE", "ci_low", "ci_high"]]
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
for ax, period in zip(axes, ["day", "night"]):
    sub = compare[compare["period"] == period]
    sns.barplot(data=sub, x="model", y="median_RMSE", hue="network", ax=ax)
    ax.set_title(f"{period.capitalize()}")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylabel("Median per-sensor RMSE (°C)")
plt.tight_layout()
plt.show()
""")

md("""## 6. Reading the comparison

If the dense cluster's linear-regression RMSE is meaningfully lower than
the full network's, that's consistent with notebook 11's own finding (the
dense cluster is where most of the spatial structure/redundancy actually
sits) and with Durham's own stress-test result (`report/summary.tex`,
Section 5): a network predicts best where it's actually dense, and
degrades where a target location has no nearby representative sensor. This
is exactly the caveat to bring to Oren alongside these numbers -- a strong
dense-cluster result should not be read as "the network is ready," given
how little of the city that cluster actually covers (notebook 11, Section 3).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
}

with open("notebooks/12_ramat_gan_baselines.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote notebook 12 with", len(cells), "cells")
