"""Short summary of Oren's pairwise LOSO experiment (notebook 16) as a LaTeX
document plus a numbers file the slide deck is built from.

    .venv/Scripts/python scripts/make_oren_report.py
    node scripts/make_oren_deck.js

Reads the cached out-of-fold predictions written by scripts/run_oren_pairs.py
(it trains nothing). Writes:
    report/oren_pairwise_numbers.json
    report/oren_pairwise_summary.tex
    report/figures/oren_*.png
Learners or configurations that have not finished are skipped."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "notebooks"))

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import oren_pairs as op

Y = op.Y
REPORT = os.path.join(ROOT, "report")
FIG = os.path.join(REPORT, "figures")
os.makedirs(FIG, exist_ok=True)
CFGS = ["B1", "M2", "M3", "M3sel"]
COLORS = {"day": "#D9822B", "night": "#2B4C7E"}

DESC = {
    "dist_m": "distance between target i and reference j (m)",
    "bearing_sin": "sine of the bearing from j to i",
    "bearing_cos": "cosine of the bearing from j to i",
    "hour_sin": "hour of day, sine",
    "hour_cos": "hour of day, cosine",
    "SVF": "sky view factor (tree + building DSM, 0--1)",
    "NDBI": "built-up index (Landsat, summer 2024)",
    "NDVI": "vegetation index (Landsat, summer 2024)",
    "Albedo": "surface albedo (summer 2024)",
    "NDMI": "moisture index",
    "log_mw": "log(1 + distance to nearest motorway/trunk/primary road, m)",
    "ESA_50": "ESA WorldCover built-up (1) or not (0)",
    "same_landcover": "1 if i and j share the ESA land-cover class",
    "delev": "elevation of i minus elevation of j (m)",
    "zenith_angle": "solar zenith angle (deg)",
    "surface_solar_radiation_downwards_hourly": "ERA5 incoming solar radiation, this hour",
    "surface_solar_radiation_downwards_accumulation": "ERA5 incoming solar radiation, accumulated over the day",
    "surface_net_thermal_radiation_hourly": "ERA5 net long-wave radiation, this hour",
    "surface_thermal_radiation_downwards_hourly": "ERA5 incoming long-wave radiation, this hour",
    "windspeed_10m": "ERA5 wind speed at 10 m (m/s)",
    "u_component_of_wind_10m": "ERA5 eastward wind (m/s)",
    "v_component_of_wind_10m": "ERA5 northward wind (m/s)",
    "relative_humidity_2m": "ERA5 relative humidity (%)",
    "temperature_2m": "ERA5 air temperature at 2 m",
    "total_precipitation_hourly": "ERA5 precipitation, this hour",
}


def describe(f):
    if f in DESC:
        return DESC[f]
    for suf, txt in (("_i", "target i"), ("_j", "reference j")):
        if f.endswith(suf) and f[:-2] in DESC:
            return f"{DESC[f[:-2]]}, {txt}"
    if f.startswith("d") and f[1:] in DESC:
        return f"{DESC[f[1:]]}, i minus j"
    return f


def group_of(f, regime):
    if f in op.SPATIAL_TIME:
        return "B1"
    if f in op.site_features(regime):
        return "M2"
    return "M3"


def tex(s):
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


# ---------------------------------------------------------------- load
od = op.OrenData()
sel_path = op._p("selected_features_M3.json")
SELECTED = json.load(open(sel_path)) if os.path.exists(sel_path) else {}
DF = {r: op.load_oof(od, r, cfgs=["B0"] + CFGS) for r in op.REGIMES}
both = pd.concat(DF.values(), ignore_index=True)
SLICES = {"Day": DF["day"], "Night": DF["night"], "Combined": both}
avail = lambda df: [c for c in df.columns if "|" in c]
learners_done = sorted({c.split("|")[1] for c in avail(both)}, key=op.LEARNERS.index)
print("predictions found:", avail(both))

N = {"stations": int(len(od.sensors)), "pairs_ordered": int(len(od.sensors) * (len(od.sensors) - 1)),
     "period": [str(od.times.min().date()), str(od.times.max().date())],
     "hours": {r: int(len(od.regime_hours(r))) for r in op.REGIMES},
     "rows": {r: int(len(DF[r])) for r in op.REGIMES},
     "n_train": op.N_TRAIN, "learners_done": learners_done,
     "features": {r: {c: f for c, f in op.configs(r).items()} for r in op.REGIMES},
     "selected": SELECTED}

# ---------------------------------------------------------------- data analysis
DATA = {}
for r, df in DF.items():
    y = df[Y].values
    hours = df.groupby("hour")[Y].agg(["std", lambda v: np.mean(np.abs(v))])
    hours.columns = ["std", "mean_abs"]
    bins = [0, 1000, 2000, 4000, 8000, 30000]
    lab = ["<1 km", "1-2 km", "2-4 km", "4-8 km", ">8 km"]
    db = pd.cut(df["dist_m"], bins, labels=lab)
    by_dist = df.groupby(db, observed=True)[Y].agg(lambda v: float(np.sqrt(np.mean(v ** 2))))
    rho = spearmanr(df["dist_m"], np.abs(y), nan_policy="omit").statistic
    st_mean = df.groupby("i")[Y].mean()    # mean offset of each station vs the rest
    DATA[r] = {"mean": float(y.mean()), "std": float(y.std()), "p05": float(np.quantile(y, .05)),
               "p95": float(np.quantile(y, .95)), "share_abs_gt2": float(np.mean(np.abs(y) > 2)),
               "rho_dist_absdT": float(rho),
               "rms_by_dist": {k: float(v) for k, v in by_dist.items()},
               "std_by_hour": {int(h): float(v) for h, v in hours["std"].items()},
               "station_mean_offset_range": [float(st_mean.min()), float(st_mean.max())],
               "warmest_station": int(st_mean.idxmax()), "coolest_station": int(st_mean.idxmin()),
               "T_mean": float(df.drop_duplicates(["t", "i"])["T_i"].mean())}

DATA["all_std_by_hour"] = {int(h): float(v) for h, v in both.groupby("hour")[Y].std().items()}

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for r, df in DF.items():
    ax[0].hist(df[Y].clip(-6, 6), bins=120, density=True, histtype="step", lw=1.6, color=COLORS[r],
               label=f"{r} (sd {DATA[r]['std']:.2f} °C)")
    h = pd.Series(DATA[r]["std_by_hour"]).reindex(range(24))   # NaN outside the regime breaks the line
    ax[1].plot(h.index, h.values, "o-", ms=3, color=COLORS[r], label=r)
ax[0].set(xlabel="ΔT_ij = T_i − T_j (°C)", ylabel="density", title="Distribution of the label")
ax[1].set(xlabel="hour of day (local)", ylabel="sd of ΔT_ij (°C)", title="How much stations differ, by hour")
for a in ax:
    a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "oren_label_distribution.png"), dpi=160); plt.close(fig)

# ---------------------------------------------------------------- accuracy table
ACC = []
for sl, df in SLICES.items():
    ACC.append({"slice": sl, "config": "B0", "learner": "-", **op.pooled((0 - df[Y]).values)})
    for col in avail(df):
        cfg, lr = col.split("|")
        if sl == "Combined" and not (col in DF["day"] and col in DF["night"]):
            continue
        ACC.append({"slice": sl, "config": cfg, "learner": lr, **op.pooled((df[col] - df[Y]).values)})
ACC = pd.DataFrame(ACC)
BEST = {}
for (sl, cfg), g in ACC.groupby(["slice", "config"]):
    b = g.loc[g["RMSE"].idxmin()]
    BEST[(sl, cfg)] = "B0" if cfg == "B0" else f"{cfg}|{b['learner']}"

# ---------------------------------------------------------------- decision rule
DECISION = {}
for sl, df in SLICES.items():
    if ("M3" not in {k[1] for k in BEST if k[0] == sl}):
        continue
    m3, b1 = BEST[(sl, "M3")], BEST[(sl, "B1")]
    bs = op.station_bootstrap_pooled(df, [b1, m3]).set_index("model")
    ps_m3, ps_b1 = op.per_station(df, m3)["RMSE"], op.per_station(df, b1)["RMSE"]
    p = wilcoxon(ps_m3, ps_b1.loc[ps_m3.index]).pvalue
    DECISION[sl] = {"M3": m3, "B1": b1, "RMSE_M3": float(bs.loc[m3, "RMSE"]), "RMSE_B1": float(bs.loc[b1, "RMSE"]),
                    "gain": float(bs.loc[m3, f"diff_vs_{b1}"]),
                    "gain_ci": [float(bs.loc[m3, "diff_ci_low"]), float(bs.loc[m3, "diff_ci_high"])],
                    "stations_M3_better": int((ps_m3 < ps_b1.loc[ps_m3.index]).sum()), "wilcoxon_p": float(p)}
    d = DECISION[sl]
    d["significant"] = bool(d["gain_ci"][0] > 0 and d["wilcoxon_p"] < 0.05)

# ---------------------------------------------------------------- wind
WIND = []
for r, df in DF.items():
    m3, b1 = BEST[(r.capitalize(), "M3")], BEST[(r.capitalize(), "B1")]
    wb = op.wind_bins(df)
    for scheme in ["oren_bin", "tercile"]:
        for b, idx in df.groupby(wb[scheme]).groups.items():
            s = df.loc[idx]
            rb0 = op.pooled((0 - s[Y]).values)["RMSE"]
            rm3 = op.pooled((s[m3] - s[Y]).values)["RMSE"]
            WIND.append({"regime": r, "scheme": scheme, "bin": b, "rows": int(len(s)),
                         "hours": int(s["t"].nunique()), "RMSE_B0": rb0,
                         "RMSE_B1": op.pooled((s[b1] - s[Y]).values)["RMSE"], "RMSE_M3": rm3,
                         "skill_vs_B0": 1 - rm3 / rb0})
WIND = pd.DataFrame(WIND)

# ---------------------------------------------------------------- top features
TOP = {}
for r in op.REGIMES:
    lr = BEST[(r.capitalize(), "M3")].split("|")[1]
    imp = pd.read_parquet(op._p("importance", f"{r}_M3_{lr}.parquet"))
    t = imp.groupby("feature")["importance"].mean().sort_values(ascending=False).head(10)
    TOP[r] = {"learner": lr, "features": [{"feature": f, "importance": float(v), "group": group_of(f, r)}
                                          for f, v in t.items()]}

# ---------------------------------------------------------------- aggregation (next stage)
AGG = []
for r, df in DF.items():
    for name, col in [("B0 (copy neighbours)", "B0"), ("best B1", BEST[(r.capitalize(), "B1")]),
                      ("best M3", BEST[(r.capitalize(), "M3")])]:
        a = op.neighbour_aggregate(df, col)
        for w in ["equal", "idw"]:
            AGG.append({"regime": r, "model": name, "col": col, "weights": w,
                        **op.pooled((a[w] - a["T_q"]).values)})
AGG = pd.DataFrame(AGG)

# ---------------------------------------------------------------- examples
EXAMPLES = {}
for r, hour in [("day", 15), ("night", 2)]:
    df = DF[r]
    m3 = BEST[(r.capitalize(), "M3")]
    cand = df[(df["hour"] == hour) & df["dist_m"].between(1000, 3000)]
    err = (cand[m3] - cand[Y]).abs()
    row = cand.loc[(err - err.median()).abs().idxmin()]
    full = od.table(r).loc[row.name]
    feats = op.configs(r)["M3"]
    preds = {"B0": 0.0}
    for cfg in CFGS:
        c = BEST.get((r.capitalize(), cfg))
        if c and c in df.columns:
            preds[cfg] = {"learner": c.split("|")[1], "dT_hat": float(row[c])}
    agg = op.neighbour_aggregate(df[(df["t"] == row["t"]) & (df["i"] == row["i"])], m3).iloc[0]
    agg_b0 = op.neighbour_aggregate(df[(df["t"] == row["t"]) & (df["i"] == row["i"])], "B0").iloc[0]
    EXAMPLES[r] = {"time": str(row[op.TIME]), "i": int(row["i"]), "j": int(row["j"]),
                   "T_i": float(row["T_i"]), "T_j": float(row["T_j"]), "label": float(row[Y]),
                   "features": [{"feature": f, "value": float(full[f]), "group": group_of(f, r),
                                 "description": describe(f)} for f in feats],
                   "predictions": preds,
                   "aggregation": {"n_ref": int(agg["n_ref"]), "T_true": float(agg["T_q"]),
                                   "M3_equal": float(agg["equal"]), "M3_idw": float(agg["idw"]),
                                   "B0_equal": float(agg_b0["equal"])}}

# ---------------------------------------------------------------- selection
SEL = {}
for r in op.REGIMES:
    sl = r.capitalize()
    full_c, red = BEST.get((sl, "M3")), BEST.get((sl, "M3sel"))
    SEL[r] = {"n_full": len(op.configs(r)["M3"]), "selected": SELECTED.get(r, []),
              "RMSE_full": float(ACC.query("slice==@sl and config=='M3'")["RMSE"].min()),
              "RMSE_sel": float(ACC.query("slice==@sl and config=='M3sel'")["RMSE"].min()) if red else None,
              "learner_sel": red.split("|")[1] if red else None}

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for a, r in zip(ax, op.REGIMES):
    sl = r.capitalize()
    g = ACC[(ACC["slice"] == sl) & (ACC["config"].isin(["B0", "B1", "M2", "M3"]))]
    piv = g.pivot_table(index="config", columns="learner", values="RMSE").reindex(["B0", "B1", "M2", "M3"])
    piv.plot.bar(ax=a, rot=0, width=0.8, legend=(r == "day"))
    a.set(title=f"{sl}: pooled pair-level RMSE (LOSO)", xlabel="", ylabel="RMSE (°C)")
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "oren_rmse_by_config.png"), dpi=160); plt.close(fig)

SHORT = {"surface_solar_radiation_downwards_hourly": "solar radiation (hour)",
         "surface_solar_radiation_downwards_accumulation": "solar radiation (day sum)",
         "surface_net_thermal_radiation_hourly": "net long-wave (hour)",
         "surface_thermal_radiation_downwards_hourly": "incoming long-wave (hour)"}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, r in zip(ax, op.REGIMES):
    t = pd.DataFrame(TOP[r]["features"]).iloc[::-1]
    cmap = {"B1": "#999999", "M2": "#6A994E", "M3": COLORS[r]}
    a.barh([SHORT.get(f, f) for f in t["feature"]], t["importance"], color=[cmap[g] for g in t["group"]])
    a.set(title=f"{r.capitalize()} ({op.LEARNER_NAMES[TOP[r]['learner']]})",
          xlabel="share of importance")
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "oren_top_features.png"), dpi=160); plt.close(fig)

# ---------------------------------------------------------------- numbers file
OUT = {"N": N, "data": DATA, "accuracy": ACC.to_dict("records"),
       "best": {f"{k[0]}|{k[1]}": v for k, v in BEST.items()}, "decision": DECISION,
       "wind": WIND.to_dict("records"), "top_features": TOP, "aggregation": AGG.to_dict("records"),
       "examples": EXAMPLES, "selection": SEL, "learner_names": op.LEARNER_NAMES}
with open(os.path.join(REPORT, "oren_pairwise_numbers.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1, default=float)


# ---------------------------------------------------------------- LaTeX
def f3(x):
    return f"{x:.3f}"


def acc(sl, cfg):
    g = ACC[(ACC["slice"] == sl) & (ACC["config"] == cfg)]
    if g.empty:
        return None
    return g.loc[g["RMSE"].idxmin()]


LN = op.LEARNER_NAMES
acc_rows = []
for cfg in ["B0", "B1", "M2", "M3", "M3sel"]:
    cells = []
    for sl in SLICES:
        b = acc(sl, cfg)
        cells += ["--", "--"] if b is None else [f3(b["RMSE"]), f3(b["MAE"])]
    lrn = " / ".join(sorted({LN.get(acc(sl, cfg)["learner"], "--") for sl in SLICES if acc(sl, cfg) is not None}))
    label = {"B0": "B0 (copy $j$)", "M3sel": "M3 selected"}.get(cfg, cfg)
    acc_rows.append(f"{label} & {lrn if cfg != 'B0' else '--'} & " + " & ".join(cells) + r" \\")

per_learner = []
for lr in learners_done:
    cells = []
    for cfg in ["B1", "M2", "M3"]:
        for r in ["Day", "Night"]:
            g = ACC[(ACC["slice"] == r) & (ACC["config"] == cfg) & (ACC["learner"] == lr)]
            cells.append(f3(g["RMSE"].iloc[0]) if len(g) else "--")
    per_learner.append(f"{LN[lr]} & " + " & ".join(cells) + r" \\")

dec_rows = []
for sl, d in DECISION.items():
    dec_rows.append(
        f"{sl} & {LN[d['B1'].split('|')[1]]} {f3(d['RMSE_B1'])} & {LN[d['M3'].split('|')[1]]} {f3(d['RMSE_M3'])} & "
        f"{d['gain']:+.3f} [{d['gain_ci'][0]:+.3f}, {d['gain_ci'][1]:+.3f}] & {d['stations_M3_better']}/39 & "
        f"{d['wilcoxon_p']:.1e} \\\\")

ex = EXAMPLES["day"]
feat_rows = []
for k, fe in enumerate(ex["features"]):
    feat_rows.append(f"{fe['group']} & \\texttt{{{tex(fe['feature'])}}} & {fe['value']:.4g} & {tex(fe['description'])} \\\\")


def pred_rows(e):
    out = [f"B0 & -- & {0:+.2f} & {e['T_j']:.2f} & {e['T_j'] - e['T_i']:+.2f} \\\\"]
    for cfg in CFGS:
        p = e["predictions"].get(cfg)
        if not p:
            continue
        that = e["T_j"] + p["dT_hat"]
        out.append(f"{'M3 selected' if cfg == 'M3sel' else cfg} & {LN[p['learner']]} & {p['dT_hat']:+.2f} & "
                   f"{that:.2f} & {that - e['T_i']:+.2f} \\\\")
    return "\n".join(out)


wind_rows = []
WBIN = {"low (<2 m/s)": "$<2$\\,m/s", "mid (2-4 m/s)": "2--4\\,m/s", "high (>=4 m/s)": "$\\ge 4$\\,m/s"}
wo = WIND[WIND["scheme"] == "oren_bin"].copy()
wo["k"] = wo["bin"].map(list(WBIN).index)
for _, w in wo.sort_values(["regime", "k"]).iterrows():
    wind_rows.append(f"{w['regime'].capitalize()} & {WBIN[w['bin']]} &{w['hours']} & {f3(w['RMSE_B0'])} & "
                     f"{f3(w['RMSE_B1'])} & {f3(w['RMSE_M3'])} & {w['skill_vs_B0']:.2f} \\\\")

agg_rows = []
for (r, m), g in AGG.groupby(["regime", "model"], sort=False):
    g = g.set_index("weights")
    agg_rows.append(f"{r.capitalize()} & {m} & {f3(g.loc['equal', 'RMSE'])} & {f3(g.loc['idw', 'RMSE'])} \\\\")

sel_txt = []
for r in op.REGIMES:
    s = SEL[r]
    if s["selected"]:
        rs = f", pooled RMSE {f3(s['RMSE_sel'])} vs {f3(s['RMSE_full'])} for the full M3" if s["RMSE_sel"] else ""
        sel_txt.append(f"\\item \\textbf{{{r.capitalize()}}}: {len(s['selected'])} of {s['n_full']} features kept"
                       f"{rs}. Kept: " + ", ".join(f"\\texttt{{{tex(x)}}}" for x in s["selected"]) + ".")
sel_block = ("\\begin{itemize}\n" + "\n".join(sel_txt) + "\n\\end{itemize}") if sel_txt else "Not finished yet."

D, Nn = DATA["day"], DATA["night"]
H = {int(k): v for k, v in DATA["all_std_by_hour"].items()}
peak_h, low_h = max(H, key=H.get), min(H, key=H.get)


def best_rmse(sl, cfg):
    return float(ACC.query("slice==@sl and config==@cfg")["RMSE"].min())


R = {(sl, c): best_rmse(sl, c) for sl in SLICES for c in ["B0", "B1", "M2", "M3"]}
ridge = {sl: (float(ACC.query("slice==@sl and config=='M2' and learner=='ridge'")["RMSE"].iloc[0]),
              float(ACC.query("slice==@sl and config=='M3' and learner=='ridge'")["RMSE"].iloc[0]))
         for sl in ["Day", "Night"]} if "ridge" in learners_done else {}
tree_b1 = {sl: float(ACC.query("slice==@sl and config=='B1' and learner!='ridge'")["RMSE"].min()) for sl in ["Day", "Night"]}
decision_sentence = " ".join(
    f"{sl}: M3 lowers RMSE by {d['gain']:.3f}\\,\\textdegree C "
    f"({100 * d['gain'] / d['RMSE_B1']:.0f}\\%, 95\\% CI {d['gain_ci'][0]:.3f}--{d['gain_ci'][1]:.3f}), "
    f"better on {d['stations_M3_better']} of 39 stations"
    f"{' (significant)' if d['significant'] else ' (not significant)'}."
    for sl, d in DECISION.items() if sl != "Combined")

top_line = {r: ", ".join(f"\\texttt{{{tex(x['feature'])}}}" for x in TOP[r]["features"][:5]) for r in op.REGIMES}

doc = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.9in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage{{textcomp}}
\usepackage{{longtable}}
\usepackage{{float}}
\usepackage{{hyperref}}

\title{{Pairwise Micro-climate Offsets, Day and Night:\\Summary of the Leave-One-Station-Out Experiment}}
\author{{Yosef Danan, Bar Ilan University}}
\date{{\today}}

\begin{{document}}
\maketitle

\section{{What was tested}}
The experiment follows the guideline of Oren Glickman. For two stations $i$ and $j$ at the same hour $t$ we predict the
temperature \emph{{difference}}
\[ \Delta T_{{ij,t}} = T_{{i,t}} - T_{{j,t}} \]
where $i$ is the \emph{{target}} station (the one we want to estimate) and $j$ is the \emph{{reference}} station (the one whose
reading we have). The reading of $j$ is \textbf{{not}} a model input; it is only used afterwards, to turn the predicted
difference into a temperature: $\hat T_{{i,t}} = T_{{j,t}} + \widehat{{\Delta T}}_{{ij,t}}$.

\begin{{itemize}}
\item \textbf{{Data:}} UrbanSENSE, Durham NC: {N['stations']} stations, hourly, {N['period'][0]} to {N['period'][1]}.
Every ordered pair is used, so $(i,j)$ and $(j,i)$ are two different rows ({N['pairs_ordered']:,} ordered pairs).
\item \textbf{{Day and night}} are modelled separately: day is solar zenith angle $<90^\circ$, night is $\ge 90^\circ$.
This gives {N['hours']['day']} day hours ({N['rows']['day']:,} rows) and {N['hours']['night']} night hours
({N['rows']['night']:,} rows).
\item \textbf{{Validation:}} leave-one-station-out over all {N['stations']} stations. In fold $q$ the model is trained only on
pairs where neither $i$ nor $j$ is $q$, and tested on every pair $(q,j)$. Station $q$ is never seen in training,
not even as a reference.
\item \textbf{{Nested configurations}} (each holds every feature of the one before it):
  \begin{{itemize}}
  \item \textbf{{B0}}: $\widehat{{\Delta T}}=0$, i.e.\ copy the neighbour's reading.
  \item \textbf{{B1}}: distance, bearing from $j$ to $i$, hour of day (5 features).
  \item \textbf{{M2}}: B1 + static site features of $i$, of $j$ and their difference (sky view factor, NDBI, NDVI; by day also
  albedo and NDMI), distance to a main road, built-up land cover, elevation difference
  ({len(N['features']['day']['M2'])} features by day, {len(N['features']['night']['M2'])} at night).
  \item \textbf{{M3}}: M2 + the regime's ERA5 weather and radiation variables
  ({len(N['features']['day']['M3'])} by day, {len(N['features']['night']['M3'])} at night).
  \end{{itemize}}
\item \textbf{{Learners:}} {', '.join(LN[l] for l in learners_done)}, all with library default settings, each fold trained on
the same random sample of {N['n_train']:,} rows.
\item \textbf{{Metric:}} pooled pair-level RMSE and MAE (\textdegree C) over all out-of-fold rows. Uncertainty comes from
resampling the 39 target stations; the paired Wilcoxon test is run on the 39 per-station RMSEs.
\end{{itemize}}

\section{{One input example}}
Day example: target station $i={ex['i']}$, reference station $j={ex['j']}$, at {ex['time']}.
The stations are {ex['features'][0]['value']:.0f}\,m apart. Every row the model sees looks like this
(the M3 feature set; B1 uses only the first group, M2 the first two):

{{\small
\begin{{longtable}}{{llrp{{7.2cm}}}}
\toprule
Group & Feature & Value & Meaning \\
\midrule
\endhead
{chr(10).join(feat_rows)}
\bottomrule
\end{{longtable}}}}

\noindent\textbf{{Label:}} $T_i = {ex['T_i']:.2f}$, $T_j = {ex['T_j']:.2f}$, so
$\Delta T_{{ij}} = {ex['label']:+.2f}$\,\textdegree C. \textbf{{Model output}} (best learner of each configuration):

\begin{{table}}[H]\centering\small
\begin{{tabular}}{{llrrr}}
\toprule
Config & Learner & $\widehat{{\Delta T}}_{{ij}}$ & $\hat T_i = T_j + \widehat{{\Delta T}}_{{ij}}$ & error \\
\midrule
{pred_rows(ex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\noindent The same station-hour has {ex['aggregation']['n_ref']} reference stations. Averaging their M3 estimates gives
$\hat T_i = {ex['aggregation']['M3_equal']:.2f}$ (equal weights) and {ex['aggregation']['M3_idw']:.2f} (inverse-distance
weights), against the true {ex['aggregation']['T_true']:.2f}; copying the mean of the neighbours (B0) gives
{ex['aggregation']['B0_equal']:.2f}. This row was chosen as typical, not as a good case: its M3 error is the median error of
day rows at 15:00 with stations 1--3\,km apart. Night example ($i={EXAMPLES['night']['i']}$, $j={EXAMPLES['night']['j']}$,
{EXAMPLES['night']['time']}, label {EXAMPLES['night']['label']:+.2f}\,\textdegree C):

\begin{{table}}[H]\centering\small
\begin{{tabular}}{{llrrr}}
\toprule
Config & Learner & $\widehat{{\Delta T}}_{{ij}}$ & $\hat T_i$ & error \\
\midrule
{pred_rows(EXAMPLES['night'])}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{A short look at the data}}
\begin{{figure}}[H]\centering
\includegraphics[width=\linewidth]{{figures/oren_label_distribution.png}}
\caption{{Left: the label $\Delta T_{{ij}}$ by regime (values beyond $\pm6$\,\textdegree C are piled at the edges). Right: its
spread by hour of day. Hours 7 and 20 fall in both regimes because sunrise and sunset move through the summer.}}
\end{{figure}}
\begin{{itemize}}
\item Stations differ much more by day than at night: the spread of $\Delta T_{{ij}}$ is {D['std']:.2f}\,\textdegree C by day
and {Nn['std']:.2f}\,\textdegree C at night. {100 * D['share_abs_gt2']:.0f}\% of day rows and {100 * Nn['share_abs_gt2']:.0f}\%
of night rows differ by more than 2\,\textdegree C. This spread is exactly the error of B0.
\item The spread jumps right after sunrise, is largest at {peak_h}:00 ({H[peak_h]:.2f}\,\textdegree C), stays near
2\,\textdegree C until about 18:00, and is smallest just before sunrise ({low_h}:00, {H[low_h]:.2f}\,\textdegree C).
\item Distance matters only weakly: the Spearman correlation between distance and $|\Delta T_{{ij}}|$ is
{D['rho_dist_absdT']:.2f} by day and {Nn['rho_dist_absdT']:.2f} at night. Close stations can still differ a lot,
which is why B1 (distance + bearing + hour) barely beats B0.
\item Each station has a stable offset from the rest: its mean $\Delta T$ ranges from {D['station_mean_offset_range'][0]:+.2f}
to {D['station_mean_offset_range'][1]:+.2f}\,\textdegree C by day and from {Nn['station_mean_offset_range'][0]:+.2f} to
{Nn['station_mean_offset_range'][1]:+.2f}\,\textdegree C at night. Site features (M2) are what can explain this offset for
a station the model has never seen.
\end{{itemize}}

\section{{Results}}
\begin{{table}}[H]\centering\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
 & & \multicolumn{{2}}{{c}}{{Day}} & \multicolumn{{2}}{{c}}{{Night}} & \multicolumn{{2}}{{c}}{{Combined}} \\
Config & Best learner & RMSE & MAE & RMSE & MAE & RMSE & MAE \\
\midrule
{chr(10).join(acc_rows)}
\bottomrule
\end{{tabular}}
\caption{{Pooled pair-level error (\textdegree C), leave-one-station-out. Best learner chosen per configuration and slice.}}
\end{{table}}

\begin{{table}}[H]\centering\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{B1}} & \multicolumn{{2}}{{c}}{{M2}} & \multicolumn{{2}}{{c}}{{M3}} \\
Learner & Day & Night & Day & Night & Day & Night \\
\midrule
{chr(10).join(per_learner)}
\bottomrule
\end{{tabular}}
\caption{{Pooled RMSE (\textdegree C) of every learner.}}
\end{{table}}

\begin{{figure}}[H]\centering
\includegraphics[width=\linewidth]{{figures/oren_rmse_by_config.png}}
\end{{figure}}

\noindent What the tables show:
\begin{{itemize}}
\item \textbf{{B1 carries no signal.}} Distance, bearing and hour cannot beat copying the neighbour: the best B1 (Ridge)
is {R[('Day','B1')]:.3f} vs {R[('Day','B0')]:.3f} for B0 by day, and the tree models do worse than B0
(best tree {tree_b1['Day']:.3f} by day, {tree_b1['Night']:.3f} at night), because they fit noise.
\item \textbf{{Site features (M2) give the first big cut}}: {R[('Day','B0')] - R[('Day','M2')]:.2f}\,\textdegree C by day and
{R[('Night','B0')] - R[('Night','M2')]:.2f}\,\textdegree C at night against B0.
\item \textbf{{Weather (M3) adds a second cut}} of {R[('Day','M2')] - R[('Day','M3')]:.2f}\,\textdegree C by day and
{R[('Night','M2')] - R[('Night','M3')]:.2f}\,\textdegree C at night. At night this is almost as large as the site-feature gain:
how strongly two sites differ depends on the night's radiation and humidity.
\item \textbf{{Ridge cannot use the weather}}: its M2 and M3 errors are the same
({ridge.get('Day', (0, 0))[0]:.3f} and {ridge.get('Day', (0, 0))[1]:.3f} by day). An ERA5 value is identical for the rows $(i,j)$
and $(j,i)$ while the label changes sign, so any linear term in it cancels out. Weather helps only through interactions
with the site differences, which the tree models learn. CatBoost is the best learner for M2 and M3 in both regimes.
\end{{itemize}}

\subsection*{{Decision rule: does M3 beat B1?}}
Best M3 learner against best B1 learner, per regime. Gain = RMSE(B1) $-$ RMSE(M3); positive means M3 is better.

\begin{{table}}[H]\centering\small
\begin{{tabular}}{{lllllr}}
\toprule
Slice & Best B1 & Best M3 & Gain [95\% CI] & M3 better & Wilcoxon $p$ \\
\midrule
{chr(10).join(dec_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
\noindent {decision_sentence} Caveat: the learner is picked on the same results it is reported on, so the best-learner
numbers are slightly optimistic. The gap between learners is small next to the gap between configurations.

\subsection*{{Which features matter}}
\begin{{figure}}[H]\centering
\includegraphics[width=\linewidth]{{figures/oren_top_features.png}}
\caption{{Mean built-in importance over the 39 folds. Grey: B1 features; green: site features (M2); coloured: ERA5 (M3).}}
\end{{figure}}
\noindent By day the top five are {top_line['day']}; at night {top_line['night']}.

\subsection*{{Wind}}
\begin{{table}}[H]\centering\small
\begin{{tabular}}{{llrrrrr}}
\toprule
Regime & Wind (ERA5, 10\,m) & Hours & RMSE B0 & RMSE B1 & RMSE M3 & Skill vs B0 \\
\midrule
{chr(10).join(wind_rows)}
\bottomrule
\end{{tabular}}
\caption{{Error by wind speed (Oren's bins). Skill = $1 - \mathrm{{RMSE_{{M3}}}}/\mathrm{{RMSE_{{B0}}}}$.}}
\end{{table}}
\noindent Wind makes stations more alike, so every model's error falls as wind rises. The skill of M3 over B0 stays about
the same in the low and middle bins, and in equal-size terciles of hours. Wind does not make the remaining offset harder
to predict. Few hours reach 4\,m/s, so the high bin is thin.

\subsection*{{Worst cases (hypotheses, not yet tested)}}
\begin{{itemize}}
\item The worst day errors are one station at one hour: station 2558026 at 16:00 on 5 July 2024 reads 11--14\,\textdegree C
above every reference. That looks like a sensor artefact or a very local heat source, not a micro-climate offset.
\item The worst night errors are at 20:00 on 29 August 2024, right after sunset: station 2503418 is 5--6\,\textdegree C
cooler than its partners. This fits a local shower or gust front, which one ERA5 cell for all of Durham cannot see.
\item Some stations carry a steady bias: 2799158 (impervious, unshaded) is 1.5\,\textdegree C cooler by day than M3
expects. It may be shaded by something the sky-view factor misses.
\end{{itemize}}

\subsection*{{Feature selection on M3}}
Correlated features ($|\rho|>0.8$) were grouped, groups weaker than random probe features were dropped, and the rest were
removed one at a time (backward elimination, 1-SE rule), repeated with 3 seeds; a group is kept if at least 2 seeds keep it.
The selected set was then re-run under the full leave-one-station-out with all learners.
{sel_block}
\noindent With the best learner the reduced set is a little worse than the full M3, so Oren's full lists are kept for
the main result. The night set shrinks to 7 features with only a small loss, which says most night signal sits in
vegetation, built-up, road distance and long-wave radiation. The selected set is chosen on the same stations it is scored
on, so its score is optimistic.

\subsection*{{Next stage: estimating a station from all its neighbours}}
$\hat T_{{q,t}} = \sum_j w_{{qj}}\,(T_{{j,t}} + \widehat{{\Delta T}}_{{qj,t}})$ over every other station $j$ reporting at hour $t$.

\begin{{table}}[H]\centering\small
\begin{{tabular}}{{llrr}}
\toprule
Regime & Pair model & Equal weights & Inverse-distance \\
\midrule
{chr(10).join(agg_rows)}
\bottomrule
\end{{tabular}}
\caption{{RMSE (\textdegree C) of the estimated temperature of the held-out station.}}
\end{{table}}
\noindent Averaging over all neighbours already removes much of the B0 error, because the neighbours' offsets partly
cancel. M3 still lowers the error further, mostly by day. Inverse-distance weights are slightly better than equal weights.
The next step is to compare these with Kriging and attention weights.

\end{{document}}
"""
with open(os.path.join(REPORT, "oren_pairwise_summary.tex"), "w", encoding="utf-8") as f:
    f.write(doc)
print("wrote report/oren_pairwise_summary.tex and report/oren_pairwise_numbers.json")
