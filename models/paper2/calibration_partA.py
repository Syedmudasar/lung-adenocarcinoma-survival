"""
Calibration and time-dependent accuracy of the FROZEN Part A models in the eleven external cohorts
(8 microarray + 3 RNA-seq). Plan written before running (31 Oct 2026; outputs/calibration/analysis_plan.json).
Nothing is refitted except where stated (within-cohort baseline re-estimation for the Brier score).

Absolute risk: S(t | x) = exp(-H0(t) exp(lp)), with H0 the Breslow baseline cumulative hazard of each frozen model
  estimated in the development cohort (GSE68465) and lp the frozen linear predictor (covariates standardised within
  cohort, as in all validation analyses).
Per cohort and model (M1 clinical, M2 + genes, M3 + modules), at 36 and 60 months where >= 10 patients remain at risk:
  calibration slope   Cox regression of outcome on the frozen lp (1 = ideal; < 1 = predictions too extreme)
  O/E ratio           observed risk (1 - Kaplan-Meier) / mean predicted risk with the development baseline
  time-dependent AUC  cumulative/dynamic AUC with inverse-probability-of-censoring weights (Uno)
  Brier score         IPCW Brier score with the baseline re-estimated within the cohort (Breslow, lp fixed),
                      so that it compares the information in M1 and M3 rather than baseline-risk differences
  Differences M3 - M1 (AUC, Brier) with 500 paired bootstrap resamples.
Pooling: DerSimonian-Laird over cohorts (slope on its own scale, O/E on the log scale, AUC and Brier differences).
Figure: (a) 3-year calibration of M1 and M3 by tenths of predicted risk, all external patients pooled, development
  baseline; (b) calibration slope of M3 per cohort with the pooled estimate.
Usage (from HCAF_Project):  python models/paper2/calibration_partA.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rank1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc                                               # noqa: E402
from harmonize_cohorts import tn_to_group                             # noqa: E402
import extra_cohorts as xc                                            # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("outputs/calibration")
OUT.mkdir(parents=True, exist_ok=True)
FIG = Path("outputs/final_figures")
FIG.mkdir(parents=True, exist_ok=True)
plan = OUT / "analysis_plan.json"
if not plan.exists():
    plan.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "design": __doc__.split("Usage")[0].strip()}, indent=2))
HZ = [36.0, 60.0]
NB = 500
MODELS = ("M1", "M2", "M3")

# ------------------------------------------------------------------ frozen objects and development baseline
FZ = json.load(open("outputs/multicohort/frozen_models.json"))
B = {k: np.array(v) for k, v in FZ["coefficients"].items()}
MODULES = FZ["modules"]
G869 = pd.read_csv("outputs/rank1_results/frozen_model/coefficients.csv")["feature"].tolist()[rc.NCLIN:]
PRIMARY = ["GSE72094", "GSE31210", "GSE41271", "GSE13213", "GSE37745", "GSE26939", "GSE30219", "GSE14814"]
F68_all = pd.read_csv("data/full_matrices/gse68465_genes_full.csv.gz")
COMMON = set(F68_all.columns)
for g in PRIMARY:
    COMMON &= set(pd.read_csv(f"data/cohorts/{g}_genes.csv.gz", nrows=0).columns)
COMMON = sorted(COMMON - {"sample_id"})
GSE, _, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
GSE["stage"] = [tn_to_group(t, n) for t, n in zip(GSE["pT"], GSE["pN"])]
F68 = F68_all.set_index("sample_id").reindex(GSE["sample_id"].astype(str)).reset_index(drop=True)
AGE_MED = float(GSE["age"].median())
AGE_MU = float(GSE["age"].fillna(AGE_MED).mean())
AGE_SD = float(GSE["age"].fillna(AGE_MED).std(ddof=0))


def clin_X(df):
    a = (df["age"].fillna(AGE_MED) - AGE_MU) / AGE_SD
    return np.column_stack([a, df["female"], df["stage"] == 2, df["stage"] == 3]).astype(float)


def module_scores(F):
    base = F.reindex(columns=COMMON).astype(float).mean(axis=1)
    return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in MODULES.items()})


def dev_z(X):
    X = X.astype(float)
    X = X.fillna(X.median())
    sd = X.std(ddof=0).replace(0, np.nan)
    return ((X - X.mean()) / sd).fillna(0.0).to_numpy(float)


def lps(C, M, G):
    return {"M1": C @ B["M1"], "M2": np.hstack([C, G]) @ B["M2"], "M3": np.hstack([C, M]) @ B["M3"]}


def breslow(t, e, lp):
    """Breslow baseline cumulative hazard as a step function (times, H0)."""
    o = np.argsort(t)
    t, e, r = t[o], e[o], np.exp(lp[o])
    risk = np.cumsum(r[::-1])[::-1]
    ut = np.unique(t[e == 1])
    H = np.cumsum([e[t == u].sum() / risk[np.searchsorted(t, u)] for u in ut])
    return ut, H


def H_at(bh, h):
    ut, H = bh
    i = np.searchsorted(ut, h, side="right") - 1
    return float(H[i]) if i >= 0 else 0.0


T_DEV, E_DEV = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)
LP_DEV = lps(clin_X(GSE), dev_z(module_scores(F68)), dev_z(F68.reindex(columns=G869)))
BH_DEV = {k: breslow(T_DEV, E_DEV, v) for k, v in LP_DEV.items()}


# ------------------------------------------------------------------ metrics
def km_risk(t, e, h):
    return 1 - float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0])


def cens_G(t, e):
    km = KaplanMeierFitter().fit(t, 1 - e)
    return lambda x: np.clip(km.survival_function_at_times(x).to_numpy(), 1e-3, None)


def auc_t(t, e, r, h, G):
    cases = (t <= h) & (e == 1)
    ctrl = t > h
    if cases.sum() < 5 or ctrl.sum() < 5:
        return np.nan
    w = 1 / G(t[cases])
    rc_, rk = r[cases], r[ctrl]
    num = sum(wi * (np.sum(ri > rk) + 0.5 * np.sum(ri == rk)) for wi, ri in zip(w, rc_))
    return float(num / (w.sum() * ctrl.sum()))


def brier_t(t, e, S, h, G):
    Gt = G(t)
    Gh = G(np.array([h]))[0]
    died = (t <= h) & (e == 1)
    alive = t > h
    return float(np.mean(died * S ** 2 / Gt + alive * (1 - S) ** 2 / Gh))


def slope(t, e, lp):
    s = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "lp": lp}), "T", "E").summary.loc["lp"]
    return float(s["coef"]), float(s["se(coef)"])


def dl_pool(y, se):
    y, se = np.asarray(y, float), np.asarray(se, float)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[ok], se[ok]
    w = 1 / se ** 2
    fixed = np.sum(w * y) / np.sum(w)
    Q, k = float(np.sum(w * (y - fixed) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    return {"pooled": est, "ci95": [est - 1.96 * s, est + 1.96 * s], "I2": float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, "k": k}


def evaluate(name, t, e, lp):
    r = {"cohort": name, "n": int(len(t)), "deaths": int(e.sum())}
    for k in MODELS:
        r[f"slope_{k}"], r[f"slope_se_{k}"] = slope(t, e, lp[k])
    G = cens_G(t, e)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(t), len(t)) for _ in range(NB)]
    for h in HZ:
        tag = f"{int(h)}m"
        if np.sum(t >= h) < 10:
            continue
        obs = km_risk(t, e, h)
        r[f"obs_risk_{tag}"] = obs
        recal = {k: breslow(t, e, lp[k]) for k in MODELS}
        for k in MODELS:
            pred = 1 - np.exp(-H_at(BH_DEV[k], h) * np.exp(lp[k]))
            r[f"OE_{tag}_{k}"] = obs / float(pred.mean())
            r[f"AUC_{tag}_{k}"] = auc_t(t, e, lp[k], h, G)
            S_rec = np.exp(-H_at(recal[k], h) * np.exp(lp[k]))
            r[f"Brier_{tag}_{k}"] = brier_t(t, e, S_rec, h, G)
        r[f"Brier_{tag}_null"] = brier_t(t, e, np.full(len(t), 1 - obs), h, G)
        # bootstrap: log O/E of M3, AUC and Brier differences M3 - M1
        lo, da, db = [], [], []
        for i in boots:
            ti, ei = t[i], e[i]
            if ei.sum() < 5 or np.sum(ti >= h) < 5:
                continue
            Gi = cens_G(ti, ei)
            ob = km_risk(ti, ei, h)
            p3 = 1 - np.exp(-H_at(BH_DEV["M3"], h) * np.exp(lp["M3"][i]))
            lo.append(np.log(max(ob, 1e-6) / p3.mean()))
            a3, a1 = auc_t(ti, ei, lp["M3"][i], h, Gi), auc_t(ti, ei, lp["M1"][i], h, Gi)
            if np.isfinite(a3) and np.isfinite(a1):
                da.append(a3 - a1)
            s3 = np.exp(-H_at(breslow(ti, ei, lp["M3"][i]), h) * np.exp(lp["M3"][i]))
            s1 = np.exp(-H_at(breslow(ti, ei, lp["M1"][i]), h) * np.exp(lp["M1"][i]))
            db.append(brier_t(ti, ei, s3, h, Gi) - brier_t(ti, ei, s1, h, Gi))
        r[f"logOE_se_{tag}_M3"] = float(np.std(lo, ddof=1)) if len(lo) > 20 else np.nan
        r[f"dAUC_{tag}"], r[f"dAUC_se_{tag}"] = r[f"AUC_{tag}_M3"] - r[f"AUC_{tag}_M1"], (float(np.std(da, ddof=1)) if len(da) > 20 else np.nan)
        r[f"dAUC_ci_{tag}"] = [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))] if len(da) > 20 else [np.nan, np.nan]
        r[f"dBrier_{tag}"], r[f"dBrier_se_{tag}"] = r[f"Brier_{tag}_M3"] - r[f"Brier_{tag}_M1"], float(np.std(db, ddof=1))
        r[f"dBrier_ci_{tag}"] = [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
    return r


# ------------------------------------------------------------------ cohorts
clin = pd.read_csv("data/cohorts/clinical_harmonized.csv")
data = {}
for g in PRIMARY:
    df = clin[clin["cohort"] == g].reset_index(drop=True)
    F = pd.read_csv(f"data/cohorts/{g}_genes.csv.gz").set_index("sample_id").reindex(df["sample_id"].astype(str)).reset_index(drop=True)
    data[g] = (df, F)
for name in xc.COHORTS:
    data[name] = xc.load(name)

rows, pts = [], []
T0 = time.time()
for name, (df, F) in data.items():
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
    lp = lps(clin_X(df), rc.within_cohort_z(module_scores(F)), rc.within_cohort_z(F.reindex(columns=G869)))
    r = evaluate(name, t, e, lp)
    rows.append(r)
    for k in ("M1", "M3"):
        pts.append(pd.DataFrame({"cohort": name, "model": k, "T": t, "E": e,
                                 "pred36": 1 - np.exp(-H_at(BH_DEV[k], 36.0) * np.exp(lp[k]))}))
    s36 = f"O/E(3y) M1 {r.get('OE_36m_M1', np.nan):.2f} M3 {r.get('OE_36m_M3', np.nan):.2f} | AUC(3y) M1 {r.get('AUC_36m_M1', np.nan):.3f} " \
          f"M3 {r.get('AUC_36m_M3', np.nan):.3f} | Brier(3y) M1 {r.get('Brier_36m_M1', np.nan):.3f} M3 {r.get('Brier_36m_M3', np.nan):.3f}"
    print(f"{name:9s} n={r['n']:4d} deaths={r['deaths']:3d} | slope M1 {r['slope_M1']:.2f} M2 {r['slope_M2']:.2f} M3 {r['slope_M3']:.2f} | "
          f"{s36}  ({time.time() - T0:.0f}s)", flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / "per_cohort.csv", index=False)

pooled = {}
for k in MODELS:
    pooled[f"slope_{k}"] = dl_pool(R[f"slope_{k}"], R[f"slope_se_{k}"])
for h in ("36m", "60m"):
    if f"OE_{h}_M3" in R:
        p = dl_pool(np.log(R[f"OE_{h}_M3"]), R[f"logOE_se_{h}_M3"])
        pooled[f"OE_{h}_M3"] = {"pooled": float(np.exp(p["pooled"])), "ci95": [float(np.exp(x)) for x in p["ci95"]], "I2": p["I2"], "k": p["k"]}
        pooled[f"dAUC_{h}"] = dl_pool(R[f"dAUC_{h}"], R[f"dAUC_se_{h}"])
        pooled[f"dBrier_{h}"] = dl_pool(R[f"dBrier_{h}"], R[f"dBrier_se_{h}"])
        for k in ("M1", "M3"):
            v = R[[f"AUC_{h}_{k}", "n"]].dropna()
            pooled[f"AUC_{h}_{k}_weighted_mean"] = float(np.average(v.iloc[:, 0], weights=v["n"]))
print("\n=== POOLED over external cohorts (DerSimonian-Laird) ===")
for k, v in pooled.items():
    if isinstance(v, dict):
        print(f"  {k:22s} {v['pooled']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  I2 {v['I2']:.0f}%  k={v['k']}")
    else:
        print(f"  {k:22s} {v:.3f}")

# ------------------------------------------------------------------ figure
import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1c", "#5a5a55", "#e6e6e2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9a9a94", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
P = pd.concat(pts, ignore_index=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.45})
calib = {}
for k, col, mk in (("M1", INK, "s"), ("M3", BLUE, "o")):
    d = P[P["model"] == k].copy()
    d["bin"] = pd.qcut(d["pred36"].rank(method="first"), 10, labels=False)
    xs, ys, lo, hi = [], [], [], []
    for b, g in d.groupby("bin"):
        km = KaplanMeierFitter().fit(g["T"], g["E"])
        s = float(km.survival_function_at_times(36.0).iloc[0])
        ci = km.confidence_interval_survival_function_
        j = np.searchsorted(ci.index.to_numpy(), 36.0, side="right") - 1
        xs.append(100 * g["pred36"].mean())
        ys.append(100 * (1 - s))
        lo.append(100 * (1 - float(ci.iloc[max(j, 0), 1])))
        hi.append(100 * (1 - float(ci.iloc[max(j, 0), 0])))
    calib[k] = {"pred": xs, "obs": ys}
    a1.errorbar(xs, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt=mk, color=col, ms=3.5,
                lw=0.9, capsize=0, label={"M1": "Clinical (M1)", "M3": "Clinical + 4 modules (M3)"}[k])
m = max(max(calib["M1"]["pred"] + calib["M3"]["pred"]), max(calib["M1"]["obs"] + calib["M3"]["obs"])) * 1.08
a1.plot([0, m], [0, m], color="#9a9a94", lw=0.8, ls="--")
a1.set_xlim(0, m)
a1.set_ylim(0, m)
a1.set_xlabel("Predicted 3-year risk of death (%)")
a1.set_ylabel("Observed 3-year risk of death (%)")
a1.grid(color=GRID, lw=0.6)
a1.legend(loc="upper left", fontsize=6.6)
y = np.arange(len(R))[::-1] + 1.6
a2.hlines(y, R["slope_M3"] - 1.96 * R["slope_se_M3"], R["slope_M3"] + 1.96 * R["slope_se_M3"], color=BLUE, lw=1.1)
a2.plot(R["slope_M3"], y, "o", color=BLUE, ms=4, mec="white", mew=0.8)
p = pooled["slope_M3"]
a2.fill([p["ci95"][0], p["pooled"], p["ci95"][1], p["pooled"]], [0.5, 0.68, 0.5, 0.32], color=BLUE, lw=0)
a2.axvline(1, color="#9a9a94", lw=0.8, ls="--")
a2.set_yticks(list(y) + [0.5])
a2.set_yticklabels([f"{c} ({n})" for c, n in zip(R["cohort"], R["n"])] + [f"Pooled {p['pooled']:.2f} ({p['ci95'][0]:.2f}–{p['ci95'][1]:.2f})"],
                    color=INK, fontsize=6.6)
a2.get_yticklabels()[-1].set_fontweight("bold")
a2.tick_params(axis="y", length=0)
a2.set_xlabel("Calibration slope of M3 (1 = ideal)")
a2.grid(axis="x", color=GRID, lw=0.6)
for ax, letter in ((a1, "a"), (a2, "b")):
    ax.text(-0.16 if ax is a1 else -0.55, 1.03, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"figS3_calibration.{ext}", dpi=600 if ext == "png" else None, facecolor="white", bbox_inches="tight")
plt.close(fig)
json.dump({"per_cohort": rows, "pooled": pooled, "calibration_deciles_36m": calib, "n_boot": NB},
          open(OUT / "summary.json", "w"), indent=2, default=float)
print(f"\nsaved {OUT / 'summary.json'}, {OUT / 'per_cohort.csv'} and {FIG / 'figS3_calibration.png'}")
