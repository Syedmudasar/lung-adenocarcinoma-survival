"""
Remaining pre-writing analyses for the Rank 1 paper (one run, nothing here changes the main model).

  A. Table 1: cohort characteristics (GSE68465, TCGA-LUAD primary set, GSE50081 adenocarcinoma).
  B. Sensitivity: the same model on all 1,321 GSE68465 genes (not only the 869 shared with TCGA),
     internal 10-seed nested CV on the Rank 1 folds + frozen validation on GSE50081 (which has them).
  C. Post hoc recalibration of the frozen model in each external cohort, cross-validated inside the
     cohort (5 folds): (i) baseline hazard re-estimated, (ii) baseline hazard + calibration slope.
     Discrimination is unchanged by design; this only asks how well absolute risks can be repaired.

The plan is written to outputs/final_analyses/analysis_plan.json before any model is fitted.
Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/finish_analyses.py [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time as _time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc

warnings.simplefilter("ignore")
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
SEEDS = list(range(100, 110))
FINAL_SEED = 42
LAMBDAS = [1.0, 10.0, 100.0, 1000.0]
TAU, H36 = 36.0, 36.0
IBS_GRID = np.linspace(6.0, 36.0, 31)
N_BOOT = 1000
ROOT = Path("outputs/gse68465_survival_inputs")
FM = Path("outputs/rank1_results/frozen_model")
OUT = Path("outputs/final_analyses")
OUT.mkdir(parents=True, exist_ok=True)
MATRIX = Path("data/external/GSE50081_series_matrix.txt.gz")

PLAN = {
    "A_table1": "per cohort: n, deaths, age median (IQR), female n (%), pT and pN counts (%), median follow-up "
                "(reverse Kaplan-Meier) and median observed time; populations exactly as in the main analysis",
    "B_all_genes": "ridge Cox with unpenalized clinical terms on all 1,321 GSE68465 genes; internal: seeds 100-109, "
                   "5 outer x 3 inner folds, lambda in {1,10,100,1000} or genes off (identical to Rank 1); final: lambda by "
                   "repeated 5x3 CV seed 42, fitted once, frozen, applied once to GSE50081 adenocarcinoma "
                   "(genes z-scored within cohort). Compared with the clinical-only and the 869-gene frozen models "
                   "(Harrell C, paired bootstrap 1000). Labelled a sensitivity analysis; the main model does not change.",
    "C_recalibration": "post hoc; frozen linear predictor kept; 5-fold stratified CV within each external cohort (seed 0): "
                       "(i) Breslow baseline re-estimated on 4/5, applied to 1/5; (ii) calibration slope (Cox on lp) + "
                       "Breslow baseline on 4/5, applied to 1/5. Reported: 36-month mean predicted vs KM observed risk, "
                       "quintile observed/predicted, calibration slope of the out-of-fold predictions, IBS 6-36 m; for "
                       "the clinical + genes and clinical-only frozen models.",
}
(OUT / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))

# ------------------------------------------------------------------ data
GSE, G_ALL, _ = rc.load_gse(ROOT)
T_ALL, E_ALL = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)
COEF = pd.read_csv(FM / "coefficients.csv")
SPEC = json.loads((FM / "model_spec.json").read_text())
G869 = COEF["feature"].tolist()[rc.NCLIN:]
TC, TC_G, _ = rc.load_tcga("outputs/tcga_luad_validation_clinical.csv", os.environ["TCGA"], G869)
TC_MASK = (TC["pT"].notna() & TC["pN"].notna() & (TC["time"] > 0) & TC["event"].notna() & ~TC["stage4"]).to_numpy()


def frozen_clin(df):
    s = SPEC["scalers"]
    a = (df["age"].fillna(s["age_fill"]) - s["age_mean"]) / s["age_sd"]
    return np.column_stack([a, df["female"], df["pT"] == 2, df["pT"] == 3, df["pT"] == 4,
                            df["pN"] == 1, df["pN"] == 2]).astype(float)


def read_bh(name):
    b = pd.read_csv(FM / name)
    return b.iloc[:, 0].to_numpy(float), b.iloc[:, 1].to_numpy(float)


def gse50081(genes):
    """GSE50081 adenocarcinoma: clinical frame + gene matrix (GSE68465 probe-to-gene rules, median per gene)."""
    from validate_gse50081 import read_matrix, probe_to_gene, PROBES_2000
    p2g = probe_to_gene()
    probes = [c for c in pd.read_csv(PROBES_2000, nrows=0).columns if c != "sample_id"]
    clin, expr = read_matrix(MATRIX, {q for q in probes if p2g.get(q) in set(genes)})
    keep = clin["histology"].str.strip().str.lower().eq("adenocarcinoma")
    clin, expr = clin[keep].reset_index(drop=True), expr.loc[clin.loc[keep, "sample_id"]].reset_index(drop=True)
    df = pd.DataFrame({"time": pd.to_numeric(clin["survival time"], errors="coerce") * 12.0,
                       "event": clin["status"].str.strip().str.lower().eq("dead").astype(int),
                       "age": pd.to_numeric(clin["age"], errors="coerce"),
                       "female": clin["sex"].str.strip().str.upper().eq("F").astype(float),
                       "pT": pd.to_numeric(clin["t-stage"], errors="coerce"),
                       "pN": pd.to_numeric(clin["n-stage"], errors="coerce").clip(upper=2)})
    ok = (df["time"] > 0) & df["pT"].notna() & df["pN"].notna()
    df, expr = df[ok].reset_index(drop=True), expr[ok.to_numpy()].reset_index(drop=True)
    if np.nanpercentile(expr.to_numpy(float), 99) > 100:
        expr = np.log2(expr.clip(lower=0) + 1)
    long = expr.melt(ignore_index=False, var_name="probe", value_name="x").reset_index()
    long["gene"] = long["probe"].map(p2g)
    G = long.groupby(["index", "gene"])["x"].median().unstack("gene").reindex(columns=genes)
    return df, G


GSE5, G5_ALL = gse50081(list(G_ALL.columns))


# ------------------------------------------------------------------ A. Table 1
def describe(name, df):
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
    age = df["age"].dropna()
    fu = KaplanMeierFitter().fit(t, 1 - e).median_survival_time_
    pct = lambda k, n: f"{k} ({100 * k / n:.1f}%)"
    n = len(df)
    row = {"cohort": name, "patients": n, "deaths": pct(int(e.sum()), n),
           "age, median (IQR)": f"{age.median():.0f} ({age.quantile(.25):.0f}-{age.quantile(.75):.0f})",
           "age missing": int(df["age"].isna().sum()), "female": pct(int(df["female"].sum()), n)}
    for k in [1, 2, 3, 4]:
        row[f"pT{k}"] = pct(int((df["pT"] == k).sum()), n)
    for k in [0, 1, 2]:
        row[f"pN{k}" + ("-3" if k == 2 else "")] = pct(int((df["pN"] == k).sum()), n)
    row["median follow-up, reverse KM (months)"] = round(float(fu), 1)
    row["median observed time (months)"] = round(float(np.median(t)), 1)
    return row


# ------------------------------------------------------------------ B. all 1,321 genes
def prepared(idx, pairs, G):
    out = []
    for a, b in pairs:
        p = rc.Prep().fit(GSE.iloc[idx[a]], G.iloc[idx[a]])
        out.append((a, b, p.full(GSE.iloc[idx[a]], G.iloc[idx[a]]), p.full(GSE.iloc[idx[b]], G.iloc[idx[b]])))
    return out


def tune(splits, t, e, grid):
    sc = {i: [] for i in range(len(grid))}
    for a, b, Xa, Xb in splits:
        for i, lam in enumerate(grid):
            beta, _ = rc.fit_model(Xa, t[a], e[a], lam)
            sc[i].append(rc.harrell(t[b], e[b], Xb @ beta))
    best = max(sc, key=lambda i: (np.mean(sc[i]), i))         # ties -> later option (as Rank 1)
    return grid[best]


def internal_seed(seed):
    n = len(E_ALL)
    oof_f, oof_c = np.full(n, np.nan), np.full(n, np.nan)
    picks = []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), E_ALL), start=1):
        p = rc.Prep().fit(GSE.iloc[tr], G_ALL.iloc[tr])
        Xtr, Xte = p.full(GSE.iloc[tr], G_ALL.iloc[tr]), p.full(GSE.iloc[te], G_ALL.iloc[te])
        pairs = list(StratifiedKFold(3, shuffle=True, random_state=seed + k).split(np.zeros(len(tr)), E_ALL[tr]))
        lam = tune(prepared(tr, pairs, G_ALL), T_ALL[tr], E_ALL[tr], LAMBDAS + [None])
        bf, _ = rc.fit_model(Xtr, T_ALL[tr], E_ALL[tr], lam)
        bc, _ = rc.fit_model(Xtr, T_ALL[tr], E_ALL[tr], None)
        oof_f[te], oof_c[te] = Xte @ bf, Xte @ bc
        picks.append(lam)
    return {"seed": seed, "harrell_all_genes": rc.harrell(T_ALL, E_ALL, oof_f),
            "harrell_clinical": rc.harrell(T_ALL, E_ALL, oof_c),
            "uno36_all_genes": rc.uno_c(T_ALL, E_ALL, oof_f, TAU), "uno36_clinical": rc.uno_c(T_ALL, E_ALL, oof_c, TAU),
            "genes_kept_in_folds": sum(l is not None for l in picks), "lambdas": str(picks)}


def boot(t, e, a, b):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        d.append(rc.harrell(t[i], e[i], b[i]) - rc.harrell(t[i], e[i], a[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def all_genes_external():
    pairs = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=FINAL_SEED).split(np.zeros(len(E_ALL)), E_ALL))
    lam = tune(prepared(np.arange(len(E_ALL)), pairs, G_ALL), T_ALL, E_ALL, LAMBDAS)
    p = rc.Prep().fit(GSE, G_ALL)
    beta, ok = rc.fit_model(p.full(GSE, G_ALL), T_ALL, E_ALL, lam)
    t, e = GSE5["time"].to_numpy(float), GSE5["event"].to_numpy(int)
    Z_all = rc.within_cohort_z(G5_ALL)
    lp_all = np.hstack([p.clin(GSE5), Z_all]) @ beta
    Xc = frozen_clin(GSE5)
    lp_869 = np.hstack([Xc, rc.within_cohort_z(G5_ALL[G869])]) @ COEF["beta_clin_plus_genes"].to_numpy()
    lp_cl = Xc @ COEF["beta_clinical_only"].to_numpy()[:rc.NCLIN]
    g_lp = Z_all @ beta[rc.NCLIN:]
    return {"lambda": lam, "converged": ok, "n": int(len(t)), "events": int(e.sum()),
            "genes_in_model": int(G_ALL.shape[1]), "genes_missing_in_GSE50081": int(G5_ALL.isna().all().sum()),
            "harrell": {"clinical": rc.harrell(t, e, lp_cl), "genes_869": rc.harrell(t, e, lp_869),
                        "genes_1321": rc.harrell(t, e, lp_all)},
            "uno36": {"clinical": rc.uno_c(t, e, lp_cl, TAU), "genes_869": rc.uno_c(t, e, lp_869, TAU),
                      "genes_1321": rc.uno_c(t, e, lp_all, TAU)},
            "diff_1321_vs_clinical_ci95": boot(t, e, lp_cl, lp_all),
            "diff_1321_vs_869_ci95": boot(t, e, lp_869, lp_all),
            "gene_score_added": rc.lrt_added(t, e, lp_cl, g_lp)}


# ------------------------------------------------------------------ C. recalibration
def km_risk(t, e, h):
    return 1 - float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0])


def cox_slope(t, e, lp):
    d = pd.DataFrame({"T": t, "E": e, "lp": lp})
    return float(CoxPHFitter().fit(d, "T", "E").params_["lp"])


def ibs_from_S(t, e, S):
    cens = rc._km_censoring(t, e)
    bs = np.array([rc.brier(t, e, S[:, k], h, cens) for k, h in enumerate(IBS_GRID)])
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trap(bs, IBS_GRID) / (IBS_GRID[-1] - IBS_GRID[0]))


def cal_summary(t, e, S36, lp_used):
    pred = 1 - S36
    grp = pd.qcut(pred, 5, labels=False, duplicates="drop")
    q = [{"quintile": int(g) + 1, "predicted": float(pred[grp == g].mean()),
          "observed_KM": km_risk(t[grp == g], e[grp == g], H36)} for g in np.unique(grp)]
    return {"mean_predicted_36m": float(pred.mean()), "observed_KM_36m": km_risk(t, e, H36),
            "slope": cox_slope(t, e, lp_used), "quintiles": q}


def recalibrate(t, e, lp, bh):
    grid = np.r_[IBS_GRID, H36]
    res = {}
    S = rc.surv_prob(bh, lp, grid)
    res["original"] = {**cal_summary(t, e, S[:, -1], lp), "IBS_6_36m": ibs_from_S(t, e, S[:, :-1])}
    for method in ["baseline", "baseline_and_slope"]:
        S_oof, lp_oof = np.full((len(t), len(grid)), np.nan), np.full(len(t), np.nan)
        slopes = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(e)), e):
            g = cox_slope(t[tr], e[tr], lp[tr]) if method == "baseline_and_slope" else 1.0
            slopes.append(g)
            bh_new = rc.breslow(g * lp[tr], t[tr], e[tr])
            S_oof[te] = rc.surv_prob(bh_new, g * lp[te], grid)
            lp_oof[te] = g * lp[te]
        res[method] = {**cal_summary(t, e, S_oof[:, -1], lp_oof), "IBS_6_36m": ibs_from_S(t, e, S_oof[:, :-1]),
                       "slope_factors_used": slopes}
    return res


def recal_all():
    out = {}
    Xc_tc = frozen_clin(TC)
    X_tc = np.hstack([Xc_tc, rc.within_cohort_z(TC_G[G869])])
    Xc_5 = frozen_clin(GSE5)
    X_5 = np.hstack([Xc_5, rc.within_cohort_z(G5_ALL[G869])])
    bf, bc = COEF["beta_clin_plus_genes"].to_numpy(), COEF["beta_clinical_only"].to_numpy()
    bh_f, bh_c = read_bh("baseline_hazard_full.csv"), read_bh("baseline_hazard_clinical.csv")
    for name, X, t, e in [("TCGA-LUAD", X_tc[TC_MASK], TC["time"].to_numpy(float)[TC_MASK], TC["event"].to_numpy(int)[TC_MASK]),
                          ("GSE50081", X_5, GSE5["time"].to_numpy(float), GSE5["event"].to_numpy(int))]:
        out[name] = {"clin_plus_genes": recalibrate(t, e, X @ bf, bh_f),
                     "clinical_only": recalibrate(t, e, X @ bc, bh_c)}
    return out


if __name__ == "__main__":
    t0 = _time.time()
    # A
    tab = pd.DataFrame([describe("GSE68465 (development)", GSE),
                        describe("TCGA-LUAD (primary, stage IV excluded)", TC[TC_MASK].reset_index(drop=True)),
                        describe("GSE50081 (adenocarcinoma)", GSE5)]).set_index("cohort").T
    tab.to_csv(OUT / "table1.csv")
    print("=== A. TABLE 1 ===")
    print(tab.to_string())

    # B
    print(f"\n=== B. ALL 1,321 GENES (internal, {len(SEEDS)} seeds) ===", flush=True)
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            rows = list(ex.map(internal_seed, SEEDS))
    else:
        rows = [internal_seed(s) for s in SEEDS]
    intl = pd.DataFrame(rows)
    intl.to_csv(OUT / "all_genes_internal_per_seed.csv", index=False)
    ref = pd.read_csv("outputs/variants_results/internal_per_seed.csv") if Path("outputs/variants_results/internal_per_seed.csv").exists() else None
    h869 = ref[ref["variant"] == "ridge_ref"].set_index("seed")["harrell"] if ref is not None else None
    for r in rows:
        extra = f" | 869 genes {h869[r['seed']]:.4f}" if h869 is not None and r["seed"] in h869.index else ""
        print(f"  seed {r['seed']}: clinical {r['harrell_clinical']:.4f} | 1,321 genes {r['harrell_all_genes']:.4f}{extra}"
              f"  (genes kept {r['genes_kept_in_folds']}/5)")
    print(f"  MEAN: clinical {intl['harrell_clinical'].mean():.4f} | 1,321 genes {intl['harrell_all_genes'].mean():.4f} "
          f"(SD {intl['harrell_all_genes'].std(ddof=1):.4f}); beats clinical in "
          f"{int((intl['harrell_all_genes'] > intl['harrell_clinical']).sum())}/10"
          + (f"; 869-gene mean {h869.mean():.4f}, 1,321 beats 869 in "
             f"{int(sum(intl.set_index('seed')['harrell_all_genes'][s] > h869[s] for s in h869.index))}/{len(h869)}"
             if h869 is not None else ""))
    print(f"  Uno C (tau 36): clinical {intl['uno36_clinical'].mean():.4f} | 1,321 genes {intl['uno36_all_genes'].mean():.4f}")
    ext = all_genes_external()
    print(f"  GSE50081 frozen (n={ext['n']}, events={ext['events']}, lambda={ext['lambda']}, "
          f"model genes missing {ext['genes_missing_in_GSE50081']}):")
    for k in ["clinical", "genes_869", "genes_1321"]:
        print(f"    {k:11s} Harrell {ext['harrell'][k]:.4f}  Uno36 {ext['uno36'][k]:.4f}")
    d1 = ext["harrell"]["genes_1321"] - ext["harrell"]["clinical"]
    d2 = ext["harrell"]["genes_1321"] - ext["harrell"]["genes_869"]
    ci1, ci2 = ext["diff_1321_vs_clinical_ci95"], ext["diff_1321_vs_869_ci95"]
    print(f"    1,321 vs clinical {d1:+.4f} [{ci1[0]:+.4f}, {ci1[1]:+.4f}] | 1,321 vs 869 {d2:+.4f} [{ci2[0]:+.4f}, {ci2[1]:+.4f}]")
    g = ext["gene_score_added"]
    print(f"    gene score (1,321): HR per SD {g['gene_HR_per_SD']:.2f} ({g['gene_HR_ci95'][0]:.2f}-{g['gene_HR_ci95'][1]:.2f}), "
          f"LRT p={g['lrt_p']:.3g}")

    # C
    print("\n=== C. POST HOC RECALIBRATION (5-fold CV inside each external cohort) ===", flush=True)
    rec = recal_all()
    for cohort, models in rec.items():
        print(f"  {cohort}")
        for m, r in models.items():
            for meth in ["original", "baseline", "baseline_and_slope"]:
                x = r[meth]
                print(f"    {m:15s} {meth:19s} pred36 {x['mean_predicted_36m']:.3f} vs obs {x['observed_KM_36m']:.3f} | "
                      f"slope {x['slope']:.2f} | IBS {x['IBS_6_36m']:.4f}")

    summary = {"table1": tab.to_dict(), "all_genes_internal_mean": intl.drop(columns=["lambdas"]).mean().to_dict(),
               "all_genes_external_GSE50081": ext, "recalibration": rec}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nSaved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
