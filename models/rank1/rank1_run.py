"""
Rank 1 pipeline: clinically anchored penalized Cox, GSE68465 -> frozen TCGA-LUAD.

Steps (all rules fixed before any new external result is seen):
  1. Repeated nested CV on GSE68465 (10 outer seeds x 5 folds, 3 inner folds), shared-variable model
     (age, sex, pT, pN + genes shared with TCGA). Gene penalty grid includes "genes off".
     Per seed: out-of-fold risks, survival probabilities and KM groups (cutpoints from training folds).
  2. Final model: penalty tuned by repeated 5x3 CV (seed 42) on all of GSE68465, fitted once, frozen
     and saved (coefficients, scalers, Breslow baseline hazard, KM cutpoints).
  3. Frozen evaluation on TCGA-LUAD (primary: stage IV excluded; sensitivity: included).
  Metrics: Harrell C, Uno C (tau = 36 mo), td-AUC (12/36/60 mo), IBS (6-36 mo), calibration at 36 mo,
  LRT + HR per SD for the gene score, KM tertiles + log-rank, paired bootstrap of every difference.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python rank1_run.py [n_seeds] [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc

# ---------------- fixed design ----------------
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N_WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
SEEDS = [100 + i for i in range(N_SEEDS)]
FINAL_SEED = 42
LAMBDAS = [1.0, 10.0, 100.0, 1000.0]
TAU = 36.0                                   # Uno C truncation (months)
HORIZONS = [12.0, 36.0, 60.0]                # td-AUC horizons (months)
CAL_H = 36.0                                 # calibration horizon (months)
IBS_GRID = np.linspace(6.0, 36.0, 31)        # IBS range (months)
N_BOOT = 1000

ROOT = Path("outputs/gse68465_survival_inputs")
OUT = Path("outputs/rank1_results")
(OUT / "frozen_model").mkdir(parents=True, exist_ok=True)
(OUT / "cv_oof").mkdir(parents=True, exist_ok=True)

GSE, G_ALL, N_DROPPED = rc.load_gse(ROOT)
TC, TC_G, SHARED = rc.load_tcga("outputs/tcga_luad_validation_clinical.csv", os.environ["TCGA"], list(G_ALL.columns))
G = G_ALL[SHARED]
T_ALL, E_ALL = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)


def metrics_block(t, e, lp, bh, gene_lp=None, clin_lp=None):
    cens = rc._km_censoring(t, e)
    out = {"n": int(len(t)), "events": int(e.sum()),
           "harrell_C": rc.harrell(t, e, lp), "uno_C_tau36": rc.uno_c(t, e, lp, TAU, cens)}
    for h in HORIZONS:
        out[f"tdAUC_{int(h)}m"] = rc.td_auc(t, e, lp, h, cens)
    out["IBS_6_36m"] = rc.ibs(t, e, bh, lp, IBS_GRID, cens)
    cal = rc.calibration(t, e, lp, bh, CAL_H)
    out["cal_slope"], out["cal_slope_ci95"] = cal["slope"], cal["slope_ci95"]
    out["cal_mean_pred_36m"], out["cal_obs_KM_36m"] = cal["mean_predicted_risk"], cal["observed_risk_KM"]
    out["_cal_groups"] = cal["groups"]
    if gene_lp is not None:
        out.update(rc.lrt_added(t, e, clin_lp, gene_lp))
    return out


# ---------------- step 1: one seed of repeated nested CV ----------------
def run_seed(seed):
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    n = len(E_ALL)
    lp_full, lp_clin, lp_gene = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    s36_full, s36_clin = np.full(n, np.nan), np.full(n, np.nan)
    grp = np.full(n, -1)
    picked, nonconv = [], 0
    for k, (tr, te) in enumerate(outer.split(np.zeros(n), E_ALL), start=1):
        inner = StratifiedKFold(3, shuffle=True, random_state=seed + k)
        grid = LAMBDAS + [None]
        sc = {i: [] for i in range(len(grid))}
        for a, b in inner.split(np.zeros(len(tr)), E_ALL[tr]):
            itr, iva = tr[a], tr[b]
            p = rc.Prep().fit(GSE.iloc[itr], G.iloc[itr])
            Xa, Xb = p.full(GSE.iloc[itr], G.iloc[itr]), p.full(GSE.iloc[iva], G.iloc[iva])
            for i, lam in enumerate(grid):
                beta, ok = rc.fit_model(Xa, T_ALL[itr], E_ALL[itr], lam)
                nonconv += not ok
                sc[i].append(rc.harrell(T_ALL[iva], E_ALL[iva], Xb @ beta))
        best = max(sc, key=lambda i: (np.mean(sc[i]), i))      # tie -> stronger penalty / genes off
        lam = grid[best]
        picked.append("off" if lam is None else lam)
        p = rc.Prep().fit(GSE.iloc[tr], G.iloc[tr])
        Xtr, Xte = p.full(GSE.iloc[tr], G.iloc[tr]), p.full(GSE.iloc[te], G.iloc[te])
        bf, ok1 = rc.fit_model(Xtr, T_ALL[tr], E_ALL[tr], lam)
        bc, ok2 = rc.fit_model(Xtr, T_ALL[tr], E_ALL[tr], None)
        nonconv += (not ok1) + (not ok2)
        tr_lp_f, tr_lp_c = Xtr @ bf, Xtr @ bc
        lp_full[te], lp_clin[te] = Xte @ bf, Xte @ bc
        lp_gene[te] = Xte[:, rc.NCLIN:] @ bf[rc.NCLIN:]
        s36_full[te] = rc.surv_prob(rc.breslow(tr_lp_f, T_ALL[tr], E_ALL[tr]), Xte @ bf, CAL_H)[:, 0]
        s36_clin[te] = rc.surv_prob(rc.breslow(tr_lp_c, T_ALL[tr], E_ALL[tr]), Xte @ bc, CAL_H)[:, 0]
        cuts = np.quantile(tr_lp_f, [1 / 3, 2 / 3])                 # cutpoints from the training fold
        grp[te] = rc.risk_groups(Xte @ bf, cuts)
    oof = pd.DataFrame({"sample_id": GSE["sample_id"], "time": T_ALL, "event": E_ALL,
                        "lp_clin_plus_genes": lp_full, "lp_clinical_only": lp_clin, "lp_gene_part": lp_gene,
                        "S36_clin_plus_genes": s36_full, "S36_clinical_only": s36_clin, "risk_group_tertile": grp})
    oof.to_csv(OUT / "cv_oof" / f"oof_seed{seed}.csv", index=False)

    row = {"seed": seed, "lambda_picked": "|".join(map(str, picked)),
           "folds_genes_off": sum(x == "off" for x in picked), "nonconverged": nonconv}
    cens = rc._km_censoring(T_ALL, E_ALL)
    for name, lp in [("full", lp_full), ("clin", lp_clin)]:
        row[f"harrell_{name}"] = rc.harrell(T_ALL, E_ALL, lp)
        row[f"uno36_{name}"] = rc.uno_c(T_ALL, E_ALL, lp, TAU, cens)
        for h in HORIZONS:
            row[f"auc{int(h)}_{name}"] = rc.td_auc(T_ALL, E_ALL, lp, h, cens)
    for name, s in [("full", s36_full), ("clin", s36_clin)]:
        row[f"brier36_{name}"] = rc.brier(T_ALL, E_ALL, s, CAL_H, cens)
    l = rc.lrt_added(T_ALL, E_ALL, lp_clin, lp_gene)
    row.update({"lrt_chi2": l["lrt_chi2"], "lrt_p": l["lrt_p"], "gene_HR_per_SD": l["gene_HR_per_SD"]})
    if (grp >= 0).all() and len(np.unique(grp)) > 1:
        row["logrank_p_tertiles"] = float(multivariate_logrank_test(T_ALL, grp, E_ALL).p_value)
    return row


# ---------------- step 2: final frozen model ----------------
def final_model():
    rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=FINAL_SEED)
    cv = {lam: [] for lam in LAMBDAS}
    for tr, te in rs.split(np.zeros(len(E_ALL)), E_ALL):
        p = rc.Prep().fit(GSE.iloc[tr], G.iloc[tr])
        Xa, Xb = p.full(GSE.iloc[tr], G.iloc[tr]), p.full(GSE.iloc[te], G.iloc[te])
        for lam in LAMBDAS:
            beta, _ = rc.fit_model(Xa, T_ALL[tr], E_ALL[tr], lam)
            cv[lam].append(rc.harrell(T_ALL[te], E_ALL[te], Xb @ beta))
    lam = max(LAMBDAS, key=lambda L: (np.mean(cv[L]), L))
    p = rc.Prep().fit(GSE, G)
    X = p.full(GSE, G)
    bf, ok1 = rc.fit_model(X, T_ALL, E_ALL, lam)
    bc, ok2 = rc.fit_model(X, T_ALL, E_ALL, None)
    lp_f, lp_c = X @ bf, X @ bc
    model = {"lambda": lam, "cv_mean_c": {str(k): float(np.mean(v)) for k, v in cv.items()},
             "beta_full": bf, "beta_clin": bc, "prep": p,
             "bh_full": rc.breslow(lp_f, T_ALL, E_ALL), "bh_clin": rc.breslow(lp_c, T_ALL, E_ALL),
             "cuts": np.quantile(lp_f, [1 / 3, 2 / 3]), "converged": bool(ok1 and ok2)}
    fm = OUT / "frozen_model"
    pd.DataFrame({"feature": rc.CLIN_COLS + SHARED, "beta_clin_plus_genes": bf, "beta_clinical_only": bc}).to_csv(
        fm / "coefficients.csv", index=False)
    pd.DataFrame({"time_months": model["bh_full"][0], "H0_clin_plus_genes": model["bh_full"][1]}).to_csv(
        fm / "baseline_hazard_full.csv", index=False)
    pd.DataFrame({"time_months": model["bh_clin"][0], "H0_clinical_only": model["bh_clin"][1]}).to_csv(
        fm / "baseline_hazard_clinical.csv", index=False)
    (fm / "model_spec.json").write_text(json.dumps({
        "lambda_genes": lam, "clinical_ridge": rc.CLIN_RIDGE, "clinical_columns": rc.CLIN_COLS,
        "n_genes": len(SHARED), "risk_tertile_cutpoints": model["cuts"].tolist(),
        "external_gene_scaling": "z-score within the external cohort",
        "scalers": p.to_dict(SHARED)}, indent=1))
    return model


# ---------------- step 3: frozen external evaluation ----------------
def bootstrap_diffs(t, e, a, b, ga_bh, gb_bh):
    """Paired bootstrap of (clin+genes) - (clinical-only) for Harrell, Uno, AUC36, IBS."""
    rng = np.random.default_rng(0)
    out = {k: [] for k in ["harrell_C", "uno_C_tau36", "tdAUC_36m", "IBS_6_36m"]}
    n = len(t)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        ti, ei = t[i], e[i]
        cens = rc._km_censoring(ti, ei)
        out["harrell_C"].append(rc.harrell(ti, ei, b[i]) - rc.harrell(ti, ei, a[i]))
        out["uno_C_tau36"].append(rc.uno_c(ti, ei, b[i], TAU, cens) - rc.uno_c(ti, ei, a[i], TAU, cens))
        out["tdAUC_36m"].append(rc.td_auc(ti, ei, b[i], 36.0, cens) - rc.td_auc(ti, ei, a[i], 36.0, cens))
        out["IBS_6_36m"].append(rc.ibs(ti, ei, gb_bh, b[i], IBS_GRID, cens) - rc.ibs(ti, ei, ga_bh, a[i], IBS_GRID, cens))
    return {k: {"ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
                "frac_above_0": float(np.mean(np.array(v) > 0))} for k, v in out.items()}


def external(model, mask, label):
    p = model["prep"]
    Xc = p.clin(TC)
    X = np.hstack([Xc, rc.within_cohort_z(TC_G)])
    m = mask.to_numpy()
    t, e = TC["time"].to_numpy(float)[m], TC["event"].to_numpy(int)[m]
    lp_f, lp_c = (X @ model["beta_full"])[m], (X @ model["beta_clin"])[m]
    lp_g = (X[:, rc.NCLIN:] @ model["beta_full"][rc.NCLIN:])[m]
    res = {"label": label,
           "clin_plus_genes": metrics_block(t, e, lp_f, model["bh_full"], lp_g, lp_c),
           "clinical_only": metrics_block(t, e, lp_c, model["bh_clin"])}
    res["paired_bootstrap_full_minus_clin"] = bootstrap_diffs(t, e, lp_c, lp_f, model["bh_clin"], model["bh_full"])
    grp = rc.risk_groups(lp_f, model["cuts"])
    res["km_tertiles"] = {"n_per_group": np.bincount(grp, minlength=3).tolist(),
                          "events_per_group": [int(e[grp == k].sum()) for k in range(3)],
                          "logrank_p": float(multivariate_logrank_test(t, grp, e).p_value)}
    return res, (t, e, grp)


def km_plot(t, e, grp, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k, name in enumerate(["Low risk", "Intermediate risk", "High risk"]):
        if (grp == k).sum() == 0:
            continue
        KaplanMeierFitter().fit(t[grp == k], e[grp == k], label=f"{name} (n={int((grp == k).sum())})").plot_survival_function(ax=ax, ci_show=False)
    ax.set_xlabel("Months"); ax.set_ylabel("Overall survival"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def cal_plot(groups, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    g = pd.DataFrame(groups)
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    lim = max(g["predicted_risk"].max(), g["observed_risk_KM"].max()) * 1.1
    ax.plot([0, lim], [0, lim], ls="--", c="grey", lw=1)
    ax.plot(g["predicted_risk"], g["observed_risk_KM"], "o-")
    ax.set_xlabel("Predicted 3-year risk"); ax.set_ylabel("Observed 3-year risk (KM)"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def clean(d):
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    if isinstance(d, (np.floating, np.integer)):
        return d.item()
    return d


if __name__ == "__main__":
    t0 = _time.time()
    print(f"GSE68465: {len(GSE)} patients kept ({N_DROPPED} dropped), {int(E_ALL.sum())} events; "
          f"shared genes {len(SHARED)}; {N_SEEDS} seeds, {N_WORKERS} workers", flush=True)

    # step 1
    res_csv = OUT / "cv_seed_metrics.csv"
    rows = pd.read_csv(res_csv).to_dict("records") if res_csv.exists() else []
    done = {int(r["seed"]) for r in rows}
    todo = [s for s in SEEDS if s not in done]
    def record(r):
        rows.append(r)
        pd.DataFrame(rows).to_csv(res_csv, index=False)
        print(f"Seed {r['seed']}: Harrell clin {r['harrell_clin']:.4f} -> +genes {r['harrell_full']:.4f} "
              f"({r['harrell_full'] - r['harrell_clin']:+.4f}); LRT p={r['lrt_p']:.3g}; genes off {r['folds_genes_off']}/5 "
              f"({_time.time() - t0:.0f}s)", flush=True)
    if N_WORKERS > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(todo))) as ex:
            for f in as_completed([ex.submit(run_seed, s) for s in todo]):
                record(f.result())
    else:
        for s in todo:
            record(run_seed(s))
    cv = pd.DataFrame(rows)
    cv = cv[cv["seed"].isin(SEEDS)].sort_values("seed")
    cv_summary = {}
    for m in ["harrell", "uno36", "auc12", "auc36", "auc60", "brier36"]:
        f, c = cv[f"{m}_full"], cv[f"{m}_clin"]
        cv_summary[m] = {"clinical_only_mean": c.mean(), "clin_plus_genes_mean": f.mean(),
                         "diff_mean": (f - c).mean(), "diff_sd": (f - c).std(ddof=1) if len(cv) > 1 else None,
                         "seeds_full_better": int(((f < c) if m == "brier36" else (f > c)).sum())}
    cv_summary["lrt_p_median"] = cv["lrt_p"].median()
    cv_summary["gene_HR_per_SD_mean"] = cv["gene_HR_per_SD"].mean()
    cv_summary["total_folds_genes_off"] = int(cv["folds_genes_off"].sum())
    cv_summary["nonconverged_fits"] = int(cv["nonconverged"].sum())

    # KM + calibration figures for the first seed (OOF, leak-free)
    oof0 = pd.read_csv(OUT / "cv_oof" / f"oof_seed{SEEDS[0]}.csv")
    km_plot(oof0["time"].to_numpy(), oof0["event"].to_numpy(), oof0["risk_group_tertile"].to_numpy(),
            f"GSE68465 out-of-fold, seed {SEEDS[0]} (training-fold tertiles)", OUT / "km_gse_oof.png")

    # step 2
    model = final_model()
    print(f"Final model: gene lambda = {model['lambda']}; GSE CV means {model['cv_mean_c']}", flush=True)

    # step 3
    valid = TC["pT"].notna() & TC["pN"].notna() & (TC["time"] > 0) & TC["event"].notna()
    prim = valid & ~TC["stage4"]
    ext_p, (tp, ep, gp) = external(model, prim, "TCGA-LUAD, stage IV excluded (primary)")
    ext_s, _ = external(model, valid, "TCGA-LUAD, stage IV included (sensitivity)")
    km_plot(tp, ep, gp, "TCGA-LUAD (frozen model, GSE68465 tertile cutpoints)", OUT / "km_tcga.png")
    cal_plot(ext_p["clin_plus_genes"]["_cal_groups"], "TCGA-LUAD calibration at 3 years", OUT / "calibration_tcga_36m.png")
    pd.DataFrame(ext_p["clin_plus_genes"]["_cal_groups"]).to_csv(OUT / "calibration_tcga_36m.csv", index=False)

    summary = clean({"cv_repeated_nested": cv_summary,
                     "final_model": {"lambda": model["lambda"], "cv_mean_c": model["cv_mean_c"], "converged": model["converged"]},
                     "external_primary": ext_p, "external_sensitivity": ext_s,
                     "settings": {"seeds": SEEDS, "tau": TAU, "horizons": HORIZONS, "cal_horizon": CAL_H,
                                  "ibs_grid": [IBS_GRID[0], IBS_GRID[-1]], "n_boot": N_BOOT}})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    # printed report
    print("\n=== REPEATED NESTED CV, GSE68465 (mean over seeds) ===")
    for m, v in cv_summary.items():
        if isinstance(v, dict):
            sd = f", SD {v['diff_sd']:.4f}" if v["diff_sd"] is not None else ""
            print(f"  {m:8s} clinical {v['clinical_only_mean']:.4f} | +genes {v['clin_plus_genes_mean']:.4f} | "
                  f"diff {v['diff_mean']:+.4f}{sd} | seeds better {v['seeds_full_better']}/{len(cv)}")
    print(f"  LRT median p {cv_summary['lrt_p_median']:.3g}; gene HR/SD mean {cv_summary['gene_HR_per_SD_mean']:.2f}; "
          f"folds genes-off {cv_summary['total_folds_genes_off']}; non-converged fits {cv_summary['nonconverged_fits']}")
    for res in (ext_p, ext_s):
        f, c, b = res["clin_plus_genes"], res["clinical_only"], res["paired_bootstrap_full_minus_clin"]
        print(f"\n=== {res['label']}: n={f['n']}, events={f['events']} ===")
        for k in ["harrell_C", "uno_C_tau36", "tdAUC_12m", "tdAUC_36m", "tdAUC_60m", "IBS_6_36m", "cal_slope"]:
            line = f"  {k:12s} clinical {c[k]:.4f} | +genes {f[k]:.4f}"
            if k in b:
                line += f" | diff {f[k] - c[k]:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]"
            print(line)
        print(f"  calibration at 36 m (+genes): mean predicted {f['cal_mean_pred_36m']:.3f} vs observed KM {f['cal_obs_KM_36m']:.3f}")
        print(f"  gene score: LRT chi2 {f['lrt_chi2']:.2f}, p={f['lrt_p']:.3g}; HR per SD {f['gene_HR_per_SD']:.2f} "
              f"({f['gene_HR_ci95'][0]:.2f}-{f['gene_HR_ci95'][1]:.2f})")
        print(f"  KM tertiles n={res['km_tertiles']['n_per_group']} events={res['km_tertiles']['events_per_group']} "
              f"log-rank p={res['km_tertiles']['logrank_p']:.3g}")
    print(f"\nSaved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
