"""
Final robustness checks requested in review (plan written to file before any result is computed; descriptive and
sensitivity analyses only: the frozen Part A models are not changed and no Part B model is re-selected).

A. Stage I cut-off sensitivity. The primary high-risk group (module component of the frozen M3 above the 67th
   percentile of the same component among GSE68465 stage I patients) is repeated with cut-offs at the 50th and 75th
   development percentiles, all fixed in GSE68465. Eight microarray cohorts, stage I only. For each cut-off: patients
   and deaths per group, 5-year overall survival per group (Kaplan-Meier), HR high vs low per cohort, random-effects
   pooled HR and cohort-stratified Cox HR. The 67th percentile remains the primary analysis.
B. Smoking in the clinical comparator. In every external cohort that reports smoking (complete cases, at least 30
   patients and 10 deaths), three Cox models on the same patients: (1) frozen clinical linear predictor (age, sex,
   stage); (2) + ever-smoking; (3) + ever-smoking + the frozen module score. Because smoking was not available in the
   development cohort, its coefficient is estimated within each cohort by cross-validation (5 folds x 20 repeats,
   predictions averaged), and model (1) is cross-validated identically. Gains in Harrell's C, (2)-(1) and (3)-(2),
   with paired bootstrap standard errors (500 resamples), pooled by random effects.
C. Which tumour biology do H&E slides recover? For each pathology encoder (Phikon, Midnight-12k), ridge regressions on
   PCA of the mean-pooled tile features (the same model as the Part B H&E-predicted RNA score) predict each of the four
   measured Hallmark module scores (proliferation, IFN-gamma, EMT, hypoxia) and the RNA risk score. TCGA-LUAD:
   out-of-sample predictions (5-fold cross-fitting, 10 repeats, averaged). CPTAC-LUAD: regressions fitted on all of
   TCGA, frozen, applied once. Reported: Pearson r (95% CI, Fisher) between each predicted and each measured score,
   with n. Correlation describes shared information only; it says nothing about added prognostic value.
Usage (from HCAF_Project, CPU):  python models/paper2/final_checks.py
"""
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

warnings.simplefilter("ignore")
OUT = Path("outputs/final_checks")
OUT.mkdir(parents=True, exist_ok=True)
FIG = Path("outputs/final_figures")
PLAN = OUT / "analysis_plan_final_checks.json"
if not PLAN.exists():
    txt = __doc__.split("Usage")[0].strip()
    PLAN.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": txt,
                                "sha256": hashlib.sha256(txt.encode()).hexdigest()}, indent=2))
plan = json.load(open(PLAN))
print(f"plan sha256 {plan['sha256'][:16]}... written {plan['written']}", flush=True)
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rank1"))
sys.path.insert(0, str(HERE.parent))
RES = {}


def km5(t, e):
    if len(t) < 2:
        return float("nan")
    return float(KaplanMeierFitter().fit(t, e).survival_function_at_times(60.0).iloc[0])


# ================================================================== A. stage I cut-offs
def part_a():
    import multicohort_validation as mv
    rc = mv.rc
    FZ = json.loads(Path("outputs/multicohort/frozen_models.json").read_text())
    B3 = np.array(FZ["coefficients"]["M3"])
    NC = mv.NC
    dev = mv.M_DEV @ B3[NC:]
    dev_s1 = dev[(mv.GSE["stage"] == 1).to_numpy()]
    mod = {g: rc.within_cohort_z(mv.module_scores(mv.EXT[g]["F"])) @ B3[NC:] for g in mv.PRIMARY}
    out = {}
    print("\n=== A. STAGE I CUT-OFF SENSITIVITY (cut-offs fixed in GSE68465 stage I; 67th percentile = primary) ===")
    for q, lab in ((0.50, "50th"), (2 / 3, "67th (primary)"), (0.75, "75th")):
        cut = float(np.quantile(dev_s1, q))
        rows, allp = [], []
        for g in mv.PRIMARY:
            df = mv.EXT[g]["df"]
            s1 = (df["stage"] == 1).to_numpy()
            t, e = df["time"].to_numpy(float)[s1], df["event"].to_numpy(int)[s1]
            hi = mod[g][s1] > cut
            r = {"cohort": g, "n_high": int(hi.sum()), "n_low": int((~hi).sum()), "deaths_high": int(e[hi].sum()),
                 "deaths_low": int(e[~hi].sum())}
            if hi.sum() >= 5 and (~hi).sum() >= 5 and e.sum() >= 5 and e[hi].sum() >= 1:
                s = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "h": hi.astype(int)}), "T", "E").summary.loc["h"]
                r["logHR"], r["se"] = float(s["coef"]), float(s["se(coef)"])
            rows.append(r)
            allp.append(pd.DataFrame({"cohort": g, "T": t, "E": e, "high": hi.astype(int)}))
        A = pd.concat(allp, ignore_index=True)
        q_ = pd.DataFrame(rows).dropna(subset=["logHR"])
        meta = mv.dl_pool(q_["logHR"], q_["se"])
        st = CoxPHFitter().fit(A[["T", "E", "high", "cohort"]], "T", "E", strata=["cohort"]).summary.loc["high"]
        hi, lo = A[A["high"] == 1], A[A["high"] == 0]
        o = {"cutoff_percentile": q, "cutoff_value": cut, "per_cohort": rows,
             "n_high": int(len(hi)), "n_low": int(len(lo)), "deaths_high": int(hi["E"].sum()), "deaths_low": int(lo["E"].sum()),
             "OS5y_high": km5(hi["T"].to_numpy(), hi["E"].to_numpy()), "OS5y_low": km5(lo["T"].to_numpy(), lo["E"].to_numpy()),
             "pooled_HR": float(np.exp(meta["pooled"])), "pooled_ci95": [float(np.exp(x)) for x in meta["ci95"]], "I2": meta["I2"],
             "stratified_HR": float(st["exp(coef)"]), "stratified_ci95": [float(st["exp(coef) lower 95%"]), float(st["exp(coef) upper 95%"])],
             "stratified_p": float(st["p"])}
        out[lab] = o
        print(f"  {lab:15s} high {o['n_high']:3d} ({o['deaths_high']} deaths) vs low {o['n_low']:3d} ({o['deaths_low']} deaths) | "
              f"5-y OS high {o['OS5y_high']:.2f} vs low {o['OS5y_low']:.2f} | pooled HR {o['pooled_HR']:.2f} "
              f"[{o['pooled_ci95'][0]:.2f}, {o['pooled_ci95'][1]:.2f}] I2 {o['I2']:.0f}% | stratified HR {o['stratified_HR']:.2f} "
              f"[{o['stratified_ci95'][0]:.2f}, {o['stratified_ci95'][1]:.2f}] p={o['stratified_p']:.2g}", flush=True)
    RES["A_stageI_cutoffs"] = out


# ================================================================== B. smoking in the clinical comparator
def cv_lp(X, t, e, seed, reps=20):
    """Cross-validated Cox linear predictor (5 folds x reps, averaged over repeats)."""
    P = np.zeros((reps, len(t)))
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        f = np.zeros(len(t), int)
        for v in (0, 1):
            j = np.where(e == v)[0]
            f[rng.permutation(j)] = np.arange(len(j)) % 5
        for k in range(5):
            tr, te = f != k, f == k
            d = pd.DataFrame(X[tr], columns=[f"x{i}" for i in range(X.shape[1])])
            d["T"], d["E"] = t[tr], e[tr]
            cph = CoxPHFitter(penalizer=0.01).fit(d, "T", "E")
            P[r, te] = X[te] @ cph.params_.to_numpy()
    return P.mean(0)


def part_b():
    import subgroup_analysis as sg
    rc = sg.rc
    log = []
    data = sg.load_all(log)
    rows = []
    print("\n=== B. SMOKING IN THE CLINICAL COMPARATOR (same complete-case patients; cross-validated within cohort) ===")
    for name, (df, F, plat) in data.items():
        sm = pd.to_numeric(df.get("ever_smoker", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(float)
        ok = np.isfinite(sm)
        if ok.sum() < 30 or df["event"].to_numpy(int)[ok].sum() < 10:
            continue
        d = df[ok].reset_index(drop=True)
        t, e = d["time"].to_numpy(float), d["event"].to_numpy(int)
        Mz = rc.within_cohort_z(sg.module_scores(F[ok].reset_index(drop=True)))
        lp1 = sg.clin_X(d) @ sg.B1
        s = Mz @ sg.B3[sg.B1.shape[0]:]
        s = (s - s.mean()) / s.std()
        X1, X2, X3 = lp1[:, None], np.column_stack([lp1, sm[ok]]), np.column_stack([lp1, sm[ok], s])
        p1, p2, p3 = cv_lp(X1, t, e, 11), cv_lp(X2, t, e, 11), cv_lp(X3, t, e, 11)
        c1, c2, c3 = (rc.harrell(t, e, x) for x in (p1, p2, p3))
        r = {"cohort": name, "platform": plat, "n": int(len(t)), "deaths": int(e.sum()), "ever_smoker_pct": float(100 * sm[ok].mean()),
             "C_clin": c1, "C_clin_smoke": c2, "C_clin_smoke_modules": c3,
             "d_smoke": c2 - c1, "se_smoke": sg.boot_dc(t, e, p1, p2, 0), "d_modules": c3 - c2, "se_modules": sg.boot_dc(t, e, p2, p3, 1)}
        rows.append(r)
        print(f"  {name:9s} n={r['n']:3d} deaths={r['deaths']:3d} ever-smokers {r['ever_smoker_pct']:.0f}% | C clin {c1:.3f}, "
              f"+smoking {c2:.3f} ({c2 - c1:+.3f}), +smoking+modules {c3:.3f} ({c3 - c2:+.3f})", flush=True)
    R = pd.DataFrame(rows)
    ps, pm = sg.dl_pool(R["d_smoke"], R["se_smoke"]), sg.dl_pool(R["d_modules"], R["se_modules"])
    RES["B_smoking"] = {"per_cohort": rows, "pooled_gain_smoking": ps, "pooled_gain_modules_beyond_smoking": pm,
                        "n": int(R["n"].sum()), "deaths": int(R["deaths"].sum()), "log": log}
    print(f"  POOLED ({len(R)} cohorts, {int(R['n'].sum())} patients, {int(R['deaths'].sum())} deaths): smoking added "
          f"{ps['pooled']:+.3f} [{ps['ci95'][0]:+.3f}, {ps['ci95'][1]:+.3f}] I2 {ps['I2']:.0f}%; modules beyond clinical + smoking "
          f"{pm['pooled']:+.3f} [{pm['ci95'][0]:+.3f}, {pm['ci95'][1]:+.3f}] I2 {pm['I2']:.0f}%", flush=True)


# ================================================================== C. image-predicted vs measured module scores
def r_ci(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    return r, float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))


def part_c():
    sys.argv = [sys.argv[0], "develop", "phikon"]
    import partb_models as p
    fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    names = fin["P3"]["features"][4:]
    LAB = {}
    for n in names:
        u = n.upper()
        LAB[n] = ("Proliferation" if ("E2F" in u or "G2M" in u or "PROLIF" in u or "MYC" in u) else "IFN-γ" if "INTERFERON" in u or "IFN" in u
                  else "EMT" if "EPITHELIAL" in u or "EMT" in u else "Hypoxia" if "HYPOXIA" in u else n)

    def measured(rna):
        common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
        base = rna[common].mean(axis=1)
        M = np.column_stack([rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base for m in names])
        Mz = p.zs(M)[0]
        R = p.rna_score(rna)[0]
        return np.column_stack([Mz, R])

    labels = [LAB[n] for n in names] + ["RNA risk score"]
    out = {}
    print("\n=== C. IMAGE-PREDICTED vs MEASURED MODULE SCORES (rows measured, columns predicted; Pearson r) ===")
    print(f"  modules: {dict(zip(names, labels))}")
    for enc in ("phikon", "midnight_t500"):
        p.ENC = enc
        ct, Ft, rt, _ = p.cohort("TCGA-LUAD", "tcga_luad")
        cc, Fc, rcp, _ = p.cohort("CPTAC-LUAD", "cptac_luad")
        Yt, Yc = measured(rt), measured(rcp)
        K = Yt.shape[1]
        Pt = np.zeros_like(Yt)
        for k in range(K):                                           # TCGA: out-of-sample, 5-fold x 10 repeats
            reps = []
            for s in range(10):
                f = np.random.default_rng(500 + s).permutation(len(Yt)) % 5
                h = np.zeros(len(Yt))
                for q in range(5):
                    h[f == q] = p.reg_apply(p.reg_fit(Ft[f != q], Yt[f != q, k], s), Ft[f == q])
                reps.append(h)
            Pt[:, k] = np.mean(reps, axis=0)
        Pc = np.column_stack([p.reg_apply(p.reg_fit(Ft, Yt[:, k], 999), Fc, within=True) for k in range(K)])   # frozen, once
        res = {}
        for cname, Y, P_ in (("TCGA-LUAD (cross-fitted)", Yt, Pt), ("CPTAC-LUAD (external)", Yc, Pc)):
            mat = [[r_ci(P_[:, j], Y[:, i]) for j in range(K)] for i in range(K)]
            res[cname] = {"n": int(len(Y)), "labels": labels, "r": [[m[0] for m in row] for row in mat],
                          "ci95": [[[m[1], m[2]] for m in row] for row in mat]}
            diag = ", ".join(f"{labels[i]} {mat[i][i][0]:.2f} [{mat[i][i][1]:.2f}, {mat[i][i][2]:.2f}]" for i in range(K))
            print(f"  {enc:13s} {cname:25s} n={len(Y)} | matched r: {diag}", flush=True)
        out[enc] = res
    RES["C_image_modules"] = out
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
        for a, enc in enumerate(("phikon", "midnight_t500")):
            for b, cname in enumerate(out[enc]):
                ax = axes[a, b]
                Rm = np.array(out[enc][cname]["r"])
                im = ax.imshow(Rm, cmap="RdBu_r", vmin=-1, vmax=1)
                for i in range(K):
                    for j in range(K):
                        ax.text(j, i, f"{Rm[i, j]:.2f}", ha="center", va="center", fontsize=9,
                                color="white" if abs(Rm[i, j]) > 0.55 else "black", fontweight="bold" if i == j else "normal")
                ax.set_xticks(range(K))
                ax.set_xticklabels([f"{l}\n(predicted)" for l in labels], fontsize=7.5)
                ax.set_yticks(range(K))
                ax.set_yticklabels([f"{l} (measured)" for l in labels], fontsize=8)
                ax.set_title(f"{'Phikon' if enc == 'phikon' else 'Midnight-12k'} | {cname}, n = {out[enc][cname]['n']}", fontsize=10)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Pearson r")
        fig.suptitle("Tumour biology recovered from H&E slides: slide-predicted vs measured RNA module scores", fontsize=12)
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"fig_image_modules.{ext}", dpi=300, bbox_inches="tight")
        print(f"  saved {FIG / 'fig_image_modules.png'}")
    except Exception as ex:
        print(f"  figure not made: {ex!r}")


for name, fn in (("A", part_a), ("B", part_b), ("C", part_c)):
    try:
        fn()
    except Exception as ex:
        import traceback
        traceback.print_exc()
        RES[f"{name}_error"] = repr(ex)
    json.dump(RES, open(OUT / "final_checks.json", "w"), indent=2, default=float)
print(f"\nsaved {OUT / 'final_checks.json'}")
