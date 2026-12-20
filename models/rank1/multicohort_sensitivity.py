"""
Post hoc sensitivity analyses for the multi-cohort validation (labelled post hoc in the paper).

  A. Influence: pooled differences recomputed leaving out each primary cohort in turn (incl. GSE30219, whose
     patients are almost all stage I). Uses the per-cohort estimates already saved; nothing is refitted.
  B. Stronger clinical baseline: in cohorts that report pT and pN (GSE13213, GSE30219; secondary TCGA-LUAD and
     GSE50081), the four models are refitted on GSE68465 with the T/N clinical part of the main analysis
     (age, sex, T2, T3, T4, N1, N2) instead of stage group, using the same penalties as the frozen models,
     and evaluated once in those cohorts.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/multicohort_sensitivity.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multicohort_validation as mv          # loads cohorts and features (no fitting at import)
rc = mv.rc
OUT = Path("outputs/multicohort")
SPEC = json.loads((OUT / "frozen_models.json").read_text())
LG, LM, LG4 = SPEC["lambda_genes_M2"], SPEC["lambda_modules_M3"], SPEC["lambda_genes_M4"]


def clin_tn(df):
    a = (df["age"].fillna(mv.AGE_MED) - mv.AGE_MU) / mv.AGE_SD
    t, n = df["pT"].astype(float), df["pN"].astype(float).clip(upper=2)
    return np.column_stack([a, df["female"], t == 2, t == 3, t == 4, n == 1, n == 2]).astype(float)


def fit_tn():
    C = clin_tn(mv.GSE)
    nc = C.shape[1]
    X = {"M1": C, "M2": np.hstack([C, mv.G_DEV]), "M3": np.hstack([C, mv.M_DEV]), "M4": np.hstack([C, mv.M_DEV, mv.G_DEV])}
    P = {"M1": [1e-3] * nc, "M2": [1e-3] * nc + [LG] * mv.NG, "M3": [1e-3] * nc + [LM] * mv.NM,
         "M4": [1e-3] * nc + [LM] * mv.NM + [LG4] * mv.NG}
    return {k: rc.fit_cox(X[k], mv.T_DEV, mv.E_DEV, np.array(P[k], float))[0] for k in X}


if __name__ == "__main__":
    R = pd.read_csv(OUT / "per_cohort.csv")
    P = R[R["primary"]].reset_index(drop=True)
    print("=== A. LEAVE-ONE-COHORT-OUT (pooled difference, 95% CI) ===")
    comps = [("M2", "M1", "genes vs clinical"), ("M3", "M1", "modules vs clinical"),
             ("M4", "M1", "combined vs clinical"), ("M4", "M2", "combined vs genes")]
    loo = {}
    for drop in ["(none)"] + P["cohort"].tolist():
        Q = P if drop == "(none)" else P[P["cohort"] != drop]
        loo[drop] = {lab: mv.dl_pool(Q[f"d_{b}_{a}"], Q[f"se_{b}_{a}"]) for b, a, lab in comps}
        print(f"  without {drop:10s} " + " | ".join(
            f"{lab.split(' vs ')[0]}-{lab.split(' vs ')[1][:4]} {v['pooled']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
            for lab, v in loo[drop].items()))

    print("\n=== B. T/N CLINICAL BASELINE (cohorts reporting pT and pN) ===")
    B = fit_tn()
    tn = {}
    for name in ["GSE13213", "GSE30219", "TCGA-LUAD", "GSE50081"]:
        if name not in mv.EXT:
            continue
        df, F = mv.EXT[name]["df"], mv.EXT[name]["F"]
        ok = (df["pT"].notna() & df["pN"].notna()).to_numpy() if "pT" in df else np.zeros(len(df), bool)
        if ok.sum() < 30:
            print(f"  {name}: skipped (pT/pN for {int(ok.sum())} patients)")
            continue
        d, Fk = df[ok].reset_index(drop=True), F[ok].reset_index(drop=True)
        t, e = d["time"].to_numpy(float), d["event"].to_numpy(int)
        C = clin_tn(d)
        G = rc.within_cohort_z(Fk.reindex(columns=mv.G869))
        M = rc.within_cohort_z(mv.module_scores(Fk))
        lp = {"M1": C @ B["M1"], "M2": np.hstack([C, G]) @ B["M2"], "M3": np.hstack([C, M]) @ B["M3"],
              "M4": np.hstack([C, M, G]) @ B["M4"]}
        r = {"n": int(len(t)), "deaths": int(e.sum()), "primary": bool(mv.EXT[name]["primary"])}
        for k in lp:
            r[f"C_{k}"] = rc.harrell(t, e, lp[k])
        for b in ("M2", "M3", "M4"):
            se, ci = mv.boot_diff(t, e, lp["M1"], lp[b])
            r[f"d_{b}"], r[f"se_{b}"], r[f"ci_{b}"] = r[f"C_{b}"] - r["C_M1"], se, ci
        tn[name] = r
        print(f"  {name:10s} n={r['n']:4d} d={r['deaths']:3d} | clin(T/N) {r['C_M1']:.3f} | "
              + " | ".join(f"{lab} {r['d_' + b]:+.3f} [{r['ci_' + b][0]:+.3f},{r['ci_' + b][1]:+.3f}]"
                           for b, lab in [("M2", "genes"), ("M3", "modules"), ("M4", "combined")]))
    if len(tn) >= 2:
        print("  pooled over all T/N cohorts listed (primary + secondary):")
        for b, lab in [("M2", "genes"), ("M3", "modules"), ("M4", "combined")]:
            v = mv.dl_pool([r[f"d_{b}"] for r in tn.values()], [r[f"se_{b}"] for r in tn.values()])
            print(f"    {lab:9s} vs T/N clinical {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  I2 {v['I2']:.0f}%  k={v['k']}")
    json.dump({"leave_one_out": loo, "tn_baseline": tn}, open(OUT / "sensitivity_posthoc.json", "w"), indent=2, default=float)
    print(f"\nSaved to {(OUT / 'sensitivity_posthoc.json').resolve()}")
