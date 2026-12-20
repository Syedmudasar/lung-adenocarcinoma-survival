"""
Step 5b: pre-specified multi-cohort validation (8 new independent cohorts, frozen models from GSE68465 only).

The plan below is written to outputs/multicohort/analysis_plan.json BEFORE any new-cohort outcome is used.

Development (GSE68465 only, n = 439): stage group I/II/III derived from pT/pN (AJCC 6th grouping, M0).
  Clinical part (all models): age (standardised), female, stage II, stage III; ridge 1e-3 (effectively unpenalised).
  M1 clinical            clinical only
  M2 genes               clinical + the 869 model genes (ridge, lambda in 1/10/100/1000 by repeated 5x3 CV)
  M3 modules             clinical + 5 single-sample modules (proliferation, IFN-gamma, EMT, hypoxia, cytolytic;
                         ridge, lambda in 0.01/0.1/1/10)
  M4 combined            clinical + modules (lambda fixed at M3's) + 869 genes (lambda tuned as M2)
  Gene and module values are standardised with GSE68465 statistics (outcome-blind); every external cohort is
  standardised within itself (genes; module scores), as in all earlier analyses. Missing genes are set to 0.
Validation: GSE72094, GSE31210, GSE41271, GSE13213, GSE37745, GSE26939, GSE30219, GSE14814 (primary set);
  TCGA-LUAD and GSE50081 reported as secondary (already used in earlier comparisons).
  Excluded before analysis: GSE11969 (duplicate of GSE13213), GSE42127 (duplicate of GSE41271),
  GSE29016 (survival coding unverifiable), GSE3141 (no clinical variables).
Metrics: per cohort Harrell C of M1-M4; paired bootstrap (1,000) of C differences (M2-M1, M3-M1, M4-M1, M4-M2);
  DerSimonian-Laird random-effects pooling of each difference across the primary cohorts (I^2 reported);
  pooled HR per SD of the gene part and the module part adjusted for the clinical score; stage I subgroup
  (pooled C differences among stage I patients); JBR.10 (GSE14814): HR per SD of the M2 risk score in each arm
  and the risk x chemotherapy interaction (exploratory).
Sensitivity: GSE31210 without adjuvant/incomplete-resection cases; GSE37745 without adjuvant-treated cases.
Decision rules (fixed now):
  (1) genes add to stage if pooled C(M2) - C(M1) > 0 with 95% CI excluding 0;
  (2) M4 replaces M2 as the main model only if pooled C(M4) - C(M2) > 0 with 95% CI excluding 0;
  (3) M3 is called non-inferior to M2 if the 95% CI of pooled C(M3) - C(M2) lies above -0.01.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/multicohort_validation.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob
import json
import sys
import time as _time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc
from harmonize_cohorts import tn_to_group

warnings.simplefilter("ignore")
OUT = Path("outputs/multicohort")
OUT.mkdir(parents=True, exist_ok=True)
PRIMARY = ["GSE72094", "GSE31210", "GSE41271", "GSE13213", "GSE37745", "GSE26939", "GSE30219", "GSE14814"]
N_BOOT = 1000
GENE_LAMS = [1.0, 10.0, 100.0, 1000.0]
MOD_LAMS = [0.01, 0.1, 1.0, 10.0]
HALLMARK = {"proliferation": ["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT"],
            "ifng_immune": ["HALLMARK_INTERFERON_GAMMA_RESPONSE"],
            "emt_stroma": ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"],
            "hypoxia": ["HALLMARK_HYPOXIA"]}
CURATED = {"cytolytic": ["GZMA", "PRF1"]}

PLAN = {k.strip(): v for k, v in [
    ("design", __doc__.split("Usage")[0].strip()),
    ("primary_cohorts", PRIMARY),
    ("secondary_cohorts", ["TCGA-LUAD", "GSE50081"])]}
(OUT / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))

# ------------------------------------------------------------------ development data
GSE, _, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
GSE["stage"] = [tn_to_group(t, n) for t, n in zip(GSE["pT"], GSE["pN"])]
T_DEV, E_DEV = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)
G869 = pd.read_csv("outputs/rank1_results/frozen_model/coefficients.csv")["feature"].tolist()[rc.NCLIN:]
F68 = pd.read_csv("data/full_matrices/gse68465_genes_full.csv.gz").set_index("sample_id").reindex(GSE["sample_id"].astype(str))

clin = pd.read_csv("data/cohorts/clinical_harmonized.csv")
EXT = {}
for g in PRIMARY:
    df = clin[clin["cohort"] == g].reset_index(drop=True)
    F = pd.read_csv(f"data/cohorts/{g}_genes.csv.gz").set_index("sample_id").reindex(df["sample_id"].astype(str))
    EXT[g] = {"df": df, "F": F.reset_index(drop=True), "primary": True}
try:                                    # secondary cohorts (already used): TCGA-LUAD and GSE50081
    import benchmark_signatures as bs
    for name, c in bs.COHORTS.items():
        df = c["df"].copy()
        df["stage"] = [tn_to_group(t, n) for t, n in zip(df["pT"], df["pN"])]
        EXT[name] = {"df": df.reset_index(drop=True), "F": c["F"].reset_index(drop=True), "primary": False}
except Exception as e:
    print(f"secondary cohorts skipped: {e!r}")

COMMON = set(F68.columns)
for g in PRIMARY:
    COMMON &= set(EXT[g]["F"].columns)
COMMON = sorted(COMMON)
SETS = {}
for line in open(sorted(glob.glob("data/genesets/h.all*.gmt"))[-1]):
    p = line.rstrip("\n").split("\t")
    SETS[p[0]] = p[2:]
MODULES = {m: sorted({x for s in names for x in SETS.get(s, [])} & set(COMMON)) for m, names in HALLMARK.items()}
MODULES.update({m: sorted(set(v) & set(COMMON)) for m, v in CURATED.items()})
MODULES = {m: v for m, v in MODULES.items() if len(v) >= 2}


# ------------------------------------------------------------------ features
AGE_MED, AGE_MU, AGE_SD = float(GSE["age"].median()), float(GSE["age"].fillna(GSE["age"].median()).mean()), float(GSE["age"].fillna(GSE["age"].median()).std(ddof=0))


def clin_X(df):
    a = (df["age"].fillna(AGE_MED) - AGE_MU) / AGE_SD
    return np.column_stack([a, df["female"], df["stage"] == 2, df["stage"] == 3]).astype(float)


def module_scores(F):
    base = F.reindex(columns=COMMON).astype(float).mean(axis=1)
    return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in MODULES.items()})


def dev_z(X):
    X = X.astype(float)
    med = X.median()
    X = X.fillna(med)
    mu, sd = X.mean(), X.std(ddof=0).replace(0, np.nan)
    return ((X - mu) / sd).fillna(0.0).to_numpy(float)


C_DEV = clin_X(GSE)
G_DEV = dev_z(F68.reindex(columns=G869))
M_DEV = dev_z(module_scores(F68))
NC, NM, NG = C_DEV.shape[1], M_DEV.shape[1], G_DEV.shape[1]


def design(kind, C, M, G):
    return {"M1": C, "M2": np.hstack([C, G]), "M3": np.hstack([C, M]), "M4": np.hstack([C, M, G])}[kind]


def pen(kind, lm, lg):
    p = {"M1": [1e-3] * NC, "M2": [1e-3] * NC + [lg] * NG, "M3": [1e-3] * NC + [lm] * NM,
         "M4": [1e-3] * NC + [lm] * NM + [lg] * NG}[kind]
    return np.array(p, float)


def cv_score(kind, lm, lg):
    X = design(kind, C_DEV, M_DEV, G_DEV)
    sc = []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(np.zeros(len(E_DEV)), E_DEV):
        b, _ = rc.fit_cox(X[tr], T_DEV[tr], E_DEV[tr], pen(kind, lm, lg))
        sc.append(rc.harrell(T_DEV[te], E_DEV[te], X[te] @ b))
    return float(np.mean(sc))


def fit(kind, lm, lg):
    b, ok = rc.fit_cox(design(kind, C_DEV, M_DEV, G_DEV), T_DEV, E_DEV, pen(kind, lm, lg))
    return b


# ------------------------------------------------------------------ statistics
def boot_diff(t, e, a, b):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        d.append(rc.harrell(t[i], e[i], b[i]) - rc.harrell(t[i], e[i], a[i]))
    d = np.array(d)
    return float(np.std(d, ddof=1)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def dl_pool(y, se):
    y, se = np.asarray(y, float), np.asarray(se, float)
    w = 1 / se ** 2
    fixed = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - fixed) ** 2))
    k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    return {"pooled": est, "ci95": [est - 1.96 * s, est + 1.96 * s], "se": s, "tau2": float(tau2),
            "I2": float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, "k": k}


def log_hr(t, e, clin_lp, part):
    r = rc.lrt_added(t, e, clin_lp, part)
    lo, hi = np.log(r["gene_HR_ci95"])
    return float(np.log(r["gene_HR_per_SD"])), float((hi - lo) / (2 * 1.96))


if __name__ == "__main__":
    t0 = _time.time()
    print("modules: " + ", ".join(f"{m} {len(g)}" for m, g in MODULES.items()) + f" | common genes {len(COMMON)}")
    lg = max(GENE_LAMS, key=lambda l: (cv_score("M2", None, l), l))
    lm = max(MOD_LAMS, key=lambda l: (cv_score("M3", l, None), l))
    lg4 = max(GENE_LAMS, key=lambda l: (cv_score("M4", lm, l), l))
    B = {"M1": fit("M1", None, None), "M2": fit("M2", None, lg), "M3": fit("M3", lm, None), "M4": fit("M4", lm, lg4)}
    print(f"frozen on GSE68465: gene lambda {lg}, module lambda {lm}, combined gene lambda {lg4} ({_time.time() - t0:.0f}s)", flush=True)
    json.dump({"lambda_genes_M2": lg, "lambda_modules_M3": lm, "lambda_genes_M4": lg4,
               "coefficients": {k: v.tolist() for k, v in B.items()}, "modules": MODULES}, open(OUT / "frozen_models.json", "w"))

    rows, store = [], {}
    for name, c in EXT.items():
        df, F = c["df"], c["F"]
        t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
        C = clin_X(df)
        G = rc.within_cohort_z(F.reindex(columns=G869))
        M = rc.within_cohort_z(module_scores(F))
        lp = {k: design(k, C, M, G) @ B[k] for k in B}
        store[name] = (t, e, lp, C, M, G, df)
        r = {"cohort": name, "primary": c["primary"], "n": len(t), "deaths": int(e.sum()),
             "genes_present": int(F.reindex(columns=G869).notna().any().sum())}
        for k in B:
            r[f"C_{k}"] = rc.harrell(t, e, lp[k])
        for a, b in [("M1", "M2"), ("M1", "M3"), ("M1", "M4"), ("M2", "M4"), ("M2", "M3")]:
            se, ci = boot_diff(t, e, lp[a], lp[b])
            r[f"d_{b}_{a}"], r[f"se_{b}_{a}"], r[f"ci_{b}_{a}"] = r[f"C_{b}"] - r[f"C_{a}"], se, ci
        r["logHR_genes"], r["se_logHR_genes"] = log_hr(t, e, lp["M1"], G @ B["M2"][NC:])
        r["logHR_modules"], r["se_logHR_modules"] = log_hr(t, e, lp["M1"], M @ B["M3"][NC:])
        s1 = (df["stage"] == 1).to_numpy()
        if s1.sum() > 30 and e[s1].sum() >= 10:
            for b in ("M2", "M3", "M4"):
                se, _ = boot_diff(t[s1], e[s1], lp["M1"][s1], lp[b][s1])
                r[f"s1_d_{b}"], r[f"s1_se_{b}"] = rc.harrell(t[s1], e[s1], lp[b][s1]) - rc.harrell(t[s1], e[s1], lp["M1"][s1]), se
        rows.append(r)
        print(f"  {name:10s} n={len(t):4d} deaths={int(e.sum()):3d} | C: clin {r['C_M1']:.3f} genes {r['C_M2']:.3f} "
              f"modules {r['C_M3']:.3f} combined {r['C_M4']:.3f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "per_cohort.csv", index=False)

    P = R[R["primary"]]
    pooled = {}
    for b, a in [("M2", "M1"), ("M3", "M1"), ("M4", "M1"), ("M4", "M2"), ("M3", "M2")]:
        pooled[f"{b}-{a}"] = dl_pool(P[f"d_{b}_{a}"], P[f"se_{b}_{a}"])
    for part in ("genes", "modules"):
        p = dl_pool(P[f"logHR_{part}"], P[f"se_logHR_{part}"])
        pooled[f"HR_per_SD_{part}"] = {"pooled": float(np.exp(p["pooled"])), "ci95": [float(np.exp(x)) for x in p["ci95"]], "I2": p["I2"], "k": p["k"]}
    for b in ("M2", "M3", "M4"):
        if f"s1_d_{b}" in P:
            q = P.dropna(subset=[f"s1_d_{b}"])
            if len(q) >= 2:
                pooled[f"stageI_{b}-M1"] = dl_pool(q[f"s1_d_{b}"], q[f"s1_se_{b}"])

    sens = {}
    for name, flag, label in [("GSE31210", "adjuvant_or_incomplete", "GSE31210 without adjuvant/incomplete"),
                              ("GSE37745", "adjuvant", "GSE37745 without adjuvant-treated")]:
        if name in store:
            t, e, lp, *_, df = store[name]
            keep = (df[flag].fillna(0) != 1).to_numpy()
            sens[label] = {"n": int(keep.sum()), **{f"C_{k}": rc.harrell(t[keep], e[keep], lp[k][keep]) for k in lp}}

    jbr = {}
    if "GSE14814" in store:
        t, e, lp, *_, df = store["GSE14814"]
        arm = df["trial_arm_chemo"].to_numpy(float)
        z = (lp["M2"] - lp["M2"].mean()) / lp["M2"].std()
        d = pd.DataFrame({"T": t, "E": e, "chemo": arm, "risk": z, "chemo_x_risk": arm * z})
        fit_i = CoxPHFitter().fit(d, "T", "E")
        s = fit_i.summary
        jbr["interaction"] = {"HR": float(s.loc["chemo_x_risk", "exp(coef)"]), "p": float(s.loc["chemo_x_risk", "p"])}
        for a, lab in [(0, "observation"), (1, "chemotherapy")]:
            m = arm == a
            sm = CoxPHFitter().fit(d.loc[m, ["T", "E", "risk"]], "T", "E").summary.loc["risk"]
            jbr[lab] = {"n": int(m.sum()), "deaths": int(e[m].sum()), "HR_per_SD": float(sm["exp(coef)"]),
                        "ci95": [float(sm["exp(coef) lower 95%"]), float(sm["exp(coef) upper 95%"])], "p": float(sm["p"])}
        hi = z > np.median(z)
        for grp, lab in [(hi, "high_risk"), (~hi, "low_risk")]:
            sm = CoxPHFitter().fit(d.loc[grp, ["T", "E", "chemo"]], "T", "E").summary.loc["chemo"]
            jbr[f"chemo_effect_{lab}"] = {"n": int(grp.sum()), "HR": float(sm["exp(coef)"]),
                                          "ci95": [float(sm["exp(coef) lower 95%"]), float(sm["exp(coef) upper 95%"])], "p": float(sm["p"])}

    rule1 = pooled["M2-M1"]["ci95"][0] > 0
    rule2 = pooled["M4-M2"]["ci95"][0] > 0
    rule3 = pooled["M3-M2"]["ci95"][0] > -0.01
    decision = {"genes_add_to_stage": rule1, "combined_replaces_genes": rule2, "modules_noninferior_to_genes": rule3}
    json.dump({"per_cohort": rows, "pooled": pooled, "sensitivity": sens, "jbr10": jbr, "decision": decision},
              open(OUT / "summary.json", "w"), indent=2, default=float)

    print("\n=== PER COHORT (Harrell C; difference vs clinical [95% bootstrap CI]) ===")
    for r in rows:
        tag = "" if r["primary"] else "  (secondary)"
        print(f"  {r['cohort']:10s} n={r['n']:4d} d={r['deaths']:3d} genes {r['genes_present']}/869 | clin {r['C_M1']:.3f} | "
              f"genes {r['d_M2_M1']:+.3f} [{r['ci_M2_M1'][0]:+.3f},{r['ci_M2_M1'][1]:+.3f}] | "
              f"modules {r['d_M3_M1']:+.3f} [{r['ci_M3_M1'][0]:+.3f},{r['ci_M3_M1'][1]:+.3f}] | "
              f"combined {r['d_M4_M1']:+.3f} [{r['ci_M4_M1'][0]:+.3f},{r['ci_M4_M1'][1]:+.3f}]{tag}")
    print(f"\n=== POOLED over {len(P)} primary cohorts (random effects) ===")
    for k, v in pooled.items():
        if k.startswith("HR"):
            print(f"  {k:22s} HR {v['pooled']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]  I2 {v['I2']:.0f}%")
        else:
            print(f"  {k:22s} {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  I2 {v['I2']:.0f}%  k={v['k']}")
    if sens:
        print("\n=== SENSITIVITY ===")
        for k, v in sens.items():
            print(f"  {k}: n={v['n']} | " + " ".join(f"{m} {v['C_' + m]:.3f}" for m in ("M1", "M2", "M3", "M4")))
    if jbr:
        print("\n=== JBR.10 TRIAL (GSE14814, exploratory) ===")
        for k in ("observation", "chemotherapy"):
            v = jbr[k]
            print(f"  {k:13s} n={v['n']} deaths={v['deaths']}: HR per SD of risk {v['HR_per_SD']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] p={v['p']:.3g}")
        for k in ("chemo_effect_high_risk", "chemo_effect_low_risk"):
            v = jbr[k]
            print(f"  {k:24s} n={v['n']}: HR chemo vs observation {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] p={v['p']:.3g}")
        print(f"  risk x chemotherapy interaction: HR {jbr['interaction']['HR']:.2f}, p={jbr['interaction']['p']:.3g}")
    print(f"\n=== DECISIONS (pre-specified) === genes add to stage: {rule1} | combined replaces genes: {rule2} | "
          f"modules non-inferior to genes: {rule3}")
    print(f"Saved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
