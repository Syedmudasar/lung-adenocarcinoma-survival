"""
Additional external validation of the FROZEN Part A models in three new RNA-seq cohorts (plan written before running,
30 Oct 2026; outputs/extra_rnaseq/analysis_plan.json). Nothing is refitted.

Cohorts (resected lung adenocarcinoma, stage I-III; stage IV excluded as in Part A):
  GSE81089  Uppsala, Sweden (GEO): histology code 2 (adenocarcinoma; confirmed by NKX2-1/NAPSA/SFTPB vs KRT5/TP63),
            pTNM codes 1-2 = I, 3-4 = II, 5-6 = III, 7 = IV; time = vital date - surgery date; log2(FPKM + 1)
  OncoSG    Singapore (cBioPortal luad_oncosg_2020): RNA-seq available only as per-gene z-scores (reference: all samples)
  CAS       China (cBioPortal luad_cas_2020): log2(FPKM + 1); overall survival and disease-free survival
Models: frozen M1 (clinical: age, sex, stage II, stage III), M2 (+ 869 genes), M3 (+ modules), M4 (combined), exactly as
  in the eight microarray cohorts: genes and module scores standardised within each cohort, missing genes = 0.
Primary: C(M3) - C(M1) and C(M2) - C(M1) per cohort (paired bootstrap, 1,000), pooled over the three new cohorts and
  over all eleven external cohorts (8 microarray + 3 RNA-seq; DerSimonian-Laird).
Stage I: high risk = module part of M3 above the frozen GSE68465 cutpoint (outputs/stage1_utility); HR high vs low per
  cohort, 3- and 5-year survival, pooled HR over the new cohorts and over all eleven.
Secondary: disease-free survival in CAS (C differences); HR per SD of the module part adjusted for the clinical score.
Usage (from HCAF_Project):  python models/paper2/validate_extra_rnaseq.py
"""
import json
import re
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

warnings.simplefilter("ignore")
OUT = Path("outputs/extra_rnaseq")
OUT.mkdir(parents=True, exist_ok=True)
plan = OUT / "analysis_plan.json"
if not plan.exists():                                                 # never overwrite the dated plan
    plan.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "design": __doc__.split("Usage")[0].strip()}, indent=2))
D = Path("data/extra_rnaseq")
DPM = 30.4375
N_BOOT = 1000

# ------------------------------------------------------------------ frozen Part A objects
FZ = json.load(open("outputs/multicohort/frozen_models.json"))
B = {k: np.array(v) for k, v in FZ["coefficients"].items()}
MODULES = FZ["modules"]
CUT = json.load(open("outputs/stage1_utility/summary.json"))["A_stageI_groups"]["cutpoint"]
G869 = pd.read_csv("outputs/rank1_results/frozen_model/coefficients.csv")["feature"].tolist()[rc.NCLIN:]
PRIMARY = ["GSE72094", "GSE31210", "GSE41271", "GSE13213", "GSE37745", "GSE26939", "GSE30219", "GSE14814"]
COMMON = set(pd.read_csv("data/full_matrices/gse68465_genes_full.csv.gz", nrows=0).columns)
for g in PRIMARY:
    COMMON &= set(pd.read_csv(f"data/cohorts/{g}_genes.csv.gz", nrows=0).columns)
COMMON = sorted(COMMON - {"sample_id"})
GSE, _, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
AGE_MED = float(GSE["age"].median())
AGE_MU = float(GSE["age"].fillna(AGE_MED).mean())
AGE_SD = float(GSE["age"].fillna(AGE_MED).std(ddof=0))
NC = 4


def clin_X(df):
    a = (df["age"].fillna(AGE_MED) - AGE_MU) / AGE_SD
    return np.column_stack([a, df["female"], df["stage"] == 2, df["stage"] == 3]).astype(float)


def module_scores(F):
    base = F.reindex(columns=COMMON).astype(float).mean(axis=1)
    return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in MODULES.items()})


def design(kind, C, M, G):
    return {"M1": C, "M2": np.hstack([C, G]), "M3": np.hstack([C, M]), "M4": np.hstack([C, M, G])}[kind]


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
    Q, k = float(np.sum(w * (y - fixed) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    return {"pooled": est, "ci95": [est - 1.96 * s, est + 1.96 * s], "I2": float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, "k": k}


def km_at(t, e, h):
    return float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0]) if len(t) and t.max() >= h else float("nan")


def stage_roman(s):
    m = re.match(r"^\s*(IV|III|II|I)", str(s).upper().replace("STAGE", "").strip())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


# ------------------------------------------------------------------ cohort loaders -> df (time, event, age, female, stage), F
def gse81089():
    c = pd.read_csv(D / "GSE81089/GSE81089_clinical_raw.csv", index_col=0, dtype=str)
    X = pd.read_csv(D / "GSE81089/GSE81089_log2fpkm_symbol.csv.gz", index_col=0)
    c = c.loc[[s for s in X.columns if s in c.index]]
    c = c[c["histology"].str.strip() == "2"]
    t = (pd.to_datetime(c["vital date"], errors="coerce") - pd.to_datetime(c["surgery date"], errors="coerce")).dt.days / DPM
    st = pd.to_numeric(c["stage tnm"], errors="coerce").map({1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4})
    df = pd.DataFrame({"sample": c.index, "time": t.to_numpy(), "event": pd.to_numeric(c["dead"], errors="coerce").to_numpy(),
                       "age": pd.to_numeric(c["age"], errors="coerce").to_numpy(),
                       "female": c["gender"].str.lower().eq("female").astype(float).to_numpy(), "stage": st.to_numpy()})
    return df, X.T


def cbio(sid, expr, log):
    d = D / sid
    pat = pd.read_csv(d / "data_clinical_patient.txt", sep="\t", comment="#")
    sam = pd.read_csv(d / "data_clinical_sample.txt", sep="\t", comment="#")
    E = pd.read_csv(d / expr, sep="\t")
    E = E.drop(columns=[c for c in ("Entrez_Gene_Id",) if c in E]).dropna(subset=["Hugo_Symbol"])
    E = E.groupby("Hugo_Symbol").mean(numeric_only=True)
    if log:
        E = np.log2(E.clip(lower=0) + 1)
    sam = sam[sam["SAMPLE_ID"].isin(E.columns)].drop_duplicates("PATIENT_ID")
    m = sam.merge(pat, on="PATIENT_ID", how="left", suffixes=("", "_p"))
    stage_col = "STAGE" if "STAGE" in m and m["STAGE"].notna().any() else "TUMOR_STAGE"
    df = pd.DataFrame({"sample": m["SAMPLE_ID"], "time": pd.to_numeric(m["OS_MONTHS"], errors="coerce"),
                       "event": m["OS_STATUS"].astype(str).str.startswith("1").astype(float).where(m["OS_STATUS"].notna()),
                       "age": pd.to_numeric(m["AGE"], errors="coerce"),
                       "female": m["SEX"].astype(str).str.lower().eq("female").astype(float),
                       "stage": m[stage_col].map(stage_roman)})
    if "DFS_MONTHS" in m:
        df["dfs_time"] = pd.to_numeric(m["DFS_MONTHS"], errors="coerce")
        df["dfs_event"] = m["DFS_STATUS"].astype(str).str.startswith("1").astype(float).where(m["DFS_STATUS"].notna())
    return df, E.T


COHORTS = {"GSE81089": gse81089,
           "OncoSG": lambda: cbio("luad_oncosg_2020", "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt", log=False),
           "CAS": lambda: cbio("luad_cas_2020", "data_mrna_seq_fpkm.txt", log=True)}

# ------------------------------------------------------------------ apply frozen models
rows, s1rows, store = [], [], {}
print(f"frozen Part A models | modules {', '.join(f'{m} {len(g)}' for m, g in MODULES.items())} | common genes {len(COMMON)} | "
      f"stage I cutpoint {CUT:.4f}\n")
for name, loader in COHORTS.items():
    df, F = loader()
    F = F.apply(pd.to_numeric, errors="coerce")
    nonfinite = int(np.isinf(F.to_numpy(float)).sum())
    F = F.replace([np.inf, -np.inf], np.nan)
    n0 = len(df)
    keep = df["time"].gt(0) & df["event"].notna() & df["stage"].isin([1, 2, 3])
    df, F = df[keep].reset_index(drop=True), F.loc[df.loc[keep, "sample"]].reset_index(drop=True)
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
    C = clin_X(df)
    G = rc.within_cohort_z(F.reindex(columns=G869))
    Mraw = module_scores(F)
    M = rc.within_cohort_z(Mraw)
    lp = {k: design(k, C, M, G) @ B[k] for k in B}
    mod_part = M @ B["M3"][NC:]
    cover = {m: f"{int(F.reindex(columns=g).notna().any().sum())}/{len(g)}" for m, g in MODULES.items()}
    r = {"cohort": name, "n_eligible": n0, "n": len(t), "deaths": int(e.sum()), "stage_counts": df["stage"].value_counts().sort_index().to_dict(),
         "genes869_present": int(F.reindex(columns=G869).notna().any().sum()), "module_cover": cover,
         "median_followup_months": float(KaplanMeierFitter().fit(t, 1 - e).median_survival_time_)}
    for k in B:
        r[f"C_{k}"] = rc.harrell(t, e, lp[k])
    for a, b in [("M1", "M2"), ("M1", "M3"), ("M1", "M4")]:
        se, ci = boot_diff(t, e, lp[a], lp[b])
        r[f"d_{b}_{a}"], r[f"se_{b}_{a}"], r[f"ci_{b}_{a}"] = r[f"C_{b}"] - r[f"C_{a}"], se, ci
    try:
        h = rc.lrt_added(t, e, lp["M1"], mod_part)
        r["HR_per_SD_modules_adj"], r["HR_ci95"], r["LRT_p"] = h["gene_HR_per_SD"], h["gene_HR_ci95"], h["lrt_p"]
    except Exception as ex:
        print(f"  ({name}: adjusted HR not estimable: {ex!r})")
        r["HR_per_SD_modules_adj"], r["HR_ci95"], r["LRT_p"] = float("nan"), [float("nan")] * 2, float("nan")
    r["nonfinite_values_set_missing"] = nonfinite
    # stage I risk groups
    s1 = (df["stage"] == 1).to_numpy()
    hi = mod_part[s1] > CUT
    ts, es = t[s1], e[s1]
    s = {"cohort": name, "n_stageI": int(s1.sum()), "deaths": int(es.sum()), "n_high": int(hi.sum()),
         "OS3y_low": km_at(ts[~hi], es[~hi], 36.0), "OS3y_high": km_at(ts[hi], es[hi], 36.0),
         "OS5y_low": km_at(ts[~hi], es[~hi], 60.0), "OS5y_high": km_at(ts[hi], es[hi], 60.0)}
    if hi.sum() >= 5 and (~hi).sum() >= 5 and es.sum() >= 5:
        cs = CoxPHFitter().fit(pd.DataFrame({"T": ts, "E": es, "high": hi.astype(int)}), "T", "E").summary.loc["high"]
        s.update({"logHR": float(cs["coef"]), "se": float(cs["se(coef)"]), "HR": float(cs["exp(coef)"]),
                  "ci95": [float(cs["exp(coef) lower 95%"]), float(cs["exp(coef) upper 95%"])], "p": float(cs["p"])})
    # disease-free survival (CAS)
    if "dfs_time" in df and df["dfs_event"].notna().any():
        okd = df["dfs_time"].gt(0) & df["dfs_event"].notna()
        td, ed = df.loc[okd, "dfs_time"].to_numpy(float), df.loc[okd, "dfs_event"].to_numpy(int)
        r["DFS"] = {"n": int(okd.sum()), "events": int(ed.sum()),
                    **{f"C_{k}": rc.harrell(td, ed, lp[k][okd.to_numpy()]) for k in ("M1", "M2", "M3")}}
        for b in ("M2", "M3"):
            se, ci = boot_diff(td, ed, lp["M1"][okd.to_numpy()], lp[b][okd.to_numpy()])
            r["DFS"][f"d_{b}_M1"], r["DFS"][f"ci_{b}_M1"] = r["DFS"][f"C_{b}"] - r["DFS"]["C_M1"], ci
    rows.append(r)
    s1rows.append(s)
    print(f"{name:9s} n={r['n']} (of {n0}), deaths {r['deaths']}, stages {r['stage_counts']}, median follow-up "
          f"{r['median_followup_months']:.0f} m | non-finite values set missing {nonfinite} | 869 genes present {r['genes869_present']} | modules {cover}")
    print(f"          C: clinical {r['C_M1']:.3f}  genes {r['C_M2']:.3f}  modules {r['C_M3']:.3f}  combined {r['C_M4']:.3f}")
    print(f"          modules - clinical {r['d_M3_M1']:+.3f} [{r['ci_M3_M1'][0]:+.3f}, {r['ci_M3_M1'][1]:+.3f}] | "
          f"genes - clinical {r['d_M2_M1']:+.3f} [{r['ci_M2_M1'][0]:+.3f}, {r['ci_M2_M1'][1]:+.3f}] | "
          f"module part HR/SD (adjusted) {r['HR_per_SD_modules_adj']:.2f} [{r['HR_ci95'][0]:.2f}, {r['HR_ci95'][1]:.2f}]")
    if "HR" in s:
        print(f"          stage I: {s['n_high']}/{s['n_stageI']} high risk | 3-y OS {s['OS3y_high']:.0%} vs {s['OS3y_low']:.0%} | "
              f"HR {s['HR']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}], p {s['p']:.3g}")
    if "DFS" in r:
        v = r["DFS"]
        print(f"          disease-free survival (n={v['n']}, events {v['events']}): C clinical {v['C_M1']:.3f}, modules {v['C_M3']:.3f} "
              f"(diff {v['d_M3_M1']:+.3f} [{v['ci_M3_M1'][0]:+.3f}, {v['ci_M3_M1'][1]:+.3f}]), genes {v['C_M2']:.3f}")
    print()

# ------------------------------------------------------------------ pooling: new cohorts, and all eleven external cohorts
R = pd.DataFrame(rows)
old = pd.read_csv("outputs/multicohort/per_cohort.csv")
old = old[old["primary"]]
old_s1 = pd.DataFrame(json.load(open("outputs/stage1_utility/summary.json"))["A_stageI_groups"]["per_cohort"]).dropna(subset=["logHR"])
S1 = pd.DataFrame(s1rows)
pooled = {}
for lab, (b, a) in {"modules - clinical": ("M3", "M1"), "genes - clinical": ("M2", "M1")}.items():
    pooled[f"{lab} | 3 new RNA-seq"] = dl_pool(R[f"d_{b}_{a}"], R[f"se_{b}_{a}"])
    pooled[f"{lab} | all 11 external"] = dl_pool(pd.concat([old[f"d_{b}_{a}"], R[f"d_{b}_{a}"]]), pd.concat([old[f"se_{b}_{a}"], R[f"se_{b}_{a}"]]))
q = S1.dropna(subset=["logHR"]) if "logHR" in S1 else S1.iloc[0:0]
if len(q):
    for lab, y, se in (("stage I HR | 3 new RNA-seq", q["logHR"], q["se"]),
                       ("stage I HR | all 11 external", pd.concat([old_s1["logHR"], q["logHR"]]), pd.concat([old_s1["se"], q["se"]]))):
        p = dl_pool(y, se)
        pooled[lab] = {"HR": float(np.exp(p["pooled"])), "ci95": [float(np.exp(x)) for x in p["ci95"]], "I2": p["I2"], "k": p["k"]}
print("=== POOLED (DerSimonian-Laird) ===")
for k, v in pooled.items():
    if "HR" in v:
        print(f"  {k:42s} HR {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]  I2 {v['I2']:.0f}%  (k={v['k']})")
    else:
        print(f"  {k:42s} {v['pooled']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  I2 {v['I2']:.0f}%  (k={v['k']})")
json.dump({"per_cohort": rows, "stageI": s1rows, "pooled": pooled, "cutpoint": CUT}, open(OUT / "summary.json", "w"), indent=2, default=float)
print(f"\nsaved {OUT / 'summary.json'} (plan: {plan})")
