"""
Does the frozen RNA module score add prognostic information beyond driver mutations and smoking?
Plan written before running (31 Oct 2026; outputs/molecular_adjust/analysis_plan.json). Nothing is refitted in the
score: it is the module part of the frozen Part A model M3, computed exactly as in validation (module scores
standardised within cohort, weighted by the frozen coefficients), then standardised (per SD).

Cohorts (stage I-III adenocarcinoma, as in Part A) and covariates:
  TCGA-LUAD  RNA: GDC log2 TPM | mutations: cBioPortal luad_tcga_pan_can_atlas_2018 MAF | smoking: GDC exposures
  CPTAC-LUAD RNA: GDC log2 TPM | mutations: cBioPortal luad_cptac_2020 MAF | smoking: GDC exposures
  OncoSG     RNA: z-scores     | mutations: OncoSG MAF (cBioPortal)        | smoking: clinical file
  CAS        RNA: log2 FPKM    | EGFR/KRAS/TP53 status and smoking from the clinical file
  GSE81089   RNA: log2 FPKM    | no mutation data; smoking only (1 current, 2 former, 3 never)
  Mutation = any non-silent variant (missense, nonsense, frameshift, in-frame indel, splice site, start/stop loss);
  patients absent from a MAF are treated as not profiled (missing).
Per cohort, complete cases only, same patients in both models (Cox, ridge 0.01 for stability):
  (a) OS ~ age + sex + stage II + stage III + RNA score
  (b) OS ~ age + sex + stage II + stage III + EGFR + KRAS + TP53 + ever-smoker + RNA score
  HR per SD of the RNA score in (a) and (b); likelihood-ratio test for the RNA score in (b); HRs of the covariates.
Pooled: DerSimonian-Laird over cohorts of the log HR in (a) and in (b). Interpretation fixed in advance: the score is
  independent of these factors if the pooled HR in (b) has a 95% CI above 1.
Run on the LOGIN node (downloads cBioPortal tarballs and queries the GDC API):  python models/paper2/molecular_adjust.py
"""
import json
import re
import sys
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rank1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc                                               # noqa: E402
import extra_cohorts as xc                                            # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("outputs/molecular_adjust")
OUT.mkdir(parents=True, exist_ok=True)
plan = OUT / "analysis_plan.json"
if not plan.exists():
    plan.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "design": __doc__.split("Run on")[0].strip()}, indent=2))
D = Path("data/extra_rnaseq")
UA = {"User-Agent": "Mozilla/5.0 (research download)"}
NONSILENT = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
             "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
GENES = ["EGFR", "KRAS", "TP53"]

# ------------------------------------------------------------------ frozen score (same definitions as validation)
FZ = json.load(open("outputs/multicohort/frozen_models.json"))
B3 = np.array(FZ["coefficients"]["M3"])[4:]
MODULES = FZ["modules"]
PRIMARY = ["GSE72094", "GSE31210", "GSE41271", "GSE13213", "GSE37745", "GSE26939", "GSE30219", "GSE14814"]
COMMON = set(pd.read_csv("data/full_matrices/gse68465_genes_full.csv.gz", nrows=0).columns)
for g in PRIMARY:
    COMMON &= set(pd.read_csv(f"data/cohorts/{g}_genes.csv.gz", nrows=0).columns)
COMMON = sorted(COMMON - {"sample_id"})


def rna_score(F):
    base = F.reindex(columns=COMMON).astype(float).mean(axis=1)
    M = pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in MODULES.items()})
    s = rc.within_cohort_z(M) @ B3
    return (s - s.mean()) / s.std()


# ------------------------------------------------------------------ downloads
def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=900) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    return dest


def maf_from_tarball(sid):
    d = D / sid
    d.mkdir(parents=True, exist_ok=True)
    out = d / "data_mutations.txt"
    if not out.exists():
        tgz = fetch(f"https://datahub.assets.cbioportal.org/{sid}.tar.gz", d / f"{sid}.tar.gz")
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                n = Path(m.name).name
                if m.isfile() and (n.startswith("data_mutations") and n.endswith(".txt") or n.startswith("data_clinical")):
                    tgt = d / ("data_mutations.txt" if n.startswith("data_mutations") else n)
                    if not tgt.exists():
                        with tf.extractfile(m) as src, open(tgt, "wb") as dst:
                            dst.write(src.read())
    return out


def mutation_table(maf, id_fn):
    """patient -> {EGFR, KRAS, TP53} 0/1 for every patient present in the MAF."""
    m = pd.read_csv(maf, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)
    m["pid"] = m["Tumor_Sample_Barcode"].astype(str).map(id_fn)
    prof = m["pid"].dropna().unique()
    hit = m[m["Hugo_Symbol"].isin(GENES) & m["Variant_Classification"].isin(NONSILENT)]
    T = pd.DataFrame(0, index=prof, columns=GENES)
    for g in GENES:
        T.loc[hit.loc[hit["Hugo_Symbol"] == g, "pid"].dropna().unique(), g] = 1
    return T


def gdc_smoking(project):
    f = {"op": "in", "content": {"field": "project.project_id", "value": [project]}}
    url = ("https://api.gdc.cancer.gov/cases?size=5000&format=json&fields=submitter_id,exposures.tobacco_smoking_status,"
           "exposures.pack_years_smoked&filters=" + urllib.request.quote(json.dumps(f)))
    hits = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read())["data"]["hits"]
    rows = {}
    for h in hits:
        st = [x.get("tobacco_smoking_status") for x in h.get("exposures", []) or [] if x.get("tobacco_smoking_status")]
        st = str(st[0]) if st else ""
        if re.search(r"lifelong non|never", st, re.I):
            rows[h["submitter_id"]] = 0.0
        elif re.search(r"smoker|reformed|current|former", st, re.I):
            rows[h["submitter_id"]] = 1.0
    return pd.Series(rows, name="ever_smoker")


# ------------------------------------------------------------------ cohort assembly -> df: time, event, age, female, stage, EGFR, KRAS, TP53, ever_smoker, score
def gdc_cohort(name, project, sid, id_fn):
    c = pd.read_csv(f"outputs/feasibility_multimodal/{name}_cases.csv")
    c = c[c["survival_ok"].astype(bool)].copy()
    rna = pd.read_csv(f"data/rna_gdc/{name}_log2tpm.csv.gz", index_col=0)
    c = c[c["patient"].isin(rna.index)]
    df = pd.DataFrame({"patient": c["patient"].to_numpy(), "time": pd.to_numeric(c["time_days"], errors="coerce").to_numpy() / 30.4375,
                       "event": c["dead"].astype(int).to_numpy(), "age": pd.to_numeric(c["age_days"], errors="coerce").to_numpy() / 365.25,
                       "female": c["sex"].astype(str).str.lower().eq("female").astype(float).to_numpy(),
                       "stage": pd.to_numeric(c["stage"], errors="coerce").to_numpy()})
    df = df[df["time"].gt(0) & df["stage"].isin([1, 2, 3])].reset_index(drop=True)
    df["score"] = rna_score(rna.loc[df["patient"]].reset_index(drop=True))
    mut = mutation_table(maf_from_tarball(sid), id_fn)
    df = df.join(mut, on="patient")
    try:
        df = df.join(gdc_smoking(project), on="patient")
    except Exception as ex:
        print(f"  {name}: GDC smoking query failed ({ex!r}); smoking left missing")
        df["ever_smoker"] = np.nan
    return df


def extra_cohort(name):
    df, F = xc.load(name)
    df = df.copy()
    df["score"] = rna_score(F)
    if name == "CAS":
        for g in GENES:
            df[g] = df[f"{g.lower()}_mut"].astype(str).str.lower().map({"yes": 1.0, "no": 0.0})
        df["ever_smoker"] = df["smoking_status"].astype(str).str.lower().map({"smoker": 1.0, "non-smoker": 0.0})
    elif name == "OncoSG":
        sam = pd.read_csv(D / "luad_oncosg_2020/data_clinical_sample.txt", sep="\t", comment="#")
        s2p = dict(zip(sam["SAMPLE_ID"].astype(str), sam["PATIENT_ID"].astype(str)))
        pat = pd.read_csv(D / "luad_oncosg_2020/data_clinical_patient.txt", sep="\t", comment="#")
        mut = mutation_table(maf_from_tarball("luad_oncosg_2020"), lambda b: s2p.get(b))
        df["patient"] = df["sample"].astype(str).map(s2p)
        df = df.join(mut, on="patient")
        smk = dict(zip(pat["PATIENT_ID"].astype(str), pat["SMOKING_STATUS"].astype(str).str.lower().map({"yes": 1.0, "no": 0.0})))
        df["ever_smoker"] = df["patient"].map(smk)
    elif name == "GSE81089":
        c = pd.read_csv(D / "GSE81089/GSE81089_clinical_raw.csv", index_col=0, dtype=str)
        df["ever_smoker"] = df["sample"].map(c["smoking"].str.strip().map({"1": 1.0, "2": 1.0, "3": 0.0}))
        for g in GENES:
            df[g] = np.nan
    return df


COH = {
    "TCGA-LUAD": lambda: gdc_cohort("TCGA-LUAD", "TCGA-LUAD", "luad_tcga_pan_can_atlas_2018", lambda b: str(b)[:12]),
    "CPTAC-LUAD": lambda: gdc_cohort("CPTAC-LUAD", "CPTAC-3", "luad_cptac_2020",
                                     lambda b: (re.search(r"C3[LN]-\d{5}", str(b)) or [None])[0]),
    "OncoSG": lambda: extra_cohort("OncoSG"),
    "CAS": lambda: extra_cohort("CAS"),
    "GSE81089": lambda: extra_cohort("GSE81089"),
}


# ------------------------------------------------------------------ models
FITLOG = []


def cox(d, cols):
    """Cox fit made robust: plain floats, small Newton steps first, then a slightly larger ridge if needed."""
    X = d[["time", "event", *cols]].astype(float)
    bad = {c: int((~np.isfinite(X[c])).sum()) for c in X.columns if (~np.isfinite(X[c])).any()}
    if bad:
        raise ValueError(f"non-finite values in {bad}")
    for pen, step in ((0.01, 0.95), (0.01, 0.25), (0.1, 0.25)):
        try:
            f = CoxPHFitter(penalizer=pen).fit(X, "time", "event", fit_options={"step_size": step, "max_steps": 500})
            FITLOG.append((tuple(cols), pen, step))
            return f
        except Exception as ex:
            last = ex
    raise last


def dl_pool(y, se):
    y, se = np.asarray(y, float), np.asarray(se, float)
    w = 1 / se ** 2
    fixed = np.sum(w * y) / np.sum(w)
    Q, k = float(np.sum(w * (y - fixed) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    return {"HR": float(np.exp(est)), "ci95": [float(np.exp(est - 1.96 * s)), float(np.exp(est + 1.96 * s))],
            "p": float(chi2.sf((est / s) ** 2, 1)), "I2": float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, "k": k}


rows = []
for name, loader in COH.items():
    print(f"\n=== {name} ===", flush=True)
    try:
        df = loader()
    except Exception as ex:
        print(f"  skipped: {ex!r}")
        continue
    df["stage2"], df["stage3"] = (df["stage"] == 2).astype(float), (df["stage"] == 3).astype(float)
    df["age"] = df["age"].fillna(df["age"].median())
    df["age10"] = df["age"] / 10
    mol = [g for g in GENES if df[g].notna().any()] + (["ever_smoker"] if df["ever_smoker"].notna().any() else [])
    base = ["age10", "female", "stage2", "stage3"]
    d = df.dropna(subset=["time", "event", "score", *mol]).reset_index(drop=True)
    mol = [c for c in mol if d[c].nunique() > 1]
    print(f"  {len(df)} stage I-III patients with RNA; complete for {mol}: {len(d)} ({int(d['event'].sum())} deaths)")
    for c in mol:
        print(f"    {c}: {int(d[c].sum())} of {len(d)} ({d[c].mean():.0%})")
    try:
        fa, fb = cox(d, base + ["score"]), cox(d, base + mol + ["score"])
        f0 = cox(d, base + mol)
    except Exception as ex:
        print(f"  model fitting failed ({ex!r}); column summary:")
        print(d[["time", "event", *base, *mol, "score"]].astype(float).describe().T[["count", "mean", "std", "min", "max"]].to_string())
        continue
    used = {x[1:] for x in FITLOG[-3:]}
    if used != {(0.01, 0.95)}:
        print(f"  note: fitted with (ridge, step) settings {sorted(used)}")
    lr = 2 * (fb.log_likelihood_ - f0.log_likelihood_)
    r = {"cohort": name, "n": len(d), "deaths": int(d["event"].sum()), "covariates": mol,
         **{f"prev_{c}": float(d[c].mean()) for c in mol}}
    for lab, f in (("a_clinical", fa), ("b_clinical_molecular", fb)):
        s = f.summary.loc["score"]
        r[f"logHR_{lab}"], r[f"se_{lab}"] = float(s["coef"]), float(s["se(coef)"])
        r[f"HR_{lab}"], r[f"ci_{lab}"] = float(s["exp(coef)"]), [float(s["exp(coef) lower 95%"]), float(s["exp(coef) upper 95%"])]
    r["LRT_p_score_in_b"] = float(chi2.sf(lr, 1))
    r["covariate_HRs_b"] = {c: [float(fb.summary.loc[c, "exp(coef)"]), float(fb.summary.loc[c, "exp(coef) lower 95%"]),
                                float(fb.summary.loc[c, "exp(coef) upper 95%"])] for c in mol}
    rows.append(r)
    print(f"  RNA score HR per SD: clinical-adjusted {r['HR_a_clinical']:.2f} [{r['ci_a_clinical'][0]:.2f}, {r['ci_a_clinical'][1]:.2f}] | "
          f"+ mutations/smoking {r['HR_b_clinical_molecular']:.2f} [{r['ci_b_clinical_molecular'][0]:.2f}, {r['ci_b_clinical_molecular'][1]:.2f}], "
          f"LRT p {r['LRT_p_score_in_b']:.3g}")
    print("  covariate HRs in model (b): " + ", ".join(f"{c} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for c, v in r["covariate_HRs_b"].items()))

R = pd.DataFrame(rows)
pooled = {}
if len(R):
    pooled["a_clinical"] = dl_pool(R["logHR_a_clinical"], R["se_a_clinical"])
    pooled["b_clinical_molecular"] = dl_pool(R["logHR_b_clinical_molecular"], R["se_b_clinical_molecular"])
    mut_rows = R[R["covariates"].map(lambda c: any(g in c for g in GENES))]
    if len(mut_rows):
        pooled["b_cohorts_with_mutations"] = dl_pool(mut_rows["logHR_b_clinical_molecular"], mut_rows["se_b_clinical_molecular"])
    print("\n=== POOLED HR per SD of the RNA score (DerSimonian-Laird) ===")
    for k, v in pooled.items():
        print(f"  {k:28s} HR {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}], p {v['p']:.3g}, I2 {v['I2']:.0f}% (k={v['k']})")
    verdict = "INDEPENDENT of mutations and smoking" if pooled["b_clinical_molecular"]["ci95"][0] > 1 else "NOT shown to be independent"
    print(f"\n  pre-specified interpretation: RNA score {verdict}")
    pooled["verdict"] = verdict
json.dump({"per_cohort": rows, "pooled": pooled}, open(OUT / "summary.json", "w"), indent=2, default=float)
print(f"\nsaved {OUT / 'summary.json'}")
