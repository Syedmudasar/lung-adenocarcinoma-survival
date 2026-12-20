"""
Baseline characteristics of every analysed cohort (for the Datasets section / Table 1). Descriptive only: no model,
no outcome-based selection. Patients are exactly those analysed (same loaders as the analyses).
Per cohort: patients, deaths, median follow-up (reverse Kaplan-Meier), age median [IQR], female %, stage I/II/III(/IV) %,
ever-smoker % and EGFR-mutant % where the cohort reports them.
Usage (from HCAF_Project, login node is fine):  python models/paper2/cohort_characteristics.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rank1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc                                               # noqa: E402
from harmonize_cohorts import tn_to_group                             # noqa: E402
import subgroup_analysis as sg                                        # noqa: E402  (loaders only; its analysis is not run)

OUT = Path("outputs/datasets")
OUT.mkdir(parents=True, exist_ok=True)
INFO = {"GSE68465": ("USA (multicentre)", "Affymetrix U133A", "Development"),
        "GSE72094": ("USA", "Affymetrix custom", "Primary validation"), "GSE31210": ("Japan", "Affymetrix U133 Plus 2.0", "Primary validation"),
        "GSE41271": ("USA", "Illumina WG-6 v3", "Primary validation"), "GSE13213": ("Japan", "Agilent 4x44K", "Primary validation"),
        "GSE37745": ("Sweden", "Affymetrix U133 Plus 2.0", "Primary validation"), "GSE26939": ("USA", "Agilent custom", "Primary validation"),
        "GSE30219": ("France", "Affymetrix U133 Plus 2.0", "Primary validation"), "GSE14814": ("Canada (JBR.10)", "Affymetrix U133A", "Primary validation"),
        "GSE81089": ("Sweden", "RNA-seq (FPKM)", "RNA-seq validation"), "OncoSG": ("Singapore", "RNA-seq (z-scores)", "RNA-seq validation"),
        "CAS": ("China", "RNA-seq (FPKM)", "RNA-seq validation"),
        "TCGA-LUAD": ("USA (multicentre)", "RNA-seq + H&E slides", "Part B development"),
        "CPTAC-LUAD": ("International (multicentre)", "RNA-seq + H&E slides", "Part B external test")}


def describe(name, df):
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
    fu = float(KaplanMeierFitter().fit(t, 1 - e).median_survival_time_)
    age = pd.to_numeric(df["age"], errors="coerce")
    st = pd.to_numeric(df["stage"], errors="coerce")
    r = {"cohort": name, "region": INFO[name][0], "platform": INFO[name][1], "role": INFO[name][2],
         "patients": int(len(df)), "deaths": int(e.sum()), "median_followup_months": round(fu, 1),
         "age_median": round(float(age.median()), 0), "age_q1": round(float(age.quantile(.25)), 0), "age_q3": round(float(age.quantile(.75)), 0),
         "age_missing": int(age.isna().sum()), "female_pct": round(100 * float(df["female"].mean()), 0)}
    for s in (1, 2, 3, 4):
        r[f"stage_{s}_pct"] = round(100 * float((st == s).mean()), 0)
    for col, lab in (("ever_smoker", "ever_smoker_pct"), ("egfr_mut", "egfr_mutant_pct")):
        if col in df and pd.to_numeric(df[col], errors="coerce").notna().any():
            v = pd.to_numeric(df[col], errors="coerce").dropna()
            r[lab] = round(100 * float(v.mean()), 0)
            r[lab.replace("_pct", "_known")] = int(len(v))
    return r


rows = []
# development cohort
G, _, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
G["stage"] = [tn_to_group(t, n) for t, n in zip(G["pT"], G["pN"])]
rows.append(describe("GSE68465", G))
# eleven external cohorts (same loaders and eligibility as the validation and subgroup analyses)
log = []
for name, (df, F, plat) in sg.load_all(log).items():
    rows.append(describe(name, df))
# Part B cohorts: the analysed patients (diagnostic slide features, RNA and survival)
sys.argv = [sys.argv[0], "develop", "phikon"]
import partb_models as p                                              # noqa: E402
for name, coll in (("TCGA-LUAD", "tcga_luad"), ("CPTAC-LUAD", "cptac_luad")):
    try:
        c, _, _, flow = p.cohort(name, coll)
        rows.append(describe(name, c))
    except Exception as ex:
        print(f"{name}: could not load ({ex!r}); skipped")

R = pd.DataFrame(rows)
R.to_csv(OUT / "cohort_characteristics.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
show = ["cohort", "region", "patients", "deaths", "median_followup_months", "age_median", "age_q1", "age_q3", "female_pct",
        "stage_1_pct", "stage_2_pct", "stage_3_pct", "stage_4_pct", "ever_smoker_pct", "ever_smoker_known", "egfr_mutant_pct", "egfr_mutant_known"]
print(R[[c for c in show if c in R]].to_string(index=False))
tot = R[R["cohort"].isin([k for k, v in INFO.items() if v[2] in ("Primary validation", "RNA-seq validation")])]
print(f"\nExternal Part A cohorts: {len(tot)} cohorts, {int(tot['patients'].sum())} patients, {int(tot['deaths'].sum())} deaths")
print(f"All analysed cohorts here: {len(R)} cohorts, {int(R['patients'].sum())} patients (GSE50081 and TCGA Part A not included)")
json.dump(rows, open(OUT / "cohort_characteristics.json", "w"), indent=2, default=float)
print(f"saved {OUT / 'cohort_characteristics.csv'}")
