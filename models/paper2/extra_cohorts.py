"""Loaders for the three further RNA-seq cohorts (shared by validate_extra_rnaseq.py and calibration_partA.py).
Each returns df (sample, time [months], event, age, female, stage 1-4, optional dfs_time/dfs_event) and F (samples x genes)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/extra_rnaseq")
DPM = 30.4375


def stage_roman(s):
    m = re.match(r"^\s*(IV|III|II|I)", str(s).upper().replace("STAGE", "").strip())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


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
    for col in ("EGFR_MUT", "KRAS_MUT", "TP53_MUT", "SMOKING_STATUS"):
        if col in m:
            df[col.lower()] = m[col].to_numpy()
    return df, E.T


COHORTS = {"GSE81089": gse81089,
           "OncoSG": lambda: cbio("luad_oncosg_2020", "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt", log=False),
           "CAS": lambda: cbio("luad_cas_2020", "data_mrna_seq_fpkm.txt", log=True)}


def load(name):
    """Eligible patients (time > 0, known event, stage I-III); non-finite expression values set to missing."""
    df, F = COHORTS[name]()
    F = F.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = df["time"].gt(0) & df["event"].notna() & df["stage"].isin([1, 2, 3])
    return df[keep].reset_index(drop=True), F.loc[df.loc[keep, "sample"]].reset_index(drop=True)
