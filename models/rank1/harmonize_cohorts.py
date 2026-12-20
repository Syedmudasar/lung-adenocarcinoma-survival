"""
Step 5a: harmonise the additional public lung adenocarcinoma cohorts (no outcome-based modelling here).

For each cohort:
  1. Clinical: keep primary adenocarcinomas with survival, age, sex and stage; overall survival in months;
     stage group I/II/III (stage IV excluded) from the reported stage, or from pT/pN when only TNM is given
     (AJCC 6th-edition grouping); pT/pN kept where reported; adjuvant therapy / trial arm kept where reported.
  2. Expression: series-matrix values mapped to genes with the platform's own annotation (probes with one gene
     symbol; median per gene); log2(x+1) only if the 99th percentile exceeds 100 (same rule as before).
  3. Duplicate check for the two suspected pairs (same centre): GSE11969 vs GSE13213 (exact match on age, sex,
     survival days and status) and GSE41271 vs GSE42127 (same specimen number in the sample title).
     Pre-specified rule: duplicates are removed from the second cohort of each pair (GSE11969, GSE42127).
Outputs (data/cohorts/): clinical_harmonized.csv, <GSE>_genes.csv.gz, inventory_summary.csv, duplicates.json

Usage (from HCAF_Project):  python models/rank1/harmonize_cohorts.py
"""
import io
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_full_matrices import read_series_matrix, read_annotation      # GPL96 annotation + series-matrix reader

EXT = Path("data/external")
ANN = Path("data/annotation")
OUT = Path("data/cohorts")
OUT.mkdir(parents=True, exist_ok=True)
DPM = 30.4375

PLATFORM = {"GSE30219": "GPL570", "GSE31210": "GPL570", "GSE37745": "GPL570", "GSE41271": "GPL6884",
            "GSE42127": "GPL6884", "GSE29016": "GPL6947", "GSE13213": "GPL6480", "GSE11969": "GPL7015",
            "GSE26939": "GPL9053", "GSE72094": "GPL15048", "GSE14814": "GPL96"}
SYMBOL_COL = {"GPL570": "Gene Symbol", "GPL6884": "Symbol", "GPL6947": "Symbol", "GPL6480": "GENE_SYMBOL",
              "GPL7015": "Gene symbol", "GPL9053": "ORF", "GPL15048": "GeneSymbol"}


# ------------------------------------------------------------------ helpers
def col(df, prefix):
    hits = [c for c in df.columns if c.lower().startswith(prefix.lower())]
    if not hits:
        raise KeyError(f"no column starting with '{prefix}' (have: {list(df.columns)[:30]})")
    return df[hits[0]]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def stage_group(s):
    s = str(s).strip().upper().replace("STAGE", "").strip()
    if not s or s in {"NA", "NAN", "UNKNOWN", "NONE"} or "VS" in s or "-" in s:
        return np.nan
    if s.startswith("IV") or s.startswith("4"):
        return 4
    if s.startswith("III") or s.startswith("3"):
        return 3
    if s.startswith("II") or s.startswith("2"):
        return 2
    if s.startswith("I") or s.startswith("1"):
        return 1
    return np.nan


def parse_tnm(s):
    m = re.search(r"T(\d|X|is)\w*\s*N(\d|X)\s*(?:M(\d|X))?", str(s).upper())
    if not m:
        return np.nan, np.nan, np.nan
    t = int(m.group(1)) if m.group(1).isdigit() else np.nan
    n = int(m.group(2)) if m.group(2).isdigit() else np.nan
    mm = int(m.group(3)) if m.group(3) and m.group(3).isdigit() else np.nan
    return t, n, mm


def tn_to_group(t, n, m=np.nan):
    if m == 1:
        return 4
    if np.isnan(t) or np.isnan(n):
        return np.nan
    if n >= 2 or t == 4:
        return 3
    if n == 1:
        return 3 if t == 3 else 2
    return 2 if t == 3 else 1


def base(df, gse):
    return pd.DataFrame({"cohort": gse, "sample_id": df["sample_id"].astype(str),
                         "title": df.get("title", pd.Series([""] * len(df))).astype(str)})


# ------------------------------------------------------------------ per-cohort clinical parsers
def p_gse30219(d):
    o = base(d, "GSE30219")
    keep = col(d, "histology").eq("ADC")
    o["time"], o["event"] = num(col(d, "follow-up time")), col(d, "status").eq("DEAD").astype(int)
    o["age"], o["female"] = num(col(d, "age at surgery")), col(d, "gender").eq("F").astype(float)
    o["pT"] = col(d, "pt stage").str.extract(r"T(\d)")[0].astype(float)
    o["pN"] = col(d, "pn stage").str.extract(r"N(\d)")[0].astype(float)
    mm = col(d, "pm stage").str.extract(r"M(\d)")[0].astype(float)
    o["stage"] = [tn_to_group(t, n, m) for t, n, m in zip(o["pT"], o["pN"], mm)]
    return o[keep]


def p_japan(d, gse, stage_prefix, tnm_prefix):
    o = base(d, gse)
    keep = col(d, "histology").eq("AD") & ~col(d, "source_name").str.lower().str.contains("normal")
    o["time"], o["event"] = num(col(d, "survival (days)")) / DPM, col(d, "status").eq("Dead").astype(int)
    o.loc[~col(d, "status").isin(["Dead", "Alive"]), "event"] = np.nan
    o["age"] = num(col(d, "age"))
    sex = col(d, "sex")
    o["female"] = np.where(sex.isin(["M", "F"]), sex.eq("F").astype(float), np.nan)
    tnm = [parse_tnm(x) for x in col(d, tnm_prefix)]
    o["pT"], o["pN"] = [x[0] for x in tnm], [x[1] for x in tnm]
    st = col(d, stage_prefix).map(stage_group)
    o["stage"] = st.where(st.notna(), [tn_to_group(*x) for x in tnm])
    return o[keep]


def p_gse72094(d):
    o = base(d, "GSE72094")
    vs = col(d, "vital_status")
    o["time"] = num(col(d, "survival_time_in_days")) / DPM
    o["event"] = np.where(vs.isin(["Dead", "Alive"]), vs.eq("Dead").astype(float), np.nan)
    o["age"], o["female"] = num(col(d, "age_at_diagnosis")), col(d, "gender").eq("F").astype(float)
    o["stage"] = col(d, "stage").map(stage_group)
    return o


def p_gse31210(d):
    o = base(d, "GSE31210")
    keep = col(d, "tissue").eq("primary lung tumor")
    o["time"], o["event"] = num(col(d, "days before death")) / DPM, col(d, "death").eq("dead").astype(int)
    o["age"], o["female"] = num(col(d, "age (years)")), col(d, "gender").eq("female").astype(float)
    o["stage"] = col(d, "pathological stage").map(stage_group)
    o["adjuvant_or_incomplete"] = col(d, "exclude for prognosis").eq("exclude").astype(float)
    return o[keep]


def p_gse41271(d):
    o = base(d, "GSE41271")
    keep = col(d, "histology").eq("Adenocarcinoma")
    surg = pd.to_datetime(col(d, "date of surgery"), errors="coerce")
    o["time"] = (pd.to_datetime(col(d, "last follow-up survival"), errors="coerce") - surg).dt.days / DPM
    o["event"] = col(d, "vital statistics").eq("D").astype(int)
    o["age"] = (surg - pd.to_datetime(col(d, "date of birth"), errors="coerce")).dt.days / 365.25
    o["female"] = col(d, "gender").eq("F").astype(float)
    o["stage"] = col(d, "final patient stage").map(stage_group)
    return o[keep]


def p_gse42127(d):
    o = base(d, "GSE42127")
    keep = col(d, "histology").eq("Adenocarcinoma")
    o["time"], o["event"] = num(col(d, "overall survival months")), col(d, "survival status").eq("D").astype(int)
    o["age"], o["female"] = num(col(d, "age at surgery")), col(d, "gender").eq("F").astype(float)
    o["stage"] = col(d, "final.pat.stage").map(stage_group)
    o["adjuvant"] = col(d, "had_adjuvant_chemo").str.upper().eq("TRUE").astype(float)
    return o[keep]


def p_gse37745(d):
    o = base(d, "GSE37745")
    keep = col(d, "histology").eq("adeno")
    o["time"], o["event"] = num(col(d, "days to determined death")) / DPM, col(d, "dead").eq("yes").astype(int)
    o["age"], o["female"] = num(col(d, "age")), col(d, "gender").eq("female").astype(float)
    o["stage"] = col(d, "tumor stage").map(stage_group)
    adj = col(d, "adjuvant treatment")
    o["adjuvant"] = np.where(adj.isin(["yes", "no"]), adj.eq("yes").astype(float), np.nan)
    return o[keep]


def p_gse26939(d):
    o = base(d, "GSE26939")
    o["time"], o["event"] = num(col(d, "survival_months")), num(col(d, "survival_status"))
    o["age"], o["female"] = num(col(d, "age")), col(d, "sex").eq("F").astype(float)
    o["stage"] = col(d, "stage").map(stage_group)
    return o


def p_gse14814(d):
    o = base(d, "GSE14814")
    keep = col(d, "histology type").eq("ADC")
    o["time"], o["event"] = num(col(d, "os time")) * 12.0, col(d, "os status").eq("Dead").astype(int)
    o["age"], o["female"] = num(col(d, "age")), col(d, "sex").eq("Female").astype(float)
    o["stage"] = col(d, "stage").map(stage_group)
    o["trial_arm_chemo"] = col(d, "post surgical treatment").eq("ACT").astype(float)
    return o[keep]


def p_gse29016(d):
    o = base(d, "GSE29016")
    keep = col(d, "histology").eq("AC")
    o["time"], o["event"] = num(col(d, "os")) * 12.0, num(col(d, "osbin"))     # os in years; osbin = death indicator [verify]
    o["age"], o["female"] = num(col(d, "age")), col(d, "sex").eq("F").astype(float)
    tnm = [parse_tnm(x) for x in col(d, "tnm")]
    o["pT"], o["pN"] = [x[0] for x in tnm], [x[1] for x in tnm]
    st = col(d, "stage").map(stage_group)
    o["stage"] = st.where(st.notna(), [tn_to_group(*x) for x in tnm])
    return o[keep]


PARSERS = {"GSE30219": p_gse30219,
           "GSE13213": lambda d: p_japan(d, "GSE13213", "stage (pathological", "tnm (pathological"),
           "GSE11969": lambda d: p_japan(d, "GSE11969", "pstage", "ptnm"),
           "GSE72094": p_gse72094, "GSE31210": p_gse31210, "GSE41271": p_gse41271, "GSE42127": p_gse42127,
           "GSE37745": p_gse37745, "GSE26939": p_gse26939, "GSE14814": p_gse14814, "GSE29016": p_gse29016}


# ------------------------------------------------------------------ expression
def platform_map(gpl):
    if gpl == "GPL96":
        return read_annotation()
    lines = [l for l in open(ANN / f"{gpl}.txt", errors="replace") if not l.startswith(("#", "!", "^"))]
    a = pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str, low_memory=False)
    sym = a[SYMBOL_COL[gpl]].fillna("").str.strip()
    ok = sym.ne("") & ~sym.str.contains("///|;|,", regex=True) & ~a["ID"].astype(str).str.startswith("AFFX")
    return dict(zip(a.loc[ok, "ID"].astype(str), sym[ok]))


def genes_for(gse, samples):
    X = read_series_matrix(EXT / f"{gse}_series_matrix.txt.gz")
    X = X[[s for s in samples if s in X.columns]]
    p2g = platform_map(PLATFORM[gse])
    X = X.loc[X.index.astype(str).isin(p2g.keys())]
    lg = bool(np.nanpercentile(X.to_numpy(float), 99) > 100)
    if lg:
        X = np.log2(X.clip(lower=0) + 1)
    G = X.groupby(X.index.astype(str).map(p2g)).median().T
    G.index.name = "sample_id"
    return G, lg, len(p2g)


# ------------------------------------------------------------------ duplicates
def dup_japan(c):
    a = pd.read_csv(EXT / "GSE13213_clinical_raw.csv", dtype=str)
    b = pd.read_csv(EXT / "GSE11969_clinical_raw.csv", dtype=str)
    key = lambda d: (num(col(d, "age")).astype("Int64").astype(str) + "|" + col(d, "sex").astype(str) + "|" +
                     num(col(d, "survival (days)")).astype("Int64").astype(str) + "|" + col(d, "status").astype(str))
    ka, kb = set(key(a)), key(b)
    dup = b.loc[kb.isin(ka), "sample_id"].astype(str).tolist()
    return {"pair": "GSE13213 (kept) vs GSE11969", "rule": "exact match on age, sex, survival days, status",
            "n_duplicates": len(dup), "removed_from_GSE11969": dup}


def dup_texas(c):
    a = pd.read_csv(EXT / "GSE41271_clinical_raw.csv", dtype=str)
    b = pd.read_csv(EXT / "GSE42127_clinical_raw.csv", dtype=str)
    ida = set(a["title"].astype(str).str.extract(r"(\d+)-T")[0].dropna())
    idb = b["title"].astype(str).str.extract(r"(\d+)-T")[0]
    dup = b.loc[idb.isin(ida), "sample_id"].astype(str).tolist()
    return {"pair": "GSE41271 (kept) vs GSE42127", "rule": "same specimen number 'NNN-T' in the sample title",
            "n_duplicates": len(dup), "removed_from_GSE42127": dup}


if __name__ == "__main__":
    clin, summ = [], []
    dups = {}
    for name, fn in [("japan", dup_japan), ("texas", dup_texas)]:
        try:
            dups[name] = fn(None)
            print(f"duplicates {dups[name]['pair']}: {dups[name]['n_duplicates']}")
        except Exception as e:
            dups[name] = {"error": repr(e)}
            print(f"duplicates {name}: ERROR {e!r}")
    drop = set(dups.get("japan", {}).get("removed_from_GSE11969", [])) | set(dups.get("texas", {}).get("removed_from_GSE42127", []))
    (OUT / "duplicates.json").write_text(json.dumps(dups, indent=2))

    g869 = set(pd.read_csv("outputs/rank1_results/frozen_model/coefficients.csv")["feature"].tolist()[7:])
    for gse, parser in PARSERS.items():
        try:
            raw = pd.read_csv(EXT / f"{gse}_clinical_raw.csv", dtype=str)
            c = parser(raw)
            n0 = len(c)
            c = c[~c["sample_id"].isin(drop)]
            ok = (c["time"] > 0) & c["event"].isin([0, 1]) & c["age"].notna() & c["female"].notna() & c["stage"].isin([1, 2, 3])
            c = c[ok].copy()
            G, lg, nprobe = genes_for(gse, c["sample_id"].tolist())
            c = c[c["sample_id"].isin(G.index)]
            G = G.loc[c["sample_id"]]
            G.to_csv(OUT / f"{gse}_genes.csv.gz")
            clin.append(c)
            fu = KaplanMeierFitter().fit(c["time"], 1 - c["event"]).median_survival_time_
            summ.append({"cohort": gse, "platform": PLATFORM[gse], "adeno_parsed": n0, "eligible": len(c),
                         "deaths": int(c["event"].sum()), "median_fu_months": round(float(fu), 1),
                         "stage_I/II/III": "/".join(str(int((c["stage"] == k).sum())) for k in (1, 2, 3)),
                         "has_TN": bool("pT" in c and c["pT"].notna().mean() > 0.8),
                         "adjuvant_info": [k for k in ("adjuvant", "trial_arm_chemo", "adjuvant_or_incomplete") if k in c],
                         "genes": G.shape[1], "model_869_genes_present": len(g869 & set(G.columns)),
                         "log2_applied": lg})
            print(f"{gse}: eligible {len(c)} (deaths {int(c['event'].sum())}), genes {G.shape[1]}, "
                  f"869-model genes {len(g869 & set(G.columns))}, log2 {lg}", flush=True)
        except Exception as e:
            print(f"{gse}: ERROR {e!r}")
            traceback.print_exc(limit=1)
            summ.append({"cohort": gse, "error": repr(e)})

    allc = pd.concat(clin, ignore_index=True)
    allc.to_csv(OUT / "clinical_harmonized.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "inventory_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== HARMONISED COHORTS (adenocarcinoma, stage I-III, complete age/sex/stage/survival) ===")
    print(S.to_string(index=False))
    ok = S[S.get("eligible", pd.Series(dtype=float)).notna()] if "eligible" in S else S
    if "eligible" in S:
        print(f"\nTOTAL new patients: {int(S['eligible'].fillna(0).sum())}, deaths {int(S['deaths'].fillna(0).sum())}")
    print(f"Duplicates removed: {len(drop)}; files in {OUT.resolve()}")
