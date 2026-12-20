"""
Subgroup analysis of the FROZEN Part A module model in the eleven external cohorts (8 microarray + 3 RNA-seq).
Plan written before running (31 Oct 2026; outputs/subgroups/analysis_plan.json). Nothing is refitted: M1 (clinical)
and M3 (clinical + 4 Hallmark modules) are applied exactly as in validation (covariates standardised within cohort).

Patient-level subgroups: sex (female / male), age (<= 65 / > 65 years), stage (I / II / III), smoking (never / ever),
  EGFR (wild-type / mutant). Smoking and EGFR only in cohorts that report them; values are mapped from the
  cohort's own clinical file and the mapping is printed for checking.
Cohort-level groups: platform (microarray / RNA-seq) and region (Asia / Western: Europe + North America).

For every subgroup level, in every cohort with >= 20 patients and >= 5 deaths in that level:
  (1) gain in Harrell's C, M3 - M1, with 500 paired bootstrap resamples for its standard error;
  (2) HR per SD of the module score (module part of the frozen M3, standardised over the whole cohort) from
      Cox OS ~ clinical linear predictor + module score, fitted within the level.
  Both pooled over cohorts by DerSimonian-Laird. A level with < 20 deaths in total is reported but not interpreted.
Interaction (primary test of a difference between levels): per cohort Cox OS ~ clinical lp + level + score
  + score x level (stage: score x stage as a 1-df trend, with stage II/III main effects); the interaction log HR is
  pooled by DerSimonian-Laird. Six interaction tests: Bonferroni threshold p < 0.0083 for evidence of a difference.
  Secondary: z-test of the difference between the pooled C gains of the two levels.
Cohort-level groups: pooled C gain in each group and a z-test between groups (descriptive; only 11 cohorts).
Note for interpretation: within one stage, the clinical model loses stage as a predictor, so C gains within stage
  are larger by construction and are not comparable with the overall gain; the HR per SD is comparable across levels.
Usage (from HCAF_Project):  python models/paper2/subgroup_analysis.py
"""
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rank1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc                                               # noqa: E402
import extra_cohorts as xc                                            # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("outputs/subgroups")
OUT.mkdir(parents=True, exist_ok=True)
FIG = Path("outputs/final_figures")
FIG.mkdir(parents=True, exist_ok=True)
plan = OUT / "analysis_plan.json"
if not plan.exists():
    plan.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "design": __doc__.split("Usage")[0].strip()}, indent=2))
NB = 500
MIN_N, MIN_D, MIN_D_TOTAL = 20, 5, 20
BONF = 0.05 / 6

# ------------------------------------------------------------------ frozen model (same definitions as validation)
FZ = json.load(open("outputs/multicohort/frozen_models.json"))
B1, B3 = np.array(FZ["coefficients"]["M1"]), np.array(FZ["coefficients"]["M3"])
MODULES = FZ["modules"]
PRIMARY = ["GSE72094", "GSE31210", "GSE41271", "GSE13213", "GSE37745", "GSE26939", "GSE30219", "GSE14814"]
COMMON = set(pd.read_csv("data/full_matrices/gse68465_genes_full.csv.gz", nrows=0).columns)
for g in PRIMARY:
    COMMON &= set(pd.read_csv(f"data/cohorts/{g}_genes.csv.gz", nrows=0).columns)
COMMON = sorted(COMMON - {"sample_id"})
GSE, _, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
AGE_MED = float(GSE["age"].median())
AGE_MU = float(GSE["age"].fillna(AGE_MED).mean())
AGE_SD = float(GSE["age"].fillna(AGE_MED).std(ddof=0))
REGION = {"GSE31210": "Asia", "GSE13213": "Asia", "OncoSG": "Asia", "CAS": "Asia",
          "GSE30219": "Western", "GSE37745": "Western", "GSE81089": "Western",
          "GSE72094": "Western", "GSE41271": "Western", "GSE26939": "Western", "GSE14814": "Western"}


def clin_X(df):
    a = (df["age"].fillna(AGE_MED) - AGE_MU) / AGE_SD
    return np.column_stack([a, df["female"], df["stage"] == 2, df["stage"] == 3]).astype(float)


def module_scores(F):
    base = F.reindex(columns=COMMON).astype(float).mean(axis=1)
    return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in MODULES.items()})


# ------------------------------------------------------------------ smoking and EGFR from each cohort's own clinical file
MISSING = {"", "nan", "na", "n/a", "unknown", "not available", "none", "not reported", "--", "unk", "nd", "not done"}


def map_smoke(v):
    v = str(v).strip().lower()
    if v in MISSING:
        return np.nan
    if re.search(r"never|non[- ]?smok|^non$|^no$|lifelong", v):
        return 0.0
    if re.search(r"ever|current|former|smoker|^yes$|past|^ex|reformed|quit", v):
        return 1.0
    return np.nan


def map_mut(v):
    v = str(v).strip().lower()
    if v in MISSING:
        return np.nan
    if re.search(r"wt|wild|neg|^no$|^0$|^-$|not detected|normal", v):
        return 0.0
    if re.search(r"mut|pos|^yes$|^1$|\+|l858|del|ins|exon|g12|g13|q61|detected", v):
        return 1.0
    return np.nan


def numeric_smoke(s, name):
    """pack-years / Brinkman index: > 0 = ever. Small-integer category codes are ambiguous and left missing."""
    x = pd.to_numeric(s, errors="coerce")
    vals = set(x.dropna().unique())
    if vals and vals <= {1.0, 2.0, 3.0} and not re.search(r"pack|year|brinkman|\bbi\b|index", name):
        return pd.Series(np.nan, index=s.index), "ambiguous codes {1,2,3}: left missing"
    return (x > 0).astype(float).where(x.notna()), "numeric > 0 = ever"


def raw_markers(gse, sample_ids, log):
    """ever_smoker and egfr_mut for a microarray cohort from data/external/<gse>_clinical_raw.csv."""
    out = pd.DataFrame(index=pd.Index(sample_ids.astype(str), name="sample_id"), columns=["ever_smoker", "egfr_mut"], dtype=float)
    f = Path(f"data/external/{gse}_clinical_raw.csv")
    if not f.exists():
        log.append(f"{gse}: no raw clinical file")
        return out
    raw = pd.read_csv(f, dtype=str).set_index("sample_id")
    raw = raw.reindex(out.index)
    cols = [c for c in raw.columns if c not in ("title",)]
    # smoking: status columns first, then numeric exposure columns
    best = None
    for c in [c for c in cols if re.search(r"smok|tobacco|cigar|pack|brinkman", c.lower())]:
        status = raw[c].map(map_smoke)
        how = "text"
        if status.notna().sum() == 0:
            status, how = numeric_smoke(raw[c], c.lower())
        if best is None or status.notna().sum() > best[1].notna().sum():
            best = (c, status, how)
    if best is not None and best[1].notna().sum() > 0:
        out["ever_smoker"] = best[1].to_numpy()
        log.append(f"{gse}: smoking from column '{best[0]}' ({best[2]}); raw values {raw[best[0]].value_counts(dropna=False).head(8).to_dict()} "
                   f"-> ever {int((best[1] == 1).sum())}, never {int((best[1] == 0).sum())}, missing {int(best[1].isna().sum())}")
    else:
        log.append(f"{gse}: no usable smoking column")
    # EGFR: an EGFR column, else a combined 'gene alteration' column (e.g. 'EGFR mutation +', 'EGFR/KRAS/ALK -')
    best = None
    for c in [c for c in cols if re.search(r"egfr", c.lower())]:
        m = raw[c].map(map_mut)
        if best is None or m.notna().sum() > best[1].notna().sum():
            best = (c, m, "EGFR column")
    if best is None or best[1].notna().sum() == 0:
        for c in [c for c in cols if re.search(r"alteration|driver|oncogen", c.lower())]:
            v = raw[c].astype(str).str.lower()
            m = v.str.contains(r"egfr[^/]*(?:\+|mut|pos)", regex=True).astype(float).where(~v.isin(MISSING) & raw[c].notna())
            if m.notna().sum() and (best is None or m.notna().sum() > best[1].notna().sum()):
                best = (c, m, "combined alteration column")
    if best is not None and best[1].notna().sum() > 0:
        out["egfr_mut"] = best[1].to_numpy()
        log.append(f"{gse}: EGFR from column '{best[0]}' ({best[2]}); raw values {raw[best[0]].value_counts(dropna=False).head(8).to_dict()} "
                   f"-> mutant {int((best[1] == 1).sum())}, wild-type {int((best[1] == 0).sum())}, missing {int(best[1].isna().sum())}")
    else:
        log.append(f"{gse}: no usable EGFR column")
    return out


def oncosg_markers(df, log):
    d = xc.D / "luad_oncosg_2020"
    sam = pd.read_csv(d / "data_clinical_sample.txt", sep="\t", comment="#")
    pat = pd.read_csv(d / "data_clinical_patient.txt", sep="\t", comment="#")
    s2p = dict(zip(sam["SAMPLE_ID"].astype(str), sam["PATIENT_ID"].astype(str)))
    pid = df["sample"].astype(str).map(s2p)
    smk = dict(zip(pat["PATIENT_ID"].astype(str), pat.get("SMOKING_STATUS", pd.Series(dtype=str)).astype(str)))
    ever = pid.map(smk).map(map_smoke)
    egfr = pd.Series(np.nan, index=df.index)
    maf = d / "data_mutations.txt"
    if maf.exists():
        m = pd.read_csv(maf, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)
        m["pid"] = m["Tumor_Sample_Barcode"].astype(str).map(s2p)
        prof = set(m["pid"].dropna())
        ns = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
              "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
        hit = set(m.loc[(m["Hugo_Symbol"] == "EGFR") & m["Variant_Classification"].isin(ns), "pid"].dropna())
        egfr = pid.map(lambda p: (1.0 if p in hit else 0.0) if p in prof else np.nan)
    else:
        log.append("OncoSG: data_mutations.txt not found (run molecular_adjust.py first); EGFR missing")
    log.append(f"OncoSG: smoking from SMOKING_STATUS -> ever {int((ever == 1).sum())}, never {int((ever == 0).sum())}, missing {int(ever.isna().sum())}; "
               f"EGFR from MAF -> mutant {int((egfr == 1).sum())}, wild-type {int((egfr == 0).sum())}, missing {int(egfr.isna().sum())}")
    return ever.to_numpy(float), egfr.to_numpy(float)


def load_all(log):
    data = {}
    clin = pd.read_csv("data/cohorts/clinical_harmonized.csv")
    for g in PRIMARY:
        df = clin[clin["cohort"] == g].reset_index(drop=True)
        F = pd.read_csv(f"data/cohorts/{g}_genes.csv.gz").set_index("sample_id").reindex(df["sample_id"].astype(str)).reset_index(drop=True)
        mk = raw_markers(g, df["sample_id"], log)
        df["ever_smoker"], df["egfr_mut"] = mk["ever_smoker"].to_numpy(float), mk["egfr_mut"].to_numpy(float)
        data[g] = (df, F, "microarray")
    for name in xc.COHORTS:
        try:
            df, F = xc.load(name)
        except Exception as ex:
            log.append(f"{name}: could not load ({ex!r}); skipped")
            continue
        df = df.copy()
        if name == "CAS":
            df["ever_smoker"] = df.get("smoking_status", pd.Series(np.nan, index=df.index)).map(map_smoke).to_numpy(float)
            df["egfr_mut"] = df.get("egfr_mut", pd.Series(np.nan, index=df.index)).map(map_mut).to_numpy(float)
            log.append(f"CAS: smoking {df['smoking_status'].value_counts(dropna=False).to_dict() if 'smoking_status' in df else 'absent'}; "
                       f"EGFR {df['egfr_mut'].value_counts(dropna=False).to_dict()}")
        elif name == "OncoSG":
            df["ever_smoker"], df["egfr_mut"] = oncosg_markers(df, log)
        elif name == "GSE81089":
            c = pd.read_csv(xc.D / "GSE81089/GSE81089_clinical_raw.csv", index_col=0, dtype=str)
            df["ever_smoker"] = df["sample"].map(c["smoking"].str.strip().map({"1": 1.0, "2": 1.0, "3": 0.0})).to_numpy(float)
            df["egfr_mut"] = np.nan
            log.append(f"GSE81089: smoking codes 1 current, 2 former, 3 never -> ever {int((df['ever_smoker'] == 1).sum())}, "
                       f"never {int((df['ever_smoker'] == 0).sum())}; no EGFR data")
        data[name] = (df, F, "RNA-seq")
    return data


# ------------------------------------------------------------------ statistics
def boot_dc(t, e, a, b, seed):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(NB):
        i = rng.integers(0, len(t), len(t))
        if e[i].sum() < 2:
            continue
        d.append(rc.harrell(t[i], e[i], b[i]) - rc.harrell(t[i], e[i], a[i]))
    return float(np.std(d, ddof=1))


def cox(d, cols):
    X = d[["T", "E", *cols]].astype(float)
    for pen, step in ((0.01, 0.95), (0.01, 0.25), (0.1, 0.25)):
        try:
            return CoxPHFitter(penalizer=pen).fit(X, "T", "E", fit_options={"step_size": step, "max_steps": 500})
        except Exception as ex:
            last = ex
    raise last


def dl_pool(y, se):
    y, se = np.asarray(y, float), np.asarray(se, float)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[ok], se[ok]
    if len(y) == 0:
        return None
    w = 1 / se ** 2
    fixed = np.sum(w * y) / np.sum(w)
    Q, k = float(np.sum(w * (y - fixed) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    return {"pooled": est, "se": s, "ci95": [est - 1.96 * s, est + 1.96 * s], "p": float(2 * norm.sf(abs(est / s))),
            "I2": float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0, "k": k}


# ------------------------------------------------------------------ subgroup definitions (fixed in advance)
SUBGROUPS = [
    ("Sex", "female", [("Female", 1.0), ("Male", 0.0)]),
    ("Age", "age_gt65", [("Age <= 65", 0.0), ("Age > 65", 1.0)]),
    ("Stage", "stage", [("Stage I", 1.0), ("Stage II", 2.0), ("Stage III", 3.0)]),
    ("Smoking", "ever_smoker", [("Never smoker", 0.0), ("Ever smoker", 1.0)]),
    ("EGFR", "egfr_mut", [("EGFR wild-type", 0.0), ("EGFR mutant", 1.0)]),
]

if __name__ == "__main__":
    T0 = time.time()
    log = []
    data = load_all(log)
    print("=== smoking / EGFR mapping (please check) ===")
    for l in log:
        print("  " + l)

    per = {}           # cohort -> DataFrame with T, E, lp1, lp3, s and subgroup variables
    overall = []
    for name, (df, F, plat) in data.items():
        t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
        C = clin_X(df)
        M = rc.within_cohort_z(module_scores(F))
        lp1, lp3 = C @ B1, np.hstack([C, M]) @ B3
        s = M @ B3[C.shape[1]:]
        s = (s - s.mean()) / s.std()
        d = pd.DataFrame({"T": t, "E": e, "lp1": lp1, "lp3": lp3, "s": s, "female": df["female"].to_numpy(float),
                          "age_gt65": np.where(df["age"].notna(), (df["age"] > 65).astype(float), np.nan),
                          "stage": df["stage"].to_numpy(float), "ever_smoker": df["ever_smoker"].to_numpy(float),
                          "egfr_mut": df["egfr_mut"].to_numpy(float)})
        per[name] = d
        dc = rc.harrell(t, e, lp3) - rc.harrell(t, e, lp1)
        overall.append({"cohort": name, "platform": plat[0].upper() + plat[1:], "region": REGION[name], "n": len(d), "deaths": int(e.sum()),
                        "dC": dc, "se": boot_dc(t, e, lp1, lp3, 0)})
    O = pd.DataFrame(overall)
    p_all = dl_pool(O["dC"], O["se"])
    print(f"\n=== OVERALL (check against the main analysis, +0.028) ===\n  pooled C gain M3 - M1 {p_all['pooled']:+.3f} "
          f"[{p_all['ci95'][0]:+.3f}, {p_all['ci95'][1]:+.3f}], I2 {p_all['I2']:.0f}%, k={p_all['k']}  ({time.time() - T0:.0f}s)", flush=True)

    rows, inter = [], {}
    for gname, var, levels in SUBGROUPS:
        for lab, val in levels:
            dcs, ses, lh, lse, n, dd, used = [], [], [], [], 0, 0, []
            for ci, (name, d) in enumerate(per.items()):
                x = d[d[var] == val]
                if len(x) < MIN_N or x["E"].sum() < MIN_D:
                    continue
                t, e = x["T"].to_numpy(float), x["E"].to_numpy(int)
                dcs.append(rc.harrell(t, e, x["lp3"].to_numpy()) - rc.harrell(t, e, x["lp1"].to_numpy()))
                ses.append(boot_dc(t, e, x["lp1"].to_numpy(), x["lp3"].to_numpy(), 1000 + ci))
                try:
                    f = cox(x, ["lp1", "s"]).summary.loc["s"]
                    lh.append(float(f["coef"]))
                    lse.append(float(f["se(coef)"]))
                except Exception:
                    lh.append(np.nan)
                    lse.append(np.nan)
                n, dd = n + len(x), dd + int(e.sum())
                used.append(name)
            pc, ph = dl_pool(dcs, ses), dl_pool(lh, lse)
            r = {"group": gname, "level": lab, "n": n, "deaths": dd, "cohorts": used, "interpret": dd >= MIN_D_TOTAL}
            if pc:
                r.update({"dC": pc["pooled"], "dC_se": pc["se"], "dC_ci": pc["ci95"], "dC_I2": pc["I2"], "k": pc["k"]})
            if ph:
                r.update({"HR": float(np.exp(ph["pooled"])), "HR_ci": [float(np.exp(c)) for c in ph["ci95"]], "HR_I2": ph["I2"]})
            rows.append(r)
            print(f"  {gname:8s} {lab:16s} n={n:5d} deaths={dd:4d} k={r.get('k', 0):2d} | C gain {r.get('dC', np.nan):+.3f} "
                  f"[{r.get('dC_ci', [np.nan] * 2)[0]:+.3f}, {r.get('dC_ci', [np.nan] * 2)[1]:+.3f}] | HR/SD {r.get('HR', np.nan):.2f} "
                  f"[{r.get('HR_ci', [np.nan] * 2)[0]:.2f}, {r.get('HR_ci', [np.nan] * 2)[1]:.2f}]{'' if r['interpret'] else '  (< 20 deaths: not interpreted)'}", flush=True)
        # interaction: per cohort Cox, pooled
        ib, ise = [], []
        for name, d in per.items():
            x = d.dropna(subset=[var]).copy()
            if gname == "Stage":
                x = x[x["stage"].isin([1, 2, 3])]
                x["st2"], x["st3"] = (x["stage"] == 2).astype(float), (x["stage"] == 3).astype(float)
                x["sxg"] = x["s"] * x["stage"]
                cols = ["lp1", "st2", "st3", "s", "sxg"]
                okc = all(x.loc[x["stage"] == v, "E"].sum() >= MIN_D for v in (1, 2, 3))
            else:
                x["g"] = x[var]
                x["sxg"] = x["s"] * x["g"]
                cols = ["lp1", "g", "s", "sxg"]
                okc = all(x.loc[x["g"] == v, "E"].sum() >= MIN_D and (x["g"] == v).sum() >= MIN_N for v in (0.0, 1.0))
            if not okc:
                continue
            try:
                f = cox(x, cols).summary.loc["sxg"]
                ib.append(float(f["coef"]))
                ise.append(float(f["se(coef)"]))
            except Exception:
                pass
        pi = dl_pool(ib, ise)
        lv = [r for r in rows if r["group"] == gname and "dC" in r]
        zt = None
        if len(lv) >= 2:
            a, b = lv[0], lv[-1]
            z = (b["dC"] - a["dC"]) / np.sqrt(a["dC_se"] ** 2 + b["dC_se"] ** 2)
            zt = {"levels": [a["level"], b["level"]], "diff": b["dC"] - a["dC"], "p": float(2 * norm.sf(abs(z)))}
        inter[gname] = {"cox_interaction": None if pi is None else {"ratio_of_HR": float(np.exp(pi["pooled"])),
                                                                     "ci95": [float(np.exp(c)) for c in pi["ci95"]],
                                                                     "p": pi["p"], "I2": pi["I2"], "k": pi["k"],
                                                                     "evidence_of_difference": bool(pi["p"] < BONF)},
                        "dC_difference": zt}
        if pi:
            print(f"  -> {gname} interaction: ratio of HR per SD {np.exp(pi['pooled']):.2f} [{np.exp(pi['ci95'][0]):.2f}, "
                  f"{np.exp(pi['ci95'][1]):.2f}], p {pi['p']:.3g} (k={pi['k']}){'  EVIDENCE OF A DIFFERENCE' if pi['p'] < BONF else ''}"
                  + (f" | C-gain difference p {zt['p']:.3g}" if zt else ""), flush=True)
        else:
            print(f"  -> {gname} interaction: not estimable (too few cohorts with both levels)")

    # cohort-level groups
    for gname, col_ in (("Platform", "platform"), ("Region", "region")):
        res = {}
        for lev, x in O.groupby(col_):
            p = dl_pool(x["dC"], x["se"])
            res[lev] = p
            rows.append({"group": gname, "level": lev, "n": int(x["n"].sum()), "deaths": int(x["deaths"].sum()),
                         "cohorts": x["cohort"].tolist(), "interpret": True, "dC": p["pooled"], "dC_se": p["se"],
                         "dC_ci": p["ci95"], "dC_I2": p["I2"], "k": p["k"]})
            print(f"  {gname:8s} {lev:16s} n={int(x['n'].sum()):5d} deaths={int(x['deaths'].sum()):4d} k={p['k']:2d} | "
                  f"C gain {p['pooled']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}], I2 {p['I2']:.0f}%")
        if len(res) == 2:
            a, b = list(res.values())
            z = (b["pooled"] - a["pooled"]) / np.sqrt(a["se"] ** 2 + b["se"] ** 2)
            inter[gname] = {"between_group_p": float(2 * norm.sf(abs(z))), "levels": list(res)}
            print(f"  -> {gname}: between-group p {inter[gname]['between_group_p']:.3g} (descriptive)")

    R = pd.DataFrame(rows)
    R.to_csv(OUT / "subgroups.csv", index=False)
    O.to_csv(OUT / "per_cohort_overall.csv", index=False)

    # ------------------------------------------------------------------ figure S4
    import matplotlib                                                 # noqa: E402
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt                                   # noqa: E402
    import matplotlib.ticker                                          # noqa: E402,F401
    BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1c", "#5a5a55", "#e6e6e2"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#9a9a94",
                         "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False})
    lines = [("Overall", None, {"dC": p_all["pooled"], "dC_ci": p_all["ci95"], "n": int(O["n"].sum()),
                                "deaths": int(O["deaths"].sum()), "interpret": True})]
    for gname in ["Sex", "Age", "Stage", "Smoking", "EGFR", "Platform", "Region"]:
        it = inter.get(gname, {})
        pv = (it.get("cox_interaction") or {}).get("p", it.get("between_group_p"))
        word = "between-group p" if gname in ("Platform", "Region") else "interaction p"
        lines.append((f"{gname}" + (f"   ({word} = {pv:.2f})" if pv is not None else ""), "header", None))
        for r in rows:
            if r["group"] == gname and "dC" in r:
                lines.append(("    " + r["level"].replace("<=", "≤"), None, r))
    ny = len(lines)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 0.19 * ny + 0.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    ys = np.arange(ny)[::-1]
    for y, (lab, kind, r) in zip(ys, lines):
        if kind == "header" or r is None:
            continue
        col = BLUE if r.get("interpret", True) else "#9fb9dc"
        a1.hlines(y, r["dC_ci"][0], r["dC_ci"][1], color=col, lw=1.1)
        a1.plot(r["dC"], y, "D" if lab == "Overall" else "o", color=col, ms=4.2 if lab == "Overall" else 3.6, mec="white", mew=0.6)
        if "HR" in r:
            a2.hlines(y, r["HR_ci"][0], r["HR_ci"][1], color=col, lw=1.1)
            a2.plot(r["HR"], y, "o", color=col, ms=3.6, mec="white", mew=0.6)
        a2.text(1.02, y, f"{r['n']} / {r['deaths']}", transform=a2.get_yaxis_transform(), va="center", fontsize=6.4, color=MUTED)
    a1.set_yticks(ys)
    a1.set_yticklabels([l[0] for l in lines], fontsize=6.6)
    for tl, (lab, kind, _) in zip(a1.get_yticklabels(), lines):
        if kind == "header" or lab == "Overall":
            tl.set_fontweight("bold")
    a1.tick_params(axis="y", length=0)
    a1.axvline(0, color="#9a9a94", lw=0.8, ls="--")
    a1.axvline(p_all["pooled"], color=BLUE, lw=0.6, ls=":")
    a1.set_xlabel("Gain in Harrell's C, modules over clinical (95% CI)")
    a2.set_xscale("log")
    a2.axvline(1, color="#9a9a94", lw=0.8, ls="--")
    a2.set_xticks([0.5, 1, 1.5, 2, 3])
    a2.set_xticklabels(["0.5", "1", "1.5", "2", "3"])
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("HR per SD of the module score (95% CI)")
    a2.text(1.02, ys[0] + 1.1, "patients / deaths", transform=a2.get_yaxis_transform(), fontsize=6.4, color=MUTED)
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_ylim(-0.8, ny - 0.2)
    for ax, letter, x0 in ((a1, "a", -0.62), (a2, "b", -0.04)):
        ax.text(x0, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figS4_subgroups.{ext}", dpi=600 if ext == "png" else None, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    json.dump({"overall": p_all, "per_cohort_overall": overall, "subgroups": rows, "interaction": inter,
               "mapping_log": log, "n_boot": NB, "bonferroni_threshold": BONF},
              open(OUT / "summary.json", "w"), indent=2, default=float)
    print(f"\nsaved {OUT / 'summary.json'}, {OUT / 'subgroups.csv'} and {FIG / 'figS4_subgroups.png'}  ({time.time() - T0:.0f}s)")
