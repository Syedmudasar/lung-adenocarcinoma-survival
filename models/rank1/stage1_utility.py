"""
Step 2 (additional analyses; plan written to file before running): clinical usefulness of the frozen models.

All risk scores come from the frozen multi-cohort models (outputs/multicohort/frozen_models.json); nothing is refit.
  A. Stage I risk groups. High risk = module component of M3 above the 67th percentile of the same component among
     stage I patients of GSE68465 (cutpoint fixed in development). Per cohort: 3- and 5-year overall survival by
     group, HR high vs low; pooled HR (random effects) and a cohort-stratified Cox HR on all stage I patients.
  B. Decision curves (stage I, 3-year death). Predicted risk from M1 (clinical) and M3 (clinical + modules) with the
     baseline hazard re-estimated within each cohort (apparent recalibration, applied identically to both models);
     net benefit at thresholds 5-30%; sample-size-weighted mean over cohorts.
  C. Recurrence-free survival in the cohorts that record time to recurrence (GSE31210, GSE30219, GSE41271,
     GSE37745): Harrell C of M1-M4 (models trained for overall survival) and pooled C gains over clinical.
  D. Adjuvant chemotherapy (exploratory): risk x chemotherapy interaction in JBR.10 (GSE14814, randomised),
     GSE41271 (chemotherapy recovered from its duplicate GSE42127 by specimen number; observational) and GSE37745
     (observational); observational models also adjust for stage. Risk = standardised M3 and M2 scores.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/stage1_utility.py
"""
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multicohort_validation as mv
rc = mv.rc

OUT = Path("outputs/stage1_utility")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "analysis_plan.json").write_text(json.dumps({"design": __doc__.split("Usage")[0].strip()}, indent=2))
FROZ = json.loads(Path("outputs/multicohort/frozen_models.json").read_text())
B = {k: np.array(v) for k, v in FROZ["coefficients"].items()}
NC = mv.NC
EXTRAW = Path("data/external")
THS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def preds(c):
    df, F = c["df"], c["F"]
    C = mv.clin_X(df)
    G = rc.within_cohort_z(F.reindex(columns=mv.G869))
    M = rc.within_cohort_z(mv.module_scores(F))
    return {"M1": C @ B["M1"], "M2": np.hstack([C, G]) @ B["M2"], "M3": np.hstack([C, M]) @ B["M3"],
            "M4": np.hstack([C, M, G]) @ B["M4"], "mod_part": M @ B["M3"][NC:]}


P = {g: preds(mv.EXT[g]) for g in mv.PRIMARY}
DEV_MOD = mv.M_DEV @ B["M3"][NC:]
CUT = float(np.quantile(DEV_MOD[(mv.GSE["stage"] == 1).to_numpy()], 2 / 3))


def km_at(t, e, h):
    if len(t) == 0:
        return np.nan
    return float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0])


def cox_hr(df, col, extra=()):
    s = CoxPHFitter().fit(df[["T", "E", col, *extra]], "T", "E").summary.loc[col]
    return float(s["coef"]), float(s["se(coef)"]), float(s["exp(coef)"]), float(s["p"])


def part_a():
    rows, pooled_rows = [], []
    for g in mv.PRIMARY:
        df = mv.EXT[g]["df"]
        s1 = (df["stage"] == 1).to_numpy()
        t, e = df["time"].to_numpy(float)[s1], df["event"].to_numpy(int)[s1]
        hi = P[g]["mod_part"][s1] > CUT
        r = {"cohort": g, "n_stageI": int(s1.sum()), "deaths": int(e.sum()), "n_high": int(hi.sum())}
        for h in (36.0, 60.0):
            r[f"OS{int(h / 12)}y_low"], r[f"OS{int(h / 12)}y_high"] = km_at(t[~hi], e[~hi], h), km_at(t[hi], e[hi], h)
        if hi.sum() >= 5 and (~hi).sum() >= 5 and e.sum() >= 5:
            r["logHR"], r["se"], r["HR"], r["p"] = cox_hr(pd.DataFrame({"T": t, "E": e, "high": hi.astype(int)}), "high")
        rows.append(r)
        pooled_rows.append(pd.DataFrame({"cohort": g, "T": t, "E": e, "high": hi.astype(int)}))
    R = pd.DataFrame(rows)
    allp = pd.concat(pooled_rows, ignore_index=True)
    allp.to_csv(OUT / "stageI_patients.csv", index=False)
    q = R.dropna(subset=["logHR"])
    meta = mv.dl_pool(q["logHR"], q["se"])
    strat = CoxPHFitter().fit(allp[["T", "E", "high", "cohort"]], "T", "E", strata=["cohort"]).summary.loc["high"]
    out = {"cutpoint": CUT, "per_cohort": rows,
           "pooled_HR": {"HR": float(np.exp(meta["pooled"])), "ci95": [float(np.exp(x)) for x in meta["ci95"]], "I2": meta["I2"]},
           "stratified_HR": {"HR": float(strat["exp(coef)"]), "ci95": [float(strat["exp(coef) lower 95%"]), float(strat["exp(coef) upper 95%"])], "p": float(strat["p"])},
           "pooled_OS": {f"OS{y}y_{grp}": km_at(allp["T"][allp["high"] == hv].to_numpy(), allp["E"][allp["high"] == hv].to_numpy(), y * 12.0)
                         for y in (3, 5) for grp, hv in (("low", 0), ("high", 1))},
           "n_total": int(len(allp)), "n_high": int(allp["high"].sum())}
    print(f"\n=== A. STAGE I RISK GROUPS (module score; cutpoint fixed in GSE68465 at its stage I 67th percentile) ===")
    for r in rows:
        hr = f"HR {r['HR']:.2f} (p={r['p']:.3g})" if "HR" in r and not pd.isna(r.get("HR")) else "HR n/a"
        print(f"  {r['cohort']:9s} stage I n={r['n_stageI']:3d} deaths={r['deaths']:3d} high-risk {r['n_high']:3d} | "
              f"5-y OS low {r['OS5y_low']:.2f} vs high {r['OS5y_high']:.2f} | {hr}")
    print(f"  POOLED {out['n_total']} stage I patients ({out['n_high']} high risk): 5-y OS low {out['pooled_OS']['OS5y_low']:.2f} vs "
          f"high {out['pooled_OS']['OS5y_high']:.2f}; 3-y {out['pooled_OS']['OS3y_low']:.2f} vs {out['pooled_OS']['OS3y_high']:.2f}")
    print(f"  pooled HR {out['pooled_HR']['HR']:.2f} [{out['pooled_HR']['ci95'][0]:.2f}, {out['pooled_HR']['ci95'][1]:.2f}] I2 {out['pooled_HR']['I2']:.0f}% | "
          f"stratified Cox HR {out['stratified_HR']['HR']:.2f} [{out['stratified_HR']['ci95'][0]:.2f}, {out['stratified_HR']['ci95'][1]:.2f}] p={out['stratified_HR']['p']:.2g}")
    return out


def net_benefit(t, e, risk, h, pt):
    sel = risk >= pt
    if sel.sum() == 0:
        return 0.0
    S = km_at(t[sel], e[sel], h)
    return float((1 - S) * sel.mean() - S * sel.mean() * pt / (1 - pt))


def part_b(h=36.0):
    res = {k: {pt: [] for pt in THS} for k in ("M1", "M3", "all")}
    ws = []
    for g in mv.PRIMARY:
        df = mv.EXT[g]["df"]
        s1 = (df["stage"] == 1).to_numpy()
        t, e = df["time"].to_numpy(float)[s1], df["event"].to_numpy(int)[s1]
        if s1.sum() < 30 or e.sum() < 10:
            continue
        ws.append(s1.sum())
        Sall = km_at(t, e, h)
        for k in ("M1", "M3"):
            lp = P[g][k][s1]
            bh = rc.breslow(lp, t, e)
            risk = 1 - rc.surv_prob(bh, lp, h)[:, 0]
            for pt in THS:
                res[k][pt].append(net_benefit(t, e, risk, h, pt))
        for pt in THS:
            res["all"][pt].append(float((1 - Sall) - Sall * pt / (1 - pt)))
    w = np.array(ws, float)
    out = {k: {str(pt): float(np.sum(w * np.array(v)) / w.sum()) for pt, v in d.items()} for k, d in res.items()}
    print(f"\n=== B. DECISION CURVES, stage I, 3-year death (n-weighted over {len(ws)} cohorts; net benefit per 100 patients) ===")
    print("  threshold   treat-all   clinical   clinical+modules   gain")
    for pt in THS:
        a, m1, m3 = out["all"][str(pt)], out["M1"][str(pt)], out["M3"][str(pt)]
        print(f"  {pt:8.0%}   {100 * a:9.2f}   {100 * m1:8.2f}   {100 * m3:16.2f}   {100 * (m3 - m1):+5.2f}")
    return out


DPM = 30.4375
YES = {"y", "yes", "relapsed", "relapse", "recurrence", "recurred", "1", "1.0", "true", "event"}
NO = {"n", "no", "not relapsed", "no relapse", "no recurrence", "none", "0", "0.0", "false", "no event", "censored"}
UNKNOWN = {"not known", "unknown", "na", "n/a", "nk", "not available", "nan", "", "missing", "--"}
KEY = re.compile(r"relapse|recur|disease.?free|\bdfs\b|\brfs\b", re.I)


def col(df, prefix):
    hits = [c for c in df.columns if c.lower().startswith(prefix.lower())]
    if not hits:
        raise KeyError(f"no column starting with '{prefix}'")
    return df[hits[0]]


def rfs_frame(g):
    """Find the recurrence event and time columns by name and content; report what was used."""
    raw = pd.read_csv(EXTRAW / f"{g}_clinical_raw.csv", dtype=str).set_index("sample_id")
    cand = [c for c in raw.columns if KEY.search(c)]
    ev_col = tm_col = None
    for c in cand:
        v = raw[c].dropna().str.strip().str.lower()
        v = v[~v.isin(UNKNOWN)]
        if len(v) and v.isin(YES | NO).mean() > 0.8 and v.nunique() >= 2 and ev_col is None:
            ev_col = c
    for c in cand:
        if c == ev_col:
            continue
        v = raw[c].dropna()
        v = v[~v.str.strip().str.lower().isin(UNKNOWN)]
        if len(v) and pd.to_numeric(v, errors="coerce").notna().mean() > 0.8 and tm_col is None:
            tm_col = c
    date_col = None
    if tm_col is None:
        for c in cand:
            v = raw[c].dropna()
            if c != ev_col and len(v) and pd.to_datetime(v, errors="coerce").notna().mean() > 0.8:
                date_col = c
                break
    if ev_col is None or (tm_col is None and date_col is None):
        raise KeyError(f"recurrence columns not identified; candidates: "
                       + "; ".join(f"{c}: {raw[c].value_counts(dropna=False).head(6).to_dict()}" for c in cand))
    e = raw[ev_col].str.strip().str.lower()
    E = pd.Series(np.where(e.isin(YES), 1.0, np.where(e.isin(NO), 0.0, np.nan)), index=raw.index)
    if tm_col is not None:
        T = pd.to_numeric(raw[tm_col], errors="coerce")
        nm = tm_col.lower()
        T = T / DPM if "day" in nm else T * 12.0 if "year" in nm else T
        used = f"event '{ev_col}', time '{tm_col}'"
    else:
        surg = pd.to_datetime(col(raw, "date of surgery"), errors="coerce")
        T = (pd.to_datetime(raw[date_col], errors="coerce") - surg).dt.days / DPM
        used = f"event '{ev_col}', time = '{date_col}' minus date of surgery"
    return pd.DataFrame({"T": T, "E": E}), used


def part_c():
    rows = []
    print("\n=== C. RECURRENCE-FREE SURVIVAL (models trained for overall survival) ===")
    for g in ["GSE31210", "GSE30219", "GSE41271", "GSE37745"]:
        try:
            df = mv.EXT[g]["df"]
            fr, used = rfs_frame(g)
            fr = fr.reindex(df["sample_id"].astype(str))
            print(f"  {g}: {used}")
            ok = (fr["T"] > 0) & fr["E"].isin([0, 1])
            ok = ok.to_numpy()
            t, e = fr["T"].to_numpy(float)[ok], fr["E"].to_numpy(int)[ok]
            r = {"cohort": g, "n": int(ok.sum()), "recurrences": int(e.sum()), "columns": used}
            if ok.sum() < 30 or e.sum() < 10:
                print(f"  {g}: too few patients/recurrences ({int(ok.sum())}/{int(e.sum())}), skipped")
                continue
            for k in ("M1", "M2", "M3", "M4"):
                r[f"C_{k}"] = rc.harrell(t, e, P[g][k][ok])
            for k in ("M2", "M3", "M4"):
                se, ci = mv.boot_diff(t, e, P[g]["M1"][ok], P[g][k][ok])
                r[f"d_{k}"], r[f"se_{k}"], r[f"ci_{k}"] = r[f"C_{k}"] - r["C_M1"], se, ci
            rows.append(r)
        except Exception as ex:
            print(f"  {g}: RFS not available ({ex!r})")
    for r in rows:
        print(f"  {r['cohort']:9s} n={r['n']:3d} recurrences={r['recurrences']:3d} | clin {r['C_M1']:.3f} | genes {r['d_M2']:+.3f} "
              f"[{r['ci_M2'][0]:+.3f},{r['ci_M2'][1]:+.3f}] | modules {r['d_M3']:+.3f} [{r['ci_M3'][0]:+.3f},{r['ci_M3'][1]:+.3f}] | "
              f"combined {r['d_M4']:+.3f} [{r['ci_M4'][0]:+.3f},{r['ci_M4'][1]:+.3f}]")
    pooled = {}
    if len(rows) >= 2:
        R = pd.DataFrame(rows)
        for k, lab in (("M2", "genes"), ("M3", "modules"), ("M4", "combined")):
            pooled[lab] = mv.dl_pool(R[f"d_{k}"], R[f"se_{k}"])
            v = pooled[lab]
            print(f"  pooled {lab:9s} vs clinical {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] I2 {v['I2']:.0f}% k={v['k']}")
    return {"per_cohort": rows, "pooled": pooled}


def chemo_vector(g, df):
    if g == "GSE14814":
        return df["trial_arm_chemo"].to_numpy(float), "randomised"
    if g == "GSE37745":
        return df["adjuvant"].to_numpy(float), "observational"
    if g == "GSE41271":
        a = pd.read_csv(EXTRAW / "GSE41271_clinical_raw.csv", dtype=str)
        b = pd.read_csv(EXTRAW / "GSE42127_clinical_raw.csv", dtype=str)
        a["id"] = a["title"].str.extract(r"(\d+)-T")[0]
        b["id"] = b["title"].str.extract(r"(\d+)-T")[0]
        m = dict(zip(b["id"], col(b, "had_adjuvant_chemo").str.strip().str.upper().map({"TRUE": 1.0, "FALSE": 0.0})))
        s2id = dict(zip(a["sample_id"].astype(str), a["id"]))
        return np.array([m.get(s2id.get(s), np.nan) for s in df["sample_id"].astype(str)], float), "observational (recovered from GSE42127)"
    raise KeyError(g)


def part_d():
    out, logs = {}, {"M3": [], "M2": []}
    print("\n=== D. ADJUVANT CHEMOTHERAPY (exploratory) ===")
    for g in ["GSE14814", "GSE41271", "GSE37745"]:
        try:
            df = mv.EXT[g]["df"]
            chemo, design = chemo_vector(g, df)
            ok = ~np.isnan(chemo)
            for k in ("M3", "M2"):
                z = (P[g][k] - P[g][k][ok].mean()) / P[g][k][ok].std()
                d = pd.DataFrame({"T": df["time"].to_numpy(float), "E": df["event"].to_numpy(int), "chemo": chemo,
                                  "risk": z, "chemo_x_risk": chemo * z,
                                  "st2": (df["stage"] == 2).astype(float).to_numpy(), "st3": (df["stage"] == 3).astype(float).to_numpy()})[ok]
                adj = [] if design == "randomised" else [c for c in ("st2", "st3") if d[c].sum() > 0]
                d2 = d[["T", "E", "chemo", "risk", "chemo_x_risk", *adj]]
                s = CoxPHFitter().fit(d2, "T", "E").summary.loc["chemo_x_risk"]
                hi = d["risk"] > d["risk"].median()
                eff = {}
                for grp, lab in ((hi, "high"), (~hi, "low")):
                    try:
                        sub = d.loc[grp]
                        adj_g = [c for c in adj if 0 < sub[c].sum() < len(sub) - 1]
                        ss = CoxPHFitter(penalizer=1e-4).fit(sub[["T", "E", "chemo", *adj_g]], "T", "E").summary.loc["chemo"]
                        eff[lab] = (float(ss["exp(coef)"]), float(ss["p"]))
                    except Exception:
                        eff[lab] = (np.nan, np.nan)
                out[f"{g}_{k}"] = {"design": design, "n": int(ok.sum()), "treated": int(np.nansum(chemo)),
                                   "interaction_HR": float(s["exp(coef)"]), "p": float(s["p"]), "chemo_HR_high": eff["high"], "chemo_HR_low": eff["low"]}
                logs[k].append((float(s["coef"]), float(s["se(coef)"])))
                print(f"  {g:9s} {k} ({design}) n={int(ok.sum())} treated={int(np.nansum(chemo))}: chemo HR high-risk {eff['high'][0]:.2f} (p={eff['high'][1]:.2g}), "
                      f"low-risk {eff['low'][0]:.2f} (p={eff['low'][1]:.2g}); interaction HR {s['exp(coef)']:.2f} p={s['p']:.3g}")
        except Exception as ex:
            print(f"  {g}: skipped ({ex!r})")
    for k, v in logs.items():
        if len(v) >= 2:
            m = mv.dl_pool([x[0] for x in v], [x[1] for x in v])
            out[f"pooled_interaction_{k}"] = {"HR": float(np.exp(m["pooled"])), "ci95": [float(np.exp(x)) for x in m["ci95"]], "I2": m["I2"], "k": m["k"]}
            print(f"  pooled risk x chemo interaction ({k}): HR {np.exp(m['pooled']):.2f} [{np.exp(m['ci95'][0]):.2f}, {np.exp(m['ci95'][1]):.2f}] "
                  f"I2 {m['I2']:.0f}% k={m['k']}  (HR < 1 = more chemotherapy benefit at higher risk)")
    return out


if __name__ == "__main__":
    res = {}
    for name, fn in (("A_stageI_groups", part_a), ("B_decision_curves", part_b), ("C_recurrence", part_c), ("D_chemotherapy", part_d)):
        try:
            res[name] = fn()
        except Exception as ex:
            print(f"\n{name}: ERROR {ex!r}")
            traceback.print_exc(limit=2)
    json.dump(res, open(OUT / "summary.json", "w"), indent=2, default=float)
    print(f"\nSaved to {OUT.resolve()}")
