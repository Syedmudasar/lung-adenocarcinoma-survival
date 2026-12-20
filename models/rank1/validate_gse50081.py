"""
Second frozen external validation: GSE50081 (GPL570), lung adenocarcinoma only.

The plan below is written to disk BEFORE any outcome is looked at. Nothing from the model is
refitted or retuned: coefficients, scalers, baseline hazards and risk cutpoints are read from
outputs/rank1_results/frozen_model/. Genes are built exactly as for GSE68465 (same probe-to-gene
mapping, median of probes per gene), then z-scored within this cohort.

Usage (from HCAF_Project):  python models/rank1/validate_gse50081.py
"""
import gzip
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc
from make_figures import km_figure, FIG

warnings.simplefilter("ignore")
GSE = "GSE50081"
MATRIX = Path(f"data/external/{GSE}_series_matrix.txt.gz")
MAPPING = Path("data/geo_metadata/annotation/gse68465_probe_gene_mapping.csv")
PROBES_2000 = Path("outputs/gse68465_survival_inputs/expression_2000_probes.csv")
FM = Path("outputs/rank1_results/frozen_model")
OUT = Path("outputs/rank1_results/external_gse50081")
OUT.mkdir(parents=True, exist_ok=True)
TAU, HORIZONS, CAL_H = 36.0, [12.0, 36.0, 60.0], 36.0
IBS_GRID = np.linspace(6.0, 36.0, 31)
N_BOOT = 1000

PLAN = {
    "cohort": GSE, "population": "histology == 'adenocarcinoma' exactly (other labels excluded)",
    "endpoint": "overall survival; 'survival time' in years converted to months (x12); status dead = event",
    "clinical": "age (years), female = sex 'F', pT = t-stage (1-3), pN = n-stage (0-1), M0 for all",
    "genes": "same GPL96 probe-to-gene rules as build_gene_expression.py, restricted to the 2,000 model probes; "
             "median per gene; log2(x+1) only if the 99th percentile of values exceeds 100; z-score within cohort",
    "model": "frozen Rank 1 model, no refitting; clinical-only comparator = frozen clinical-only model",
    "primary_metric": "Harrell C difference (clin+genes minus clinical-only), paired bootstrap 1000",
    "secondary": "Uno C (tau 36 m), td-AUC 12/36/60 m, IBS 6-36 m, calibration at 36 m, LRT and HR per SD of the gene score, "
                 "KM by frozen GSE68465 tertile cutpoints",
}
(OUT / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))


def read_matrix(path, wanted):
    """Clinical characteristics + expression rows for the wanted probes only."""
    chars, gsm, rows = [], None, {}
    in_table = header = False
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            parts = [p.strip('"') for p in line.split("\t")]
            if in_table:
                if not header:
                    header = True
                    continue
                if parts[0] in wanted:
                    rows[parts[0]] = pd.to_numeric(pd.Series(parts[1:]), errors="coerce").to_numpy()
                continue
            if parts[0] == "!Sample_geo_accession":
                gsm = parts[1:]
            elif parts[0] == "!Sample_characteristics_ch1":
                chars.append(parts[1:])
    clin = [{} for _ in gsm]
    for vals in chars:
        for i, v in enumerate(vals):
            if ":" in v:
                k, x = v.split(":", 1)
                clin[i][k.strip().lower()] = x.strip()
    clin = pd.DataFrame(clin)
    clin.insert(0, "sample_id", gsm)
    expr = pd.DataFrame(rows, index=gsm)
    return clin, expr


def probe_to_gene():
    m = pd.read_csv(MAPPING, dtype=str).fillna("")
    m["gene_symbol"] = m["gene_symbol"].str.strip()
    v = m[m["mapped"].astype(str).str.lower().eq("true") & m["gene_symbol"].ne("")
          & ~m["gene_symbol"].str.contains(r"///", regex=True) & ~m["probe_id"].str.startswith("AFFX-")]
    return dict(zip(v.drop_duplicates("probe_id")["probe_id"], v.drop_duplicates("probe_id")["gene_symbol"]))


def bootstrap(t, e, a, b, bh_a, bh_b):
    rng = np.random.default_rng(0)
    out = {k: [] for k in ["harrell_C", "uno_C_tau36", "tdAUC_36m", "IBS_6_36m"]}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        ti, ei = t[i], e[i]
        c = rc._km_censoring(ti, ei)
        out["harrell_C"].append(rc.harrell(ti, ei, b[i]) - rc.harrell(ti, ei, a[i]))
        out["uno_C_tau36"].append(rc.uno_c(ti, ei, b[i], TAU, c) - rc.uno_c(ti, ei, a[i], TAU, c))
        out["tdAUC_36m"].append(rc.td_auc(ti, ei, b[i], 36.0, c) - rc.td_auc(ti, ei, a[i], 36.0, c))
        out["IBS_6_36m"].append(rc.ibs(ti, ei, bh_b, b[i], IBS_GRID, c) - rc.ibs(ti, ei, bh_a, a[i], IBS_GRID, c))
    return {k: {"ci95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
                "frac_above_0": float(np.mean(np.array(v) > 0))} for k, v in out.items()}


def metrics(t, e, lp, bh):
    c = rc._km_censoring(t, e)
    out = {"harrell_C": rc.harrell(t, e, lp), "uno_C_tau36": rc.uno_c(t, e, lp, TAU, c)}
    for h in HORIZONS:
        out[f"tdAUC_{int(h)}m"] = rc.td_auc(t, e, lp, h, c)
    out["IBS_6_36m"] = rc.ibs(t, e, bh, lp, IBS_GRID, c)
    cal = rc.calibration(t, e, lp, bh, CAL_H)
    out.update({"cal_slope": cal["slope"], "cal_slope_ci95": cal["slope_ci95"],
                "cal_mean_pred_36m": cal["mean_predicted_risk"], "cal_obs_KM_36m": cal["observed_risk_KM"]})
    return out


if __name__ == "__main__":
    coef = pd.read_csv(FM / "coefficients.csv")
    spec = json.loads((FM / "model_spec.json").read_text())
    genes = coef["feature"].tolist()[rc.NCLIN:]
    p2g = probe_to_gene()
    model_probes = [c for c in pd.read_csv(PROBES_2000, nrows=0).columns if c != "sample_id"]
    wanted = {p for p in model_probes if p2g.get(p) in set(genes)}
    clin, expr = read_matrix(MATRIX, wanted)

    # population and outcome (pre-specified)
    keep = clin["histology"].str.strip().str.lower().eq("adenocarcinoma")
    clin, expr = clin[keep].reset_index(drop=True), expr.loc[clin.loc[keep, "sample_id"]].reset_index(drop=True)
    df = pd.DataFrame({
        "time": pd.to_numeric(clin["survival time"], errors="coerce") * 12.0,
        "event": clin["status"].str.strip().str.lower().eq("dead").astype(int),
        "age": pd.to_numeric(clin["age"], errors="coerce"),
        "female": clin["sex"].str.strip().str.upper().eq("F").astype(float),
        "pT": pd.to_numeric(clin["t-stage"], errors="coerce"),
        "pN": pd.to_numeric(clin["n-stage"], errors="coerce").clip(upper=2),
    })
    ok = (df["time"] > 0) & df["pT"].notna() & df["pN"].notna()
    df, expr = df[ok].reset_index(drop=True), expr[ok.to_numpy()].reset_index(drop=True)

    # genes: same aggregation as GSE68465, optional log2, within-cohort z
    vals = expr.to_numpy(float)
    logged = bool(np.nanpercentile(vals, 99) > 100)
    if logged:
        expr = np.log2(expr.clip(lower=0) + 1)
    long = expr.melt(ignore_index=False, var_name="probe", value_name="x").reset_index()
    long["gene"] = long["probe"].map(p2g)
    G = long.groupby(["index", "gene"])["x"].median().unstack("gene").reindex(columns=genes)
    missing_genes = int(G.isna().all().sum())
    Z = rc.within_cohort_z(G)

    s = spec["scalers"]
    a = (df["age"].fillna(s["age_fill"]) - s["age_mean"]) / s["age_sd"]
    Xc = np.column_stack([a, df["female"], df["pT"] == 2, df["pT"] == 3, df["pT"] == 4,
                          df["pN"] == 1, df["pN"] == 2]).astype(float)
    X = np.hstack([Xc, Z])
    lp_f = X @ coef["beta_clin_plus_genes"].to_numpy()
    lp_c = X @ coef["beta_clinical_only"].to_numpy()
    lp_g = Z @ coef["beta_clin_plus_genes"].to_numpy()[rc.NCLIN:]
    bhf = pd.read_csv(FM / "baseline_hazard_full.csv"); bhf = (bhf.iloc[:, 0].to_numpy(), bhf.iloc[:, 1].to_numpy())
    bhc = pd.read_csv(FM / "baseline_hazard_clinical.csv"); bhc = (bhc.iloc[:, 0].to_numpy(), bhc.iloc[:, 1].to_numpy())
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)

    res = {"n": int(len(t)), "events": int(e.sum()), "median_followup_months": float(np.median(t)),
           "values_log2_transformed": logged, "model_genes_missing": missing_genes,
           "model_probes_found": int(expr.shape[1]),
           "clin_plus_genes": metrics(t, e, lp_f, bhf), "clinical_only": metrics(t, e, lp_c, bhc)}
    res["gene_score_added"] = rc.lrt_added(t, e, lp_c, lp_g)
    res["paired_bootstrap_full_minus_clin"] = bootstrap(t, e, lp_c, lp_f, bhc, bhf)
    grp = rc.risk_groups(lp_f, np.array(spec["risk_tertile_cutpoints"]))
    res["km"] = km_figure(t, e, grp, "GSE50081 adenocarcinoma: frozen model, GSE68465 cutpoints", 60, 12, "fig_km_gse50081")
    res["km"]["n_per_group"] = np.bincount(grp, minlength=3).tolist()
    res["km"]["events_per_group"] = [int(e[grp == k].sum()) for k in range(3)]
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    pd.DataFrame({"time_months": t, "event": e, "lp_clin_plus_genes": lp_f, "lp_clinical_only": lp_c,
                  "risk_group": grp}).to_csv(OUT / "risk_scores.csv", index=False)

    f, c, b = res["clin_plus_genes"], res["clinical_only"], res["paired_bootstrap_full_minus_clin"]
    print(f"=== {GSE} adenocarcinoma, frozen model: n={res['n']}, events={res['events']}, "
          f"median follow-up {res['median_followup_months']:.1f} months ===")
    print(f"  probes found {res['model_probes_found']}, model genes missing {missing_genes}, log2 applied: {logged}")
    for k in ["harrell_C", "uno_C_tau36", "tdAUC_12m", "tdAUC_36m", "tdAUC_60m", "IBS_6_36m", "cal_slope"]:
        line = f"  {k:12s} clinical {c[k]:.4f} | +genes {f[k]:.4f}"
        if k in b:
            line += f" | diff {f[k] - c[k]:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]"
        print(line)
    print(f"  calibration at 36 m (+genes): mean predicted {f['cal_mean_pred_36m']:.3f} vs observed {f['cal_obs_KM_36m']:.3f}")
    g = res["gene_score_added"]
    print(f"  gene score: LRT chi2 {g['lrt_chi2']:.2f}, p={g['lrt_p']:.3g}; HR per SD {g['gene_HR_per_SD']:.2f} "
          f"({g['gene_HR_ci95'][0]:.2f}-{g['gene_HR_ci95'][1]:.2f})")
    print(f"  KM tertiles n={res['km']['n_per_group']} events={res['km']['events_per_group']} "
          f"log-rank p={res['km']['logrank_p']:.3g}; HR high vs low {res['km']['HR_high_vs_low'][0]:.2f}")
    print(f"Saved to {OUT.resolve()} and {FIG.resolve()}/fig_km_gse50081.png")
