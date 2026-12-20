"""
Step 2b: benchmark published lung adenocarcinoma signatures against the frozen Rank 1 model.

Signatures (genes present in all three cohorts are used; missing genes are reported):
  kratz_refit      Kratz 2012, 11 target genes relative to 3 reference genes (ESD, TBP, YAP1); weights refit
                   with OUR pipeline (clinical unpenalized + ridge genes, lambda by repeated 5x3 CV), as in the
                   original paper (L2-penalized Cox). Original qPCR weights do not transfer to arrays/RNA-seq.
  oracle_refit     ORACLE genes (20 of 23 named in the papers), weights refit with our pipeline.
  oracle_published ORACLE with published coefficients  -> only if data/signatures/oracle_supp_table5.csv exists
                   (columns Gene.Symbol, Model.Coefficient), applied to log2 expression.
  ips_published    Li 2017 immune gene-pair signature -> only if data/signatures/ips_li2017.csv exists
                   (columns IRG1, IRG2, Coef); a pair scores 1 if IRG1 < IRG2 within the tumour.
For published-weight signatures, the combined model = Cox on [frozen clinical score, z(signature)] fitted on
GSE68465. Every model is frozen before external use; TCGA-LUAD (stage IV excluded) and GSE50081 are touched once.

Random-signature control (Venet et al. 2011): for each refit signature and for our 869-gene model, 1,000 random
gene sets of the same size, drawn from genes measured in all three cohorts, are put through the identical
pipeline (lambda fixed at the real set's value); the real set's external C is ranked among them.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/benchmark_signatures.py [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time as _time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc

warnings.simplefilter("ignore")
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
N_RANDOM = int(os.environ.get("N_RANDOM", "1000"))
N_BOOT = 1000
TAU = 36.0
LAMBDAS = [1.0, 10.0, 100.0, 1000.0]
FULL = Path("data/full_matrices")
SIG = Path("data/signatures")
FM = Path("outputs/rank1_results/frozen_model")
OUT = Path("outputs/signature_benchmark")
OUT.mkdir(parents=True, exist_ok=True)

KRATZ_TARGETS = ["BAG1", "BRCA1", "CDC6", "CDK2AP1", "ERBB3", "FUT3", "IL11", "LCK", "RND3", "SH3BGR", "WNT3A"]
KRATZ_REFS = ["ESD", "TBP", "YAP1"]
ORACLE_NAMED = ["ASPM", "CDCA4", "FURIN", "GOLGA8A", "ITGA6", "JAG1", "LRP12", "MAFF", "MRPS17", "PLK1", "PNP",
                "PPP1R13L", "PRKCA", "PTTG1", "PYGB", "SCPEP1", "SLC46A3", "SNX7", "TPBG", "XBP1"]

PLAN = {
    "signatures": ["kratz_refit", "oracle_refit", "oracle_published (if table present)", "ips_published (if table present)"],
    "development": "GSE68465 only (439 patients); refit weights and combined-model weights are fitted there and frozen",
    "external": "TCGA-LUAD primary (stage IV excluded) and GSE50081 adenocarcinoma; each frozen score applied once; "
                "genes z-scored within each cohort, as for the main model",
    "metrics": "Harrell C and Uno C (tau 36 m) of the signature alone and of clinical + signature; paired bootstrap (1,000) "
               "of the C difference vs clinical and vs our frozen model; HR per SD and LRT of the signature added to the "
               "clinical score; LRT of OUR gene score added to clinical + signature",
    "random_control": f"{N_RANDOM} random gene sets per signature size (and 869 for our model) from genes measured in all "
                      "cohorts, same pipeline with lambda fixed at the real set's tuned value; percentile of the real "
                      "set's external C among random sets",
    "interpretation_rule": "A published signature is called better than our model in a cohort only if its clinical + "
                           "signature C exceeds ours with the 95% bootstrap CI of the difference excluding 0.",
}
(OUT / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))

# ------------------------------------------------------------------ data
GSE, G_OLD, _ = rc.load_gse(Path("outputs/gse68465_survival_inputs"))
T_DEV, E_DEV = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)
COEF = pd.read_csv(FM / "coefficients.csv")
SPEC = json.loads((FM / "model_spec.json").read_text())
G869 = COEF["feature"].tolist()[rc.NCLIN:]
B_FULL, B_CLIN = COEF["beta_clin_plus_genes"].to_numpy(), COEF["beta_clinical_only"].to_numpy()

TC, TC_G869, _ = rc.load_tcga("outputs/tcga_luad_validation_clinical.csv", os.environ["TCGA"], G869)
TC_MASK = (TC["pT"].notna() & TC["pN"].notna() & (TC["time"] > 0) & TC["event"].notna() & ~TC["stage4"]).to_numpy()

F68 = pd.read_csv(FULL / "gse68465_genes_full.csv.gz").set_index("sample_id").reindex(GSE["sample_id"].astype(str))
FTC = pd.read_csv(FULL / "tcga_luad_genes_full_log1p.csv.gz").drop_duplicates("patient_id").set_index("patient_id")
FTC = FTC.drop(columns=["case_id"], errors="ignore") / np.log(2)               # natural log1p -> log2(TPM+1)
FTC = FTC.reindex(TC["patient_id"].astype(str).str[:12])
F50_ALL = pd.read_csv(FULL / "gse50081_genes_full.csv.gz").set_index("sample_id")


def frozen_clin(df):
    s = SPEC["scalers"]
    a = (df["age"].fillna(s["age_fill"]) - s["age_mean"]) / s["age_sd"]
    return np.column_stack([a, df["female"], df["pT"] == 2, df["pT"] == 3, df["pT"] == 4,
                            df["pN"] == 1, df["pN"] == 2]).astype(float)


def gse50081_cohort():
    """Clinical frame + the 869 model genes built exactly as in validate_gse50081.py (2,000 probes)."""
    from validate_gse50081 import read_matrix, probe_to_gene, PROBES_2000
    p2g = probe_to_gene()
    probes = [c for c in pd.read_csv(PROBES_2000, nrows=0).columns if c != "sample_id"]
    clin, expr = read_matrix(Path("data/external/GSE50081_series_matrix.txt.gz"), {q for q in probes if p2g.get(q) in set(G869)})
    keep = clin["histology"].str.strip().str.lower().eq("adenocarcinoma")
    clin, expr = clin[keep].reset_index(drop=True), expr.loc[clin.loc[keep, "sample_id"]].reset_index(drop=True)
    df = pd.DataFrame({"sample_id": clin["sample_id"],
                       "time": pd.to_numeric(clin["survival time"], errors="coerce") * 12.0,
                       "event": clin["status"].str.strip().str.lower().eq("dead").astype(int),
                       "age": pd.to_numeric(clin["age"], errors="coerce"),
                       "female": clin["sex"].str.strip().str.upper().eq("F").astype(float),
                       "pT": pd.to_numeric(clin["t-stage"], errors="coerce"),
                       "pN": pd.to_numeric(clin["n-stage"], errors="coerce").clip(upper=2)})
    ok = (df["time"] > 0) & df["pT"].notna() & df["pN"].notna()
    df, expr = df[ok].reset_index(drop=True), expr[ok.to_numpy()].reset_index(drop=True)
    if np.nanpercentile(expr.to_numpy(float), 99) > 100:
        expr = np.log2(expr.clip(lower=0) + 1)
    long = expr.melt(ignore_index=False, var_name="probe", value_name="x").reset_index()
    long["gene"] = long["probe"].map(p2g)
    G = long.groupby(["index", "gene"])["x"].median().unstack("gene").reindex(columns=G869)
    return df, G


G5DF, G5_869 = gse50081_cohort()
F50 = F50_ALL.reindex(G5DF["sample_id"].astype(str))

COHORTS = {
    "TCGA-LUAD": {"df": TC[TC_MASK].reset_index(drop=True), "G869": TC_G869[TC_MASK].reset_index(drop=True),
                  "F": FTC[TC_MASK].reset_index(drop=True)},
    "GSE50081": {"df": G5DF, "G869": G5_869, "F": F50.reset_index(drop=True)},
}
for c in COHORTS.values():
    c["t"], c["e"] = c["df"]["time"].to_numpy(float), c["df"]["event"].to_numpy(int)
    Xc = frozen_clin(c["df"])
    c["clin_lp"] = Xc @ B_CLIN[:rc.NCLIN]
    Z = rc.within_cohort_z(c["G869"])
    c["ours_lp"] = np.hstack([Xc, Z]) @ B_FULL
    c["ours_gene_lp"] = Z @ B_FULL[rc.NCLIN:]

COMMON = sorted(set(F68.columns) & set(FTC.columns) & set(F50.columns))
DEV_CLIN_LP = frozen_clin(GSE) @ B_CLIN[:rc.NCLIN]


# ------------------------------------------------------------------ helpers
def gene_block(F, genes, refs=None):
    X = F.reindex(columns=genes).astype(float)
    if refs:
        X = X.sub(F.reindex(columns=refs).astype(float).mean(axis=1), axis=0)   # relative expression (as qPCR)
    return X


def tune_lambda(Xdev):
    """lambda for clinical (unpenalized) + genes (ridge) by repeated 5x3 CV on GSE68465 (as the main model)."""
    sc = {l: [] for l in LAMBDAS}
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(np.zeros(len(E_DEV)), E_DEV):
        p = rc.Prep().fit(GSE.iloc[tr], Xdev.iloc[tr])
        Xa, Xb = p.full(GSE.iloc[tr], Xdev.iloc[tr]), p.full(GSE.iloc[te], Xdev.iloc[te])
        for l in LAMBDAS:
            b, _ = rc.fit_model(Xa, T_DEV[tr], E_DEV[tr], l)
            sc[l].append(rc.harrell(T_DEV[te], E_DEV[te], Xb @ b))
    return max(LAMBDAS, key=lambda l: (np.mean(sc[l]), l))


def fit_pipeline(genes, lam, refs=None):
    """Our pipeline on a gene set: Prep on GSE68465, clinical unpenalized + ridge genes, frozen; external scores."""
    Xdev = gene_block(F68, genes, refs)
    p = rc.Prep().fit(GSE, Xdev)
    beta, _ = rc.fit_model(p.full(GSE, Xdev), T_DEV, E_DEV, lam)
    out = {}
    for name, c in COHORTS.items():
        Z = rc.within_cohort_z(gene_block(c["F"], genes, refs))
        Xc = p.clin(c["df"])
        out[name] = {"combined": np.hstack([Xc, Z]) @ beta, "alone": Z @ beta[rc.NCLIN:]}
    return out


def fit_weighted(score_fn):
    """Published-weight score: combined = Cox on [frozen clinical lp, z(score)] fitted on GSE68465."""
    s_dev = score_fn(F68)
    mu, sd = np.nanmean(s_dev), np.nanstd(s_dev) or 1.0
    w, _ = rc.fit_cox(np.c_[DEV_CLIN_LP, (s_dev - mu) / sd], T_DEV, E_DEV, np.full(2, 1e-3))
    out = {}
    for name, c in COHORTS.items():
        s = score_fn(c["F"])
        z = (s - np.nanmean(s)) / (np.nanstd(s) or 1.0)
        out[name] = {"combined": w[0] * c["clin_lp"] + w[1] * z, "alone": z}
    return out, w


def boot_diff(t, e, a, b):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        d.append(rc.harrell(t[i], e[i], b[i]) - rc.harrell(t[i], e[i], a[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate(name, preds):
    res = {}
    for cname, c in COHORTS.items():
        t, e = c["t"], c["e"]
        comb, alone = preds[cname]["combined"], preds[cname]["alone"]
        r = {"C_alone": rc.harrell(t, e, alone), "Uno36_alone": rc.uno_c(t, e, alone, TAU),
             "C_combined": rc.harrell(t, e, comb), "Uno36_combined": rc.uno_c(t, e, comb, TAU),
             "diff_vs_clinical": rc.harrell(t, e, comb) - rc.harrell(t, e, c["clin_lp"]),
             "diff_vs_clinical_ci95": boot_diff(t, e, c["clin_lp"], comb),
             "diff_vs_ours": rc.harrell(t, e, comb) - rc.harrell(t, e, c["ours_lp"]),
             "diff_vs_ours_ci95": boot_diff(t, e, c["ours_lp"], comb)}
        r["added_to_clinical"] = rc.lrt_added(t, e, c["clin_lp"], alone)
        r["ours_added_beyond_signature"] = rc.lrt_added(t, e, comb, c["ours_gene_lp"])
        res[cname] = r
    return res


def random_task(args):
    seed, size, lam, refs = args
    rng = np.random.default_rng(seed)
    pool = [g for g in COMMON if not refs or g not in refs]
    genes = list(rng.choice(pool, size=size, replace=False))
    pr = fit_pipeline(genes, lam, refs)
    return {c: rc.harrell(COHORTS[c]["t"], COHORTS[c]["e"], pr[c]["combined"]) for c in COHORTS}


if __name__ == "__main__":
    t0 = _time.time()
    print(f"cohorts: GSE68465 n={len(E_DEV)} | " + " | ".join(f"{k} n={len(v['t'])} events={int(v['e'].sum())}" for k, v in COHORTS.items()))
    print(f"genes measured in all three cohorts: {len(COMMON)}")
    for k, v in COHORTS.items():
        print(f"  check {k}: our frozen model C = {rc.harrell(v['t'], v['e'], v['ours_lp']):.4f} | clinical C = {rc.harrell(v['t'], v['e'], v['clin_lp']):.4f}")

    results, used, real_lams = {}, {}, {}
    # refit signatures
    for name, targets, refs in [("kratz_refit", KRATZ_TARGETS, KRATZ_REFS), ("oracle_refit", ORACLE_NAMED, None)]:
        genes = [g for g in targets if g in COMMON]
        refs_ok = [g for g in (refs or []) if g in COMMON] or None
        lam = tune_lambda(gene_block(F68, genes, refs_ok))
        real_lams[name] = (len(genes), lam, refs_ok)
        used[name] = {"genes_used": genes, "missing": [g for g in targets if g not in COMMON], "lambda": lam,
                      "reference_genes": refs_ok}
        results[name] = evaluate(name, fit_pipeline(genes, lam, refs_ok))
        print(f"  {name}: {len(genes)} genes (missing {used[name]['missing']}), lambda {lam}", flush=True)

    # published-weight signatures (optional)
    ot = SIG / "oracle_supp_table5.csv"
    if ot.exists():
        tab = pd.read_csv(ot)
        tab = tab[tab["Gene.Symbol"].isin(COMMON)]
        fn = lambda F: F.reindex(columns=tab["Gene.Symbol"]).astype(float).fillna(F.reindex(columns=tab["Gene.Symbol"]).median()).to_numpy() @ tab["Model.Coefficient"].to_numpy()
        pr, w = fit_weighted(fn)
        results["oracle_published"] = evaluate("oracle_published", pr)
        used["oracle_published"] = {"genes_used": tab["Gene.Symbol"].tolist(), "combined_weights": w.tolist()}
        print(f"  oracle_published: {len(tab)} genes", flush=True)
    else:
        print(f"  oracle_published: SKIPPED ({ot} not found)")
    it = SIG / "ips_li2017.csv"
    if it.exists():
        tab = pd.read_csv(it)
        tab = tab[tab["IRG1"].isin(COMMON) & tab["IRG2"].isin(COMMON)]
        def fn(F):
            a, b = F.reindex(columns=tab["IRG1"]).to_numpy(float), F.reindex(columns=tab["IRG2"]).to_numpy(float)
            return (a < b).astype(float) @ tab["Coef"].to_numpy()
        pr, w = fit_weighted(fn)
        results["ips_published"] = evaluate("ips_published", pr)
        used["ips_published"] = {"pairs_used": len(tab), "combined_weights": w.tolist()}
        print(f"  ips_published: {len(tab)} gene pairs", flush=True)
    else:
        print(f"  ips_published: SKIPPED ({it} not found)")

    # random-signature control
    print(f"\nRandom-signature control ({N_RANDOM} sets per size)...", flush=True)
    real_lams["ours_869"] = (len(G869), SPEC["lambda_genes"], None)
    ours_full = fit_pipeline([g for g in G869 if g in COMMON], SPEC["lambda_genes"])
    real_C = {"ours_869": {c: rc.harrell(COHORTS[c]["t"], COHORTS[c]["e"], ours_full[c]["combined"]) for c in COHORTS}}
    for n in ("kratz_refit", "oracle_refit"):
        real_C[n] = {c: results[n][c]["C_combined"] for c in COHORTS}
    rand = {}
    for n, (size, lam, refs) in real_lams.items():
        tasks = [(1000 * (i + 1) + size, size, lam, refs) for i in range(N_RANDOM)]
        with ProcessPoolExecutor(max_workers=max(N_WORKERS, 1)) as ex:
            rows = list(ex.map(random_task, tasks, chunksize=10))
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"random_{n}.csv", index=False)
        rand[n] = {c: {"real_C": real_C[n][c], "random_median": float(df[c].median()),
                       "random_95th": float(df[c].quantile(.95)),
                       "percentile_of_real": float((df[c] < real_C[n][c]).mean() * 100),
                       "random_beating_clinical_pct": float((df[c] > rc.harrell(COHORTS[c]["t"], COHORTS[c]["e"], COHORTS[c]["clin_lp"])).mean() * 100)}
                   for c in COHORTS}
        print(f"  {n} ({size} genes) done ({_time.time() - t0:.0f}s)", flush=True)

    (OUT / "summary.json").write_text(json.dumps({"used": used, "results": results, "random_control": rand}, indent=2, default=float))

    # ------------------------------------------------------------------ report
    for c in COHORTS:
        cc = COHORTS[c]
        print(f"\n=== {c} (frozen; n={len(cc['t'])}, events={int(cc['e'].sum())}) ===")
        print(f"  clinical only C {rc.harrell(cc['t'], cc['e'], cc['clin_lp']):.4f} | our model C {rc.harrell(cc['t'], cc['e'], cc['ours_lp']):.4f}")
        print(f"  {'signature':17s} {'C alone':>8s} {'C +clin':>8s}  vs clinical [95% CI]        vs OUR model [95% CI]        HR/SD (adj)  LRT p   ours adds beyond: p")
        for n, r in results.items():
            x = r[c]
            a = x["added_to_clinical"]
            print(f"  {n:17s} {x['C_alone']:8.4f} {x['C_combined']:8.4f}  {x['diff_vs_clinical']:+.4f} [{x['diff_vs_clinical_ci95'][0]:+.4f},{x['diff_vs_clinical_ci95'][1]:+.4f}]"
                  f"   {x['diff_vs_ours']:+.4f} [{x['diff_vs_ours_ci95'][0]:+.4f},{x['diff_vs_ours_ci95'][1]:+.4f}]"
                  f"   {a['gene_HR_per_SD']:.2f}      {a['lrt_p']:.3g}   {x['ours_added_beyond_signature']['lrt_p']:.3g}")
    print("\n=== RANDOM-SIGNATURE CONTROL (clinical + gene set, external Harrell C) ===")
    for n, r in rand.items():
        for c, x in r.items():
            print(f"  {n:13s} {c:10s} real {x['real_C']:.4f} | random median {x['random_median']:.4f}, 95th {x['random_95th']:.4f} | "
                  f"real beats {x['percentile_of_real']:.1f}% of random | {x['random_beating_clinical_pct']:.0f}% of random sets beat clinical")
    print(f"\nSaved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
