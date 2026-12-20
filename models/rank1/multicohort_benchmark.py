"""
Step 1 (additional analysis, plan written before running): published signatures vs our models on the 8 new cohorts.

Gene sets, each refit on GSE68465 only with the multi-cohort pipeline (clinical = age, sex, stage group,
unpenalised; genes ridge, lambda by repeated 5x3 CV in 1/10/100/1000), frozen, applied once per cohort:
  kratz   Kratz 2012: 11 target genes relative to 3 reference genes (ESD, TBP, YAP1)
  oracle  ORACLE (Biswas 2019): the 20 genes named in the publications (ORACLE was developed in TCGA, so the
          8 new cohorts are independent for it)
  ours    the 869 model genes (frozen M2 of the multi-cohort validation)
  modules the 5 Hallmark modules (frozen M3)
Metrics per cohort: Harrell C of clinical + gene set; difference vs clinical, vs ours and vs modules
(paired bootstrap 1,000); random-effects pooling over the 8 cohorts.
Random control: 500 random gene sets per size (10, 20, 869 genes; and random 5-module sets) through the same
pipeline (lambda fixed at the real set's); statistic = death-weighted mean C gain over clinical across the 8
cohorts; the real set's percentile among random sets.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/multicohort_benchmark.py [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multicohort_validation as mv
rc = mv.rc

N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
N_RANDOM = int(os.environ.get("N_RANDOM", "500"))
OUT = Path("outputs/multicohort_benchmark")
OUT.mkdir(parents=True, exist_ok=True)
KRATZ = ["BAG1", "BRCA1", "CDC6", "CDK2AP1", "ERBB3", "FUT3", "IL11", "LCK", "RND3", "SH3BGR", "WNT3A"]
KRATZ_REFS = ["ESD", "TBP", "YAP1"]
ORACLE = ["ASPM", "CDCA4", "FURIN", "GOLGA8A", "ITGA6", "JAG1", "LRP12", "MAFF", "MRPS17", "PLK1", "PNP",
          "PPP1R13L", "PRKCA", "PTTG1", "PYGB", "SCPEP1", "SLC46A3", "SNX7", "TPBG", "XBP1"]
(OUT / "analysis_plan.json").write_text(json.dumps({"design": __doc__.split("Usage")[0].strip(),
                                                    "cohorts": mv.PRIMARY, "n_random": N_RANDOM}, indent=2))

PRIM = {g: mv.EXT[g] for g in mv.PRIMARY}
FROZEN = json.loads(Path("outputs/multicohort/frozen_models.json").read_text())
B = {k: np.array(v) for k, v in FROZEN["coefficients"].items()}
LAM_GENES = FROZEN["lambda_genes_M2"]


def block(F, genes, refs=None):
    X = F.reindex(columns=genes).astype(float)
    if refs:
        X = X.sub(F.reindex(columns=refs).astype(float).mean(axis=1), axis=0)
    return X


def tune(Xg):
    sc = {}
    for lam in mv.GENE_LAMS:
        X = np.hstack([mv.C_DEV, Xg])
        pen = np.r_[np.full(mv.NC, 1e-3), np.full(Xg.shape[1], lam)]
        s = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(np.zeros(len(mv.E_DEV)), mv.E_DEV):
            b, _ = rc.fit_cox(X[tr], mv.T_DEV[tr], mv.E_DEV[tr], pen)
            s.append(rc.harrell(mv.T_DEV[te], mv.E_DEV[te], X[te] @ b))
        sc[lam] = np.mean(s)
    return max(sc, key=lambda l: (sc[l], l))


def fit_set(genes, refs=None, lam=None):
    Xg = mv.dev_z(block(mv.F68, genes, refs))
    lam = tune(Xg) if lam is None else lam
    b, _ = rc.fit_cox(np.hstack([mv.C_DEV, Xg]), mv.T_DEV, mv.E_DEV,
                      np.r_[np.full(mv.NC, 1e-3), np.full(Xg.shape[1], lam)])
    lps = {}
    for g, c in PRIM.items():
        G = rc.within_cohort_z(block(c["F"], genes, refs))
        lps[g] = np.hstack([mv.clin_X(c["df"]), G]) @ b
    return lam, lps


def ref_lps():
    out = {}
    for g, c in PRIM.items():
        C = mv.clin_X(c["df"])
        G = rc.within_cohort_z(c["F"].reindex(columns=mv.G869))
        M = rc.within_cohort_z(mv.module_scores(c["F"]))
        out[g] = {"clin": C @ B["M1"], "ours": np.hstack([C, G]) @ B["M2"], "modules": np.hstack([C, M]) @ B["M3"]}
    return out


REF = ref_lps()
DEATHS = {g: int(c["df"]["event"].sum()) for g, c in PRIM.items()}


def weighted_gain(lps):
    gains = [(rc.harrell(PRIM[g]["df"]["time"].to_numpy(float), PRIM[g]["df"]["event"].to_numpy(int), lps[g])
              - rc.harrell(PRIM[g]["df"]["time"].to_numpy(float), PRIM[g]["df"]["event"].to_numpy(int), REF[g]["clin"]), DEATHS[g])
             for g in PRIM]
    return float(sum(d * w for d, w in gains) / sum(w for _, w in gains))


def rand_genes(args):
    seed, size, lam, use_refs = args
    rng = np.random.default_rng(seed)
    pool = [x for x in mv.COMMON if x not in KRATZ_REFS]
    genes = list(rng.choice(pool, size=size, replace=False))
    _, lps = fit_set(genes, KRATZ_REFS if use_refs else None, lam)
    return weighted_gain(lps)


def rand_modules(seed):
    rng = np.random.default_rng(seed)
    mods = {m: list(rng.choice(mv.COMMON, size=len(g), replace=False)) for m, g in mv.MODULES.items()}
    def sc(F):
        base = F.reindex(columns=mv.COMMON).astype(float).mean(axis=1)
        return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in mods.items()})
    Md = mv.dev_z(sc(mv.F68))
    b, _ = rc.fit_cox(np.hstack([mv.C_DEV, Md]), mv.T_DEV, mv.E_DEV,
                      np.r_[np.full(mv.NC, 1e-3), np.full(Md.shape[1], FROZEN["lambda_modules_M3"])])
    lps = {g: np.hstack([mv.clin_X(c["df"]), rc.within_cohort_z(sc(c["F"]))]) @ b for g, c in PRIM.items()}
    return weighted_gain(lps)


if __name__ == "__main__":
    t0 = _time.time()
    sets = {}
    for name, genes, refs in [("kratz", KRATZ, KRATZ_REFS), ("oracle", ORACLE, None)]:
        avail = [x for x in genes if x in mv.F68.columns]
        lam, lps = fit_set(avail, [r for r in refs if r in mv.F68.columns] if refs else None)
        sets[name] = {"genes": avail, "lambda": lam, "lps": lps,
                      "coverage": {g: int(PRIM[g]["F"].reindex(columns=avail).notna().any().sum()) for g in PRIM}}
        print(f"{name}: {len(avail)} genes, lambda {lam}; coverage per cohort {sets[name]['coverage']} ({_time.time() - t0:.0f}s)", flush=True)
    sets["ours"] = {"lps": {g: REF[g]["ours"] for g in PRIM}, "lambda": LAM_GENES}
    sets["modules"] = {"lps": {g: REF[g]["modules"] for g in PRIM}}

    rows = []
    for name, s in sets.items():
        for g in PRIM:
            t, e = PRIM[g]["df"]["time"].to_numpy(float), PRIM[g]["df"]["event"].to_numpy(int)
            lp = s["lps"][g]
            r = {"set": name, "cohort": g, "C": rc.harrell(t, e, lp)}
            for refname in ("clin", "ours", "modules"):
                se, ci = mv.boot_diff(t, e, REF[g][refname], lp)
                r[f"d_{refname}"], r[f"se_{refname}"], r[f"ci_{refname}"] = r["C"] - rc.harrell(t, e, REF[g][refname]), se, ci
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "per_cohort.csv", index=False)
    pooled = {}
    for name in sets:
        Q = R[R["set"] == name]
        pooled[name] = {ref: mv.dl_pool(Q[f"d_{ref}"], Q[f"se_{ref}"]) for ref in ("clin", "ours", "modules")}
    print(f"bootstrap and pooling done ({_time.time() - t0:.0f}s)", flush=True)

    rand = {}
    for name, size, lam, use_refs in [("kratz", len(sets["kratz"]["genes"]), sets["kratz"]["lambda"], True),
                                      ("oracle", len(sets["oracle"]["genes"]), sets["oracle"]["lambda"], False),
                                      ("ours", len(mv.G869), LAM_GENES, False)]:
        with ProcessPoolExecutor(max_workers=max(N_WORKERS, 1)) as ex:
            vals = np.array(list(ex.map(rand_genes, [(9000 + 10 * i + size, size, lam, use_refs) for i in range(N_RANDOM)], chunksize=5)))
        real = weighted_gain(sets[name]["lps"])
        rand[name] = {"real": real, "median": float(np.median(vals)), "p95": float(np.percentile(vals, 95)),
                      "pct_beaten": float((vals < real).mean() * 100)}
        print(f"random {name} ({size} genes) done ({_time.time() - t0:.0f}s)", flush=True)
    with ProcessPoolExecutor(max_workers=max(N_WORKERS, 1)) as ex:
        vals = np.array(list(ex.map(rand_modules, [20000 + i for i in range(N_RANDOM)], chunksize=5)))
    real = weighted_gain(sets["modules"]["lps"])
    rand["modules"] = {"real": real, "median": float(np.median(vals)), "p95": float(np.percentile(vals, 95)),
                       "pct_beaten": float((vals < real).mean() * 100)}

    json.dump({"pooled": pooled, "random": rand,
               "sets": {k: {kk: vv for kk, vv in v.items() if kk != "lps"} for k, v in sets.items()}},
              open(OUT / "summary.json", "w"), indent=2, default=float)

    print("\n=== PER COHORT: C of clinical + gene set (difference vs clinical) ===")
    piv = R.pivot(index="cohort", columns="set", values="C").reindex(mv.PRIMARY)
    clinC = pd.Series({g: rc.harrell(PRIM[g]["df"]["time"].to_numpy(float), PRIM[g]["df"]["event"].to_numpy(int), REF[g]["clin"]) for g in PRIM})
    piv.insert(0, "clinical", clinC)
    print(piv[["clinical", "kratz", "oracle", "ours", "modules"]].round(3).to_string())
    print(f"\n=== POOLED over {len(PRIM)} cohorts (random effects): C difference [95% CI] ===")
    print(f"  {'gene set':9s} {'vs clinical':>26s} {'vs our 869 genes':>28s} {'vs our 5 modules':>28s}")
    for name, p in pooled.items():
        print(f"  {name:9s} " + "  ".join(
            f"{'—':>26s}" if r == name else f"{p[r]['pooled']:+.4f} [{p[r]['ci95'][0]:+.4f},{p[r]['ci95'][1]:+.4f}]"
            for r in ("clin", "ours", "modules")))
    print(f"\n=== RANDOM CONTROL ({N_RANDOM} sets; death-weighted mean C gain over clinical across 8 cohorts) ===")
    for name, v in rand.items():
        print(f"  {name:8s} real {v['real']:+.4f} | random median {v['median']:+.4f}, 95th {v['p95']:+.4f} | real beats {v['pct_beaten']:.1f}% of random")
    print(f"\nSaved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
