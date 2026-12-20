"""
Module pilot (reverse-engineered from HER2DX / PRECOG / Venet 2011): can a few named biological module scores
replace our 869 anonymous genes, and is the gene signal mostly proliferation?

Modules (pre-specified, MSigDB Hallmark, Liberzon et al. 2015; cytolytic activity, Rooney et al. 2015):
  proliferation = HALLMARK_E2F_TARGETS + HALLMARK_G2M_CHECKPOINT
  ifng_immune   = HALLMARK_INTERFERON_GAMMA_RESPONSE
  emt_stroma    = HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION
  hypoxia       = HALLMARK_HYPOXIA
  cytolytic     = GZMA, PRF1
Score per module (genes measured in all three cohorts):
  primary      : mean of gene z-scores within the cohort (outcome-blind, same for every cohort)
  single-sample: mean log expression of module genes minus the sample's mean over all common genes (no cohort needed)
Model: clinical (unpenalized) + module scores (ridge, lambda tuned), i.e. the Rank 1 pipeline with modules as the genes.
Internal: the same 10-seed nested CV as Rank 1. External: frozen, TCGA-LUAD and GSE50081, applied once.
Random control: 1,000 sets of random modules (same sizes), same pipeline, lambda fixed at the real value.

Pre-specified decision rule: the module model is preferred as the gene component if (a) its internal mean Harrell C is
no more than 0.005 below our 869-gene model, (b) in both external cohorts its C is not significantly below ours
(95% bootstrap CI of the difference includes or exceeds 0), and (c) it beats at least 95% of random module sets in both
external cohorts. All results are reported either way.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/module_pilot.py [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob
import json
import sys
import time as _time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("N_RANDOM", "1000")
import benchmark_signatures as bs          # loads cohorts, full matrices and the frozen model (no fitting at import)
rc = bs.rc

N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
N_RANDOM = int(os.environ["N_RANDOM"])
SEEDS = list(range(100, 110))
MOD_LAMS = [0.01, 0.1, 1.0, 10.0]
OUT = Path("outputs/module_pilot")
OUT.mkdir(parents=True, exist_ok=True)

HALLMARK = {"proliferation": ["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT"],
            "ifng_immune": ["HALLMARK_INTERFERON_GAMMA_RESPONSE"],
            "emt_stroma": ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"],
            "hypoxia": ["HALLMARK_HYPOXIA"]}
CURATED = {"cytolytic": ["GZMA", "PRF1"]}

gmts = sorted(glob.glob("data/genesets/h.all*.gmt"))
if not gmts:
    sys.exit("STOP: no MSigDB Hallmark file found in data/genesets/ (h.all*.gmt). Download it first.")
SETS = {}
for line in open(gmts[-1]):
    parts = line.rstrip("\n").split("\t")
    SETS[parts[0]] = parts[2:]
COMMON = set(bs.COMMON)
MODULES = {m: sorted({g for s in names for g in SETS.get(s, [])} & COMMON) for m, names in HALLMARK.items()}
MODULES.update({m: sorted(set(g) & COMMON) for m, g in CURATED.items()})
MODULES = {m: g for m, g in MODULES.items() if len(g) >= 2}
NAMES = list(MODULES)

(OUT / "analysis_plan.json").write_text(json.dumps({
    "modules": {m: {"source": HALLMARK.get(m, "Rooney et al. 2015"), "genes_used": len(g)} for m, g in MODULES.items()},
    "hallmark_file": gmts[-1], "scores": ["cohort_z (primary)", "single_sample"],
    "model": "clinical unpenalized + module scores ridge (lambda in 0.01, 0.1, 1, 10 or modules off)",
    "internal": "seeds 100-109, 5x3 nested CV (Rank 1 folds)", "external": "frozen; TCGA-LUAD primary, GSE50081",
    "random_control": f"{N_RANDOM} random module sets, same sizes, lambda fixed",
    "decision_rule": "preferred if internal mean C >= ours - 0.005, external C not significantly below ours in both "
                     "cohorts, and beats >= 95% of random module sets in both external cohorts"}, indent=2))


def scores(F, modules, kind):
    """Module scores for one cohort (F = genes x log scale, rows = patients)."""
    out = {}
    if kind == "single_sample":
        base = F[sorted(COMMON)].astype(float).mean(axis=1)
    for m, genes in modules.items():
        X = F.reindex(columns=genes).astype(float)
        if kind == "cohort_z":
            out[m] = rc.within_cohort_z(X).mean(axis=1)
        else:
            out[m] = (X.mean(axis=1) - base).to_numpy()
    return pd.DataFrame(out)


def build(modules, kind):
    dev = scores(bs.F68, modules, kind)
    ext = {c: scores(bs.COHORTS[c]["F"], modules, kind) for c in bs.COHORTS}
    return dev, ext


def tune(Mdev, rows, pairs, grid):
    sc = {i: [] for i in range(len(grid))}
    for a, b in pairs:
        ia, ib = rows[a], rows[b]
        p = rc.Prep().fit(bs.GSE.iloc[ia], Mdev.iloc[ia])
        Xa, Xb = p.full(bs.GSE.iloc[ia], Mdev.iloc[ia]), p.full(bs.GSE.iloc[ib], Mdev.iloc[ib])
        for i, lam in enumerate(grid):
            beta, _ = rc.fit_model(Xa, bs.T_DEV[ia], bs.E_DEV[ia], lam)
            sc[i].append(rc.harrell(bs.T_DEV[ib], bs.E_DEV[ib], Xb @ beta))
    best = max(sc, key=lambda i: (np.mean(sc[i]), i))
    return grid[best]


def internal(Mdev, seed):
    n = len(bs.E_DEV)
    oof = np.full(n, np.nan)
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), bs.E_DEV), start=1):
        pairs = list(StratifiedKFold(3, shuffle=True, random_state=seed + k).split(np.zeros(len(tr)), bs.E_DEV[tr]))
        lam = tune(Mdev, tr, pairs, MOD_LAMS + [None])
        p = rc.Prep().fit(bs.GSE.iloc[tr], Mdev.iloc[tr])
        beta, _ = rc.fit_model(p.full(bs.GSE.iloc[tr], Mdev.iloc[tr]), bs.T_DEV[tr], bs.E_DEV[tr], lam)
        oof[te] = p.full(bs.GSE.iloc[te], Mdev.iloc[te]) @ beta
    return rc.harrell(bs.T_DEV, bs.E_DEV, oof)


def final(Mdev, Mext, lam=None):
    if lam is None:
        pairs = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(np.zeros(len(bs.E_DEV)), bs.E_DEV))
        lam = tune(Mdev, np.arange(len(bs.E_DEV)), pairs, MOD_LAMS)
    p = rc.Prep().fit(bs.GSE, Mdev)
    beta, _ = rc.fit_model(p.full(bs.GSE, Mdev), bs.T_DEV, bs.E_DEV, lam)
    preds = {}
    for c, M in Mext.items():
        Z = rc.within_cohort_z(M)
        Xc = p.clin(bs.COHORTS[c]["df"])
        preds[c] = {"combined": np.hstack([Xc, Z]) @ beta, "modules": Z @ beta[rc.NCLIN:]}
    return lam, beta, preds


def random_task(seed):
    rng = np.random.default_rng(seed)
    pool = sorted(COMMON)
    mods = {m: list(rng.choice(pool, size=len(g), replace=False)) for m, g in MODULES.items()}
    Md, Me = build(mods, "cohort_z")
    _, _, pr = final(Md, Me, lam=REAL_LAM)
    return {c: rc.harrell(bs.COHORTS[c]["t"], bs.COHORTS[c]["e"], pr[c]["combined"]) for c in bs.COHORTS}


REAL_LAM = None

if __name__ == "__main__":
    t0 = _time.time()
    print("modules (genes used): " + ", ".join(f"{m} {len(g)}" for m, g in MODULES.items()), flush=True)
    ref = pd.read_csv("outputs/variants_results/internal_per_seed.csv")
    ours_int = ref[ref["variant"] == "ridge_ref"].set_index("seed")["harrell"]
    clin_int = ref[ref["variant"] == "clinical_cox"].set_index("seed")["harrell"]

    res = {}
    for kind in ("cohort_z", "single_sample"):
        Mdev, Mext = build(MODULES, kind)
        with ProcessPoolExecutor(max_workers=max(N_WORKERS, 1)) as ex:
            intc = dict(zip(SEEDS, ex.map(internal, [Mdev] * len(SEEDS), SEEDS)))
        lam, beta, preds = final(Mdev, Mext)
        r = {"internal_per_seed": intc, "internal_mean": float(np.mean(list(intc.values()))),
             "seeds_beating_ours": int(sum(intc[s] > ours_int[s] for s in SEEDS if s in ours_int.index)),
             "lambda": lam, "module_coef_per_SD": dict(zip(NAMES, beta[rc.NCLIN:].tolist())), "external": {}}
        for c, cc in bs.COHORTS.items():
            t, e = cc["t"], cc["e"]
            comb, mod = preds[c]["combined"], preds[c]["modules"]
            r["external"][c] = {
                "C": rc.harrell(t, e, comb), "Uno36": rc.uno_c(t, e, comb, 36.0),
                "diff_vs_clinical": rc.harrell(t, e, comb) - rc.harrell(t, e, cc["clin_lp"]),
                "diff_vs_clinical_ci95": bs.boot_diff(t, e, cc["clin_lp"], comb),
                "diff_vs_ours": rc.harrell(t, e, comb) - rc.harrell(t, e, cc["ours_lp"]),
                "diff_vs_ours_ci95": bs.boot_diff(t, e, cc["ours_lp"], comb),
                "modules_added_to_clinical": rc.lrt_added(t, e, cc["clin_lp"], mod),
                "ours_added_beyond_modules": rc.lrt_added(t, e, comb, cc["ours_gene_lp"]),
                "spearman_ours_vs_module": {m: float(spearmanr(cc["ours_gene_lp"], Mext[c][m], nan_policy="omit")[0]) for m in NAMES}}
        res[kind] = r
        print(f"  {kind}: internal mean C {r['internal_mean']:.4f}, lambda {lam} ({_time.time() - t0:.0f}s)", flush=True)

    REAL_LAM = res["cohort_z"]["lambda"]
    print(f"\nRandom module control ({N_RANDOM} sets)...", flush=True)
    with ProcessPoolExecutor(max_workers=max(N_WORKERS, 1)) as ex:
        rows = list(ex.map(random_task, [5000 + i for i in range(N_RANDOM)], chunksize=10))
    rnd = pd.DataFrame(rows)
    rnd.to_csv(OUT / "random_modules.csv", index=False)
    rand = {c: {"real": res["cohort_z"]["external"][c]["C"], "median": float(rnd[c].median()),
                "p95": float(rnd[c].quantile(.95)),
                "pct_beaten": float((rnd[c] < res["cohort_z"]["external"][c]["C"]).mean() * 100)} for c in bs.COHORTS}

    p = res["cohort_z"]
    a = p["internal_mean"] >= float(ours_int.mean()) - 0.005
    b = all(p["external"][c]["diff_vs_ours_ci95"][1] >= 0 for c in bs.COHORTS)
    cc_ = all(rand[c]["pct_beaten"] >= 95 for c in bs.COHORTS)
    verdict = "PREFERRED over the 869-gene component" if (a and b and cc_) else "not preferred (report as analysis)"
    (OUT / "summary.json").write_text(json.dumps({"modules": {m: len(g) for m, g in MODULES.items()}, "results": res,
                                                  "random_control": rand, "decision": verdict,
                                                  "rule_parts": {"internal": a, "external": b, "random": cc_}}, indent=2, default=float))

    print(f"\n=== INTERNAL (10 seeds, Harrell C) ===")
    print(f"  clinical {clin_int.mean():.4f} | ours 869 genes {ours_int.mean():.4f} | "
          f"modules (cohort z) {res['cohort_z']['internal_mean']:.4f} [beats ours in {res['cohort_z']['seeds_beating_ours']}/10] | "
          f"modules (single sample) {res['single_sample']['internal_mean']:.4f} [beats ours in {res['single_sample']['seeds_beating_ours']}/10]")
    print("  module coefficients per SD (cohort z, final model): " +
          ", ".join(f"{m} {v:+.3f}" for m, v in res["cohort_z"]["module_coef_per_SD"].items()))
    for c, cc in bs.COHORTS.items():
        print(f"\n=== {c} (frozen; n={len(cc['t'])}, events={int(cc['e'].sum())}) ===")
        print(f"  clinical C {rc.harrell(cc['t'], cc['e'], cc['clin_lp']):.4f} | ours C {rc.harrell(cc['t'], cc['e'], cc['ours_lp']):.4f}")
        for kind in ("cohort_z", "single_sample"):
            x = res[kind]["external"][c]
            print(f"  modules {kind:13s} C {x['C']:.4f} | vs clinical {x['diff_vs_clinical']:+.4f} "
                  f"[{x['diff_vs_clinical_ci95'][0]:+.4f},{x['diff_vs_clinical_ci95'][1]:+.4f}] | vs ours {x['diff_vs_ours']:+.4f} "
                  f"[{x['diff_vs_ours_ci95'][0]:+.4f},{x['diff_vs_ours_ci95'][1]:+.4f}] | modules add to clinical p={x['modules_added_to_clinical']['lrt_p']:.3g} "
                  f"| ours adds beyond modules p={x['ours_added_beyond_modules']['lrt_p']:.3g}")
        print("  correlation of OUR gene score with each module: " +
              ", ".join(f"{m} {v:+.2f}" for m, v in res["cohort_z"]["external"][c]["spearman_ours_vs_module"].items()))
        print(f"  random modules: real {rand[c]['real']:.4f} | random median {rand[c]['median']:.4f}, 95th {rand[c]['p95']:.4f} | "
              f"real beats {rand[c]['pct_beaten']:.1f}%")
    print(f"\n=== DECISION (pre-specified): modules {verdict} "
          f"[internal {'ok' if a else 'fail'}, external {'ok' if b else 'fail'}, random {'ok' if cc_ else 'fail'}]")
    print(f"Saved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
