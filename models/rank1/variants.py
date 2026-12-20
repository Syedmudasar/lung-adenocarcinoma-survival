"""
Pre-specified model-variant comparison (tuning + baselines), same folds as the Rank 1 pipeline.

Every variant is tuned ONLY inside GSE68465 (inner folds / repeated CV). TCGA-LUAD and GSE50081 are
touched once, at the end, by each variant's frozen final model. The plan (variants, grids, decision
rule) is written to disk before anything is fitted. All variants are reported.

Variants (X = 7 clinical columns + 869 genes; clinical columns first):
  clinical_cox   clinical-only Cox (comparator)
  ridge_ref      current Rank 1 model: genes ridge, lambda in {1,10,100,1000} or genes off
  ridge_fine     same, finer grid: lambda in {0.3,1,3,10,30,100,300,1000,3000} or genes off
  enet           Coxnet elastic net on genes (clinical unpenalized), l1_ratio {0.1,0.5,0.9} x alpha path
  gene_only      ridge Cox on genes only, lambda in {1,10,100,1000}
  late_fusion    clinical Cox + gene-only ridge, combined by a Cox fitted on inner out-of-fold scores
  rsf            random survival forest on clinical + genes (300 trees, min_samples_leaf {15,40})
  gbm_clinical   gradient-boosted Cox on clinical only (n_estimators {100,300} x max_depth {1,2})
  deepsurv       MLP Cox (876-64-1, dropout 0.3), weight decay {1e-4,1e-3,1e-2}, epochs by early stopping

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/variants.py [n_workers]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time as _time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank1_core as rc

warnings.simplefilter("ignore")
try:
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.util import Surv
    HAVE_SKSURV = True
except Exception:
    HAVE_SKSURV = False
try:
    import torch
    torch.set_num_threads(1)
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
SEEDS = list(range(100, 110))
FINAL_SEED = 42
TAU = 36.0
N_BOOT = 1000
ROOT = Path("outputs/gse68465_survival_inputs")
OUT = Path("outputs/variants_results")
OUT.mkdir(parents=True, exist_ok=True)
NC = rc.NCLIN

PLAN = {
    "variants": ["clinical_cox", "ridge_ref", "ridge_fine", "enet", "gene_only", "late_fusion", "rsf", "gbm_clinical", "deepsurv"],
    "internal": "10 seeds (100-109) x stratified 5-fold outer, 3-fold inner (seed+fold); same splits as Rank 1",
    "final_models": "hyperparameters chosen by repeated 5x3 CV (seed 42) on all GSE68465, then fitted once and frozen",
    "external": "TCGA-LUAD (stage IV excluded) and GSE50081 adenocarcinoma, each frozen model applied once",
    "primary_metric": "Harrell C; secondary Uno C (tau 36 m)",
    "decision_rule": "A variant replaces ridge_ref only if (a) its internal Harrell C beats ridge_ref in >= 8/10 seeds AND "
                     "(b) its paired-bootstrap Harrell C difference vs ridge_ref is positive in BOTH external cohorts with "
                     "the 95% CI excluding 0 in at least one. Otherwise ridge_ref stays the main model. All variants are reported.",
}
(OUT / "analysis_plan.json").write_text(json.dumps(PLAN, indent=2))

# ------------------------------------------------------------------ data
GSE, G_ALL, _ = rc.load_gse(ROOT)
TC, TC_G, SHARED = rc.load_tcga("outputs/tcga_luad_validation_clinical.csv", os.environ["TCGA"], list(G_ALL.columns))
G = G_ALL[SHARED]
T_ALL, E_ALL = GSE["time"].to_numpy(float), GSE["event"].to_numpy(int)


def ridge_fit(X, t, e, lam):
    beta, _ = rc.fit_model(X, t, e, lam)
    return beta


class Linear:
    def __init__(self, beta):
        self.beta = beta

    def predict(self, X):
        return X @ self.beta


# ------------------------------------------------------------------ variants
class Variant:
    name = ""
    def configs(self):
        return [None]
    def fit(self, X, t, e, cfg):
        raise NotImplementedError
    def inner_scores(self, Xa, ta, ea, Xb, tb, eb):
        return {i: rc.harrell(tb, eb, self.fit(Xa, ta, ea, c).predict(Xb)) for i, c in enumerate(self.configs())}
    def tune_and_fit(self, X, t, e, splits):
        cfgs = self.configs()
        if len(cfgs) == 1:
            return self.fit(X, t, e, cfgs[0]), cfgs[0]
        sc = {}
        for a, b, Xa, Xb in splits:
            for k, v in self.inner_scores(Xa, t[a], e[a], Xb, t[b], e[b]).items():
                sc.setdefault(k, []).append(v)
        best = max(sc, key=lambda k: (np.mean(sc[k]), list(sc).index(k)))   # ties -> later config (as Rank 1)
        return self.fit_selected(X, t, e, best, sc), cfgs[best]
    def fit_selected(self, X, t, e, key, scores):
        return self.fit(X, t, e, self.configs()[key])


class ClinicalCox(Variant):
    name = "clinical_cox"
    def fit(self, X, t, e, cfg):
        return Linear(ridge_fit(X, t, e, None))


class Ridge(Variant):
    def __init__(self, name, grid):
        self.name, self.grid = name, grid
    def configs(self):
        return self.grid + [None]
    def fit(self, X, t, e, lam):
        return Linear(ridge_fit(X, t, e, lam))


class GeneOnly(Variant):
    name = "gene_only"
    def configs(self):
        return [1.0, 10.0, 100.0, 1000.0]
    def fit(self, X, t, e, lam):
        b, _ = rc.fit_cox(X[:, NC:], t, e, np.full(X.shape[1] - NC, lam))
        return Linear(np.r_[np.zeros(NC), b])


class LateFusion(Variant):
    """Clinical Cox + gene-only ridge (lambda tuned by inner CV), stacked by a 2-term Cox on inner OOF scores."""
    name = "late_fusion"
    def fit(self, X, t, e, cfg):
        go = GeneOnly()
        inner = list(StratifiedKFold(3, shuffle=True, random_state=7).split(np.zeros(len(e)), e))
        sc = {}
        for a, b in inner:
            for k, v in go.inner_scores(X[a], t[a], e[a], X[b], t[b], e[b]).items():
                sc.setdefault(k, []).append(v)
        lam = go.configs()[max(sc, key=lambda k: np.mean(sc[k]))]
        oof_c, oof_g = np.zeros(len(e)), np.zeros(len(e))
        for a, b in inner:
            oof_c[b] = ClinicalCox().fit(X[a], t[a], e[a], None).predict(X[b])
            oof_g[b] = go.fit(X[a], t[a], e[a], lam).predict(X[b])
        w, _ = rc.fit_cox(np.c_[oof_c, oof_g], t, e, np.full(2, 1e-3))
        bc = ClinicalCox().fit(X, t, e, None).beta
        bg = go.fit(X, t, e, lam).beta
        return Linear(w[0] * bc + w[1] * bg)


class Enet(Variant):
    name = "enet"
    L1 = [0.1, 0.5, 0.9]
    def _pf(self, p):
        return np.r_[np.zeros(NC), np.ones(p - NC)]
    def tune_and_fit(self, X, t, e, splits):
        y = Surv.from_arrays(e.astype(bool), t)
        sc, alphas = {}, {}
        for l1 in self.L1:
          try:
            path = CoxnetSurvivalAnalysis(l1_ratio=l1, n_alphas=25, alpha_min_ratio=0.01,
                                          penalty_factor=self._pf(X.shape[1]), max_iter=100000).fit(X, y)
            alphas[l1] = path.alphas_
            for a, b, Xa, Xb in splits:
                m = CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=alphas[l1], penalty_factor=self._pf(X.shape[1]),
                                           max_iter=100000).fit(Xa, Surv.from_arrays(e[a].astype(bool), t[a]))
                for j, al in enumerate(m.alphas_):
                    sc.setdefault((l1, j), []).append(rc.harrell(t[b], e[b], m.predict(Xb, alpha=al)))
          except (ArithmeticError, ValueError):
            sc = {k: v for k, v in sc.items() if k[0] != l1}      # this l1_ratio failed numerically: drop it
        sc = {k: v for k, v in sc.items() if len(v) == len(splits)}
        best = max(sc, key=lambda k: np.mean(sc[k]))
        l1, j = best
        m = CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=alphas[l1], penalty_factor=self._pf(X.shape[1]),
                                   max_iter=100000).fit(X, y)
        al = m.alphas_[j]
        class P:
            def predict(self_, Z):
                return m.predict(Z, alpha=al)
        P.n_nonzero_genes = int(np.sum(np.abs(m.coef_[NC:, j]) > 0))
        return P(), {"l1_ratio": l1, "alpha": float(al), "nonzero_genes": P.n_nonzero_genes}


class RSF(Variant):
    name = "rsf"
    def configs(self):
        return [40, 15]
    def fit(self, X, t, e, leaf):
        return RandomSurvivalForest(n_estimators=300, max_features="sqrt", min_samples_leaf=leaf,
                                    random_state=0, n_jobs=1, low_memory=True).fit(X, Surv.from_arrays(e.astype(bool), t))


class GBMClinical(Variant):
    name = "gbm_clinical"
    def configs(self):
        return [(100, 1), (300, 1), (100, 2), (300, 2)]
    def fit(self, X, t, e, cfg):
        n, d = cfg
        m = GradientBoostingSurvivalAnalysis(loss="coxph", learning_rate=0.05, n_estimators=n, max_depth=d,
                                             subsample=0.8, random_state=0).fit(X[:, :NC], Surv.from_arrays(e.astype(bool), t))
        class P:
            def predict(self_, Z):
                return m.predict(Z[:, :NC])
        return P()


class DeepSurv(Variant):
    """MLP Cox model; inner folds pick weight decay and the early-stopping epoch."""
    name = "deepsurv"
    WD = [1e-2, 1e-3, 1e-4]
    MAX_EP, EVAL_EVERY = 300, 10
    def _train(self, X, t, e, wd, epochs, Xv=None, tv=None, ev=None, seed=0):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                  torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
        o = np.argsort(-t, kind="mergesort")
        Xt = torch.tensor(X[o], dtype=torch.float32)
        et = torch.tensor(e[o], dtype=torch.float32)
        hist = []
        for ep in range(1, epochs + 1):
            net.train(); opt.zero_grad()
            r = net(Xt).squeeze(1)
            loss = -torch.sum((r - torch.logcumsumexp(r, 0)) * et) / et.sum().clamp_min(1)
            loss.backward(); opt.step()
            if Xv is not None and ep % self.EVAL_EVERY == 0:
                net.eval()
                with torch.no_grad():
                    rv = net(torch.tensor(Xv, dtype=torch.float32)).squeeze(1).numpy()
                hist.append((ep, rc.harrell(tv, ev, rv)))
        net.eval()
        return net, hist
    def inner_scores(self, Xa, ta, ea, Xb, tb, eb):
        out = {}
        for i, wd in enumerate(self.WD):
            _, hist = self._train(Xa, ta, ea, wd, self.MAX_EP, Xb, tb, eb)
            ep, c = max(hist, key=lambda h: h[1])
            out[i] = c
            self._best_ep = getattr(self, "_best_ep", {})
            self._best_ep.setdefault(i, []).append(ep)
        return out
    def configs(self):
        return self.WD
    def fit_selected(self, X, t, e, key, scores):
        ep = int(np.median(self._best_ep[key]))
        net, _ = self._train(X, t, e, self.WD[key], ep)
        self._best_ep = {}
        class P:
            def predict(self_, Z):
                with torch.no_grad():
                    return net(torch.tensor(Z, dtype=torch.float32)).squeeze(1).numpy()
        return P()


def make(name):
    return {"clinical_cox": ClinicalCox(), "ridge_ref": Ridge("ridge_ref", [1.0, 10.0, 100.0, 1000.0]),
            "ridge_fine": Ridge("ridge_fine", [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]),
            "enet": Enet(), "gene_only": GeneOnly(), "late_fusion": LateFusion(), "rsf": RSF(),
            "gbm_clinical": GBMClinical(), "deepsurv": DeepSurv()}[name]


def available(name):
    if name in ("enet", "rsf", "gbm_clinical"):
        return HAVE_SKSURV
    if name == "deepsurv":
        return HAVE_TORCH
    return True


# ------------------------------------------------------------------ internal: one (seed, variant)
def prepared(rows, pairs):
    """Inner splits with preprocessing refitted on each inner training part (rows = global indices)."""
    out = []
    for a, b in pairs:
        p = rc.Prep().fit(GSE.iloc[rows[a]], G.iloc[rows[a]])
        out.append((a, b, p.full(GSE.iloc[rows[a]], G.iloc[rows[a]]), p.full(GSE.iloc[rows[b]], G.iloc[rows[b]])))
    return out


def run_internal(seed, name):
    v = make(name)
    n = len(E_ALL)
    oof = np.full(n, np.nan)
    chosen = []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), E_ALL), start=1):
        p = rc.Prep().fit(GSE.iloc[tr], G.iloc[tr])
        Xtr, Xte = p.full(GSE.iloc[tr], G.iloc[tr]), p.full(GSE.iloc[te], G.iloc[te])
        pairs = list(StratifiedKFold(3, shuffle=True, random_state=seed + k).split(np.zeros(len(tr)), E_ALL[tr]))
        model, cfg = v.tune_and_fit(Xtr, T_ALL[tr], E_ALL[tr], prepared(tr, pairs))
        oof[te] = model.predict(Xte)
        chosen.append(str(cfg))
    pd.DataFrame({"time": T_ALL, "event": E_ALL, "risk": oof}).to_csv(OUT / f"oof_{name}_seed{seed}.csv", index=False)
    return {"seed": seed, "variant": name, "harrell": rc.harrell(T_ALL, E_ALL, oof),
            "uno36": rc.uno_c(T_ALL, E_ALL, oof, TAU), "chosen": " | ".join(chosen)}


# ------------------------------------------------------------------ external
def external_sets():
    p = rc.Prep().fit(GSE, G)
    Xg = p.full(GSE, G)
    sets = {}
    valid = TC["pT"].notna() & TC["pN"].notna() & (TC["time"] > 0) & TC["event"].notna()
    m = (valid & ~TC["stage4"]).to_numpy()
    Xt = np.hstack([p.clin(TC), rc.within_cohort_z(TC_G)])
    sets["TCGA-LUAD"] = (Xt[m], TC["time"].to_numpy(float)[m], TC["event"].to_numpy(int)[m])
    mat = Path("data/external/GSE50081_series_matrix.txt.gz")
    if mat.exists():
        from validate_gse50081 import read_matrix, probe_to_gene, PROBES_2000
        p2g = probe_to_gene()
        model_probes = [c for c in pd.read_csv(PROBES_2000, nrows=0).columns if c != "sample_id"]
        clin, expr = read_matrix(mat, {q for q in model_probes if p2g.get(q) in set(SHARED)})
        keep = clin["histology"].str.strip().str.lower().eq("adenocarcinoma")
        clin, expr = clin[keep].reset_index(drop=True), expr.loc[clin.loc[keep, "sample_id"]].reset_index(drop=True)
        df = pd.DataFrame({"time": pd.to_numeric(clin["survival time"], errors="coerce") * 12.0,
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
        Gx = long.groupby(["index", "gene"])["x"].median().unstack("gene").reindex(columns=SHARED)
        sets["GSE50081"] = (np.hstack([p.clin(df), rc.within_cohort_z(Gx)]), df["time"].to_numpy(float), df["event"].to_numpy(int))
    return Xg, sets


def final_variant(name, Xg, sets):
    """Tune on all GSE68465 (repeated 5x3 CV), fit once, return frozen predictions for each external cohort."""
    v = make(name)
    pairs = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=FINAL_SEED).split(np.zeros(len(E_ALL)), E_ALL))
    model, cfg = v.tune_and_fit(Xg, T_ALL, E_ALL, prepared(np.arange(len(E_ALL)), pairs))
    return name, {c: model.predict(X) for c, (X, _, _) in sets.items()}, cfg


def boot_diff(t, e, a, b):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        d.append(rc.harrell(t[i], e[i], b[i]) - rc.harrell(t[i], e[i], a[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


if __name__ == "__main__":
    t0 = _time.time()
    names = [n for n in PLAN["variants"] if available(n)]
    skipped = [n for n in PLAN["variants"] if n not in names]
    print(f"variants: {names}" + (f"; SKIPPED (missing package): {skipped}" if skipped else ""), flush=True)

    res_csv = OUT / "internal_per_seed.csv"
    rows = pd.read_csv(res_csv).to_dict("records") if res_csv.exists() else []
    done = {(int(r["seed"]), r["variant"]) for r in rows}
    todo = [(s, n) for n in names for s in SEEDS if (s, n) not in done]
    def record(r):
        rows.append(r)
        pd.DataFrame(rows).to_csv(res_csv, index=False)
        print(f"  {r['variant']:13s} seed {r['seed']}: Harrell {r['harrell']:.4f}  ({_time.time() - t0:.0f}s)", flush=True)
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for f in as_completed([ex.submit(run_internal, s, n) for s, n in todo]):
                record(f.result())
    else:
        for s, n in todo:
            record(run_internal(s, n))

    df = pd.DataFrame(rows)
    piv = df.pivot_table(index="seed", columns="variant", values="harrell")
    piv_u = df.pivot_table(index="seed", columns="variant", values="uno36")
    internal = {}
    for n in names:
        internal[n] = {"harrell_mean": piv[n].mean(), "harrell_sd": piv[n].std(ddof=1),
                       "uno36_mean": piv_u[n].mean(),
                       "seeds_beating_ridge_ref": int((piv[n] > piv["ridge_ref"]).sum()),
                       "seeds_beating_clinical": int((piv[n] > piv["clinical_cox"]).sum())}

    print("\nFitting final (frozen) variants on all of GSE68465...", flush=True)
    Xg, sets = external_sets()
    finals = {}
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for f in as_completed([ex.submit(final_variant, n, Xg, sets) for n in names]):
                n, r, c = f.result(); finals[n] = (r, c)
                print(f"  final {n}: {c}", flush=True)
    else:
        for n in names:
            _, r, c = final_variant(n, Xg, sets); finals[n] = (r, c)

    external = {}
    for cohort, (X, t, e) in sets.items():
        risk = {n: finals[n][0][cohort] for n in names}
        external[cohort] = {"n": int(len(t)), "events": int(e.sum())}
        for n in names:
            external[cohort][n] = {"harrell": rc.harrell(t, e, risk[n]), "uno36": rc.uno_c(t, e, risk[n], TAU),
                                   "diff_vs_ridge_ref_ci95": boot_diff(t, e, risk["ridge_ref"], risk[n]),
                                   "diff_vs_clinical_ci95": boot_diff(t, e, risk["clinical_cox"], risk[n])}

    verdict = {}
    for n in names:
        if n == "ridge_ref":
            continue
        a = internal[n]["seeds_beating_ridge_ref"] >= 8
        diffs = [external[c][n]["harrell"] - external[c]["ridge_ref"]["harrell"] for c in sets]
        cis = [external[c][n]["diff_vs_ridge_ref_ci95"] for c in sets]
        b = len(sets) == 2 and all(d > 0 for d in diffs) and any(ci[0] > 0 for ci in cis)
        verdict[n] = "REPLACES ridge_ref" if (a and b) else "does not replace ridge_ref"

    summary = {"internal": internal, "external": external, "final_hyperparameters": {n: str(finals[n][1]) for n in names},
               "decision": verdict, "skipped": skipped}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\n=== INTERNAL (10 seeds, Harrell C) ===")
    print(f"  {'variant':13s} {'mean':>7s} {'SD':>6s} {'Uno36':>7s}  beats ridge_ref  beats clinical")
    for n in names:
        r = internal[n]
        print(f"  {n:13s} {r['harrell_mean']:7.4f} {r['harrell_sd']:6.4f} {r['uno36_mean']:7.4f}  "
              f"{r['seeds_beating_ridge_ref']:>6d}/10        {r['seeds_beating_clinical']:>4d}/10")
    for cohort in sets:
        ex = external[cohort]
        print(f"\n=== {cohort} (frozen, n={ex['n']}, events={ex['events']}) ===")
        print(f"  {'variant':13s} {'Harrell':>8s}  diff vs ridge_ref [95% CI]      diff vs clinical [95% CI]")
        for n in names:
            r = ex[n]
            dr = r["harrell"] - ex["ridge_ref"]["harrell"]
            dc = r["harrell"] - ex["clinical_cox"]["harrell"]
            print(f"  {n:13s} {r['harrell']:8.4f}  {dr:+.4f} [{r['diff_vs_ridge_ref_ci95'][0]:+.4f}, {r['diff_vs_ridge_ref_ci95'][1]:+.4f}]"
                  f"   {dc:+.4f} [{r['diff_vs_clinical_ci95'][0]:+.4f}, {r['diff_vs_clinical_ci95'][1]:+.4f}]")
    print("\n=== DECISION (pre-specified rule) ===")
    for n, v in verdict.items():
        print(f"  {n:13s} {v}")
    print(f"\nFinal hyperparameters: {summary['final_hyperparameters']}")
    print(f"Saved to {OUT.resolve()} ({_time.time() - t0:.0f}s)")
