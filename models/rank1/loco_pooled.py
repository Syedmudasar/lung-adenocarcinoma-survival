"""
Step 3 (additional analysis; plan written to file before running): does training on more cohorts raise accuracy?

Leave-one-cohort-out (LOCO) over 9 cohorts: GSE68465 + the 8 primary validation cohorts. For each held-out cohort the
models are trained on the other 8 cohorts together and evaluated once on the held-out cohort.
  Training: every feature is standardised within its own cohort (genes, module scores); clinical = age, sex,
            stage II, stage III (unpenalised, ridge 1e-3); Cox partial likelihood stratified by cohort (each cohort
            keeps its own baseline hazard); ridge penalty on the expression features.
  Models:   P1 clinical | P2 + 869 model genes | P3 + 5 modules | P5 + 50 Hallmark scores | P6 + all common genes
  Penalty:  chosen inside the training cohorts by inner leave-one-cohort-out (4 grouped folds), mean held-out
            Harrell C; grids genes 1/10/100/1000, modules 0.01/0.1/1/10, Hallmark-50 0.1/1/10/100.
  Endpoints in each held-out cohort: Harrell C; differences (paired bootstrap 1,000) for
            (i) pooled models vs pooled clinical, and
            (ii) pooled models vs the frozen single-cohort models of Section 4.6 (8 primary cohorts; GSE68465 not
                 used for (ii) because the frozen models were trained on it).
            (iii) difference-in-differences: (pooled model - pooled clinical) - (frozen model - frozen clinical),
                 i.e. whether pooling increases the expression gain itself, not only the clinical coefficients.
            Random-effects pooling over held-out cohorts.
  Decision rule (fixed before running): pooled training is called an accuracy gain if the pooled difference
            P-model minus its frozen single-cohort counterpart is > 0 with a 95% CI excluding 0.
  Final model: each model refit on all 9 cohorts (penalty by 9-fold inner LOCO) and applied once to the secondary
            cohorts (TCGA-LUAD, GSE50081) when available; coefficients saved.

Usage (from HCAF_Project):  TCGA=<tcga_matched.csv> python models/rank1/loco_pooled.py [n_threads]
"""
import json
import sys
import time as _time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multicohort_validation as mv
rc = mv.rc

OUT = Path("outputs/loco_pooled")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "analysis_plan.json").write_text(json.dumps({"design": __doc__.split("Usage")[0].strip()}, indent=2))
FROZ = json.loads(Path("outputs/multicohort/frozen_models.json").read_text())
BF = {k: np.array(v) for k, v in FROZ["coefficients"].items()}
GRIDS = {"P2": [1.0, 10.0, 100.0, 1000.0], "P3": [0.01, 0.1, 1.0, 10.0], "P5": [0.1, 1.0, 10.0, 100.0],
         "P6": [1.0, 10.0, 100.0, 1000.0]}
LABEL = {"P1": "clinical", "P2": "+869 genes", "P3": "+5 modules", "P5": "+50 Hallmark", "P6": "+all genes"}
FROZEN_OF = {"P1": "M1", "P2": "M2", "P3": "M3"}
T0 = _time.time()

H50 = {k: sorted(set(v) & set(mv.COMMON)) for k, v in mv.SETS.items()}
H50 = {k: v for k, v in H50.items() if len(v) >= 5}


def scores(F, sets):
    base = F.reindex(columns=mv.COMMON).astype(float).mean(axis=1)
    return pd.DataFrame({m: (F.reindex(columns=g).astype(float).mean(axis=1) - base).to_numpy() for m, g in sets.items()})


def cohort_block(name, df, F):
    F = F.reset_index(drop=True)
    return {"name": name, "t": df["time"].to_numpy(float), "e": df["event"].to_numpy(int),
            "C": mv.clin_X(df), "G": rc.within_cohort_z(F.reindex(columns=mv.G869)),
            "M": rc.within_cohort_z(mv.module_scores(F)), "H": rc.within_cohort_z(scores(F, H50)),
            "A": rc.within_cohort_z(F.reindex(columns=mv.COMMON)), "df": df}


DATA = [cohort_block("GSE68465", mv.GSE, mv.F68.reset_index(drop=True))]
DATA += [cohort_block(g, mv.EXT[g]["df"], mv.EXT[g]["F"]) for g in mv.PRIMARY]
SECONDARY = [cohort_block(n, c["df"], c["F"]) for n, c in mv.EXT.items() if not c["primary"]]
NC = mv.NC
print(f"LOCO over {len(DATA)} cohorts, {sum(len(d['t']) for d in DATA)} patients, {sum(d['e'].sum() for d in DATA)} deaths | "
      f"genes 869, modules {DATA[0]['M'].shape[1]}, Hallmark {len(H50)}, all genes {len(mv.COMMON)} | secondary: "
      f"{[d['name'] for d in SECONDARY]}", flush=True)


def X_of(d, m):
    part = {"P1": None, "P2": "G", "P3": "M", "P5": "H", "P6": "A"}[m]
    return d["C"] if part is None else np.hstack([d["C"], d[part]])


def pen_of(m, lam, p):
    v = np.full(p, 1e-3)
    v[NC:] = lam if lam is not None else 0.0
    return v


# ------------------------------------------------------------------ stratified ridge Cox
def _info(t, e):
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    return order, np.searchsorted(ts, ts, "left"), np.searchsorted(ts, ts, "right") - 1, e[order].astype(float)


def fit_strat(blocks, m, lam, beta0=None):
    Xs = [X_of(d, m) for d in blocks]
    infos = [_info(d["t"], d["e"]) for d in blocks]
    D = max(sum(d["e"].sum() for d in blocks), 1.0)
    pen = pen_of(m, lam, Xs[0].shape[1])

    def f(beta):
        ll, g = 0.0, np.zeros_like(beta)
        for X, (order, first, last, e) in zip(Xs, infos):
            Xo = X[order]
            eta = Xo @ beta
            c = eta.max()
            w = np.exp(eta - c)
            S = np.cumsum(w[::-1])[::-1][first]
            ll += np.sum(e * (eta - c - np.log(S)))
            h = np.cumsum(e / S)[last]
            g += -(Xo.T @ e - Xo.T @ (w * h))
        return -ll / D + 0.5 * np.sum(pen * beta ** 2), g / D + pen * beta

    x0 = np.zeros(Xs[0].shape[1]) if beta0 is None else beta0
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000})
    return r.x


def choose_lambda(blocks, m, n_folds):
    if m == "P1":
        return None, {}
    k = min(n_folds, len(blocks))
    folds = [list(range(i, len(blocks), k)) for i in range(k)]          # cohorts assigned round-robin
    res = {}
    for lam in GRIDS[m]:
        cs = []
        for te in folds:
            tr = [b for i, b in enumerate(blocks) if i not in te]
            beta = fit_strat(tr, m, lam)
            cs += [rc.harrell(blocks[i]["t"], blocks[i]["e"], X_of(blocks[i], m) @ beta) for i in te]
        res[lam] = float(np.mean(cs))
    return max(res, key=lambda l: (res[l], l)), res


def boot_did(t, e, a0, a1, b0, b1):
    """(C(a1) - C(a0)) - (C(b1) - C(b0)) on the same bootstrap samples."""
    rng = np.random.default_rng(0)
    d = []
    for _ in range(mv.N_BOOT):
        i = rng.integers(0, len(t), len(t))
        h = lambda x: rc.harrell(t[i], e[i], x[i])
        d.append((h(a1) - h(a0)) - (h(b1) - h(b0)))
    d = np.array(d)
    return float(np.std(d, ddof=1)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ------------------------------------------------------------------ LOCO
MODELS = ["P1", "P2", "P3", "P5", "P6"]


def run_fold(k):
    held = DATA[k]
    tr = [d for i, d in enumerate(DATA) if i != k]
    r = {"cohort": held["name"], "n": int(len(held["t"])), "deaths": int(held["e"].sum())}
    lp = {}
    for m in MODELS:
        try:
            lam, cv = choose_lambda(tr, m, 4)
            beta = fit_strat(tr, m, lam)
            lp[m] = X_of(held, m) @ beta
            r[f"lam_{m}"], r[f"C_{m}"] = lam, rc.harrell(held["t"], held["e"], lp[m])
        except Exception as ex:
            print(f"  {held['name']} {m}: ERROR {ex!r}", flush=True)
    if held["name"] != "GSE68465":
        for p, fz in FROZEN_OF.items():
            X = {"M1": held["C"], "M2": np.hstack([held["C"], held["G"]]), "M3": np.hstack([held["C"], held["M"]])}[fz]
            lp[fz] = X @ BF[fz]
            r[f"C_{fz}"] = rc.harrell(held["t"], held["e"], lp[fz])
    t, e = held["t"], held["e"]
    for m in MODELS[1:]:
        if m in lp:
            r[f"se_{m}_P1"], r[f"ci_{m}_P1"] = mv.boot_diff(t, e, lp["P1"], lp[m])
            r[f"d_{m}_P1"] = r[f"C_{m}"] - r["C_P1"]
    for p, fz in FROZEN_OF.items():
        if fz in lp and p in lp:
            r[f"se_{p}_{fz}"], r[f"ci_{p}_{fz}"] = mv.boot_diff(t, e, lp[fz], lp[p])
            r[f"d_{p}_{fz}"] = r[f"C_{p}"] - r[f"C_{fz}"]
    for p, fz in (("P2", "M2"), ("P3", "M3")):
        if p in lp and fz in lp:
            r[f"se_did_{p}"], r[f"ci_did_{p}"] = boot_did(t, e, lp["P1"], lp[p], lp["M1"], lp[fz])
            r[f"did_{p}"] = (r[f"C_{p}"] - r["C_P1"]) - (r[f"C_{fz}"] - r["C_M1"])
    msg = (f"  held out {r['cohort']:9s} n={r['n']:3d} d={r['deaths']:3d} | " + " | ".join(
        f"{LABEL[m]} {r[f'C_{m}']:.3f}" for m in MODELS if f"C_{m}" in r)
        + (f" || frozen: clin {r['C_M1']:.3f} genes {r['C_M2']:.3f} modules {r['C_M3']:.3f}" if "C_M1" in r else "")
        + f"  ({_time.time() - T0:.0f}s)")
    print(msg, flush=True)
    return r, {kk: v.tolist() for kk, v in lp.items()}


from concurrent.futures import ThreadPoolExecutor          # numpy releases the GIL in the matrix products
with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
    out = list(ex.map(run_fold, range(len(DATA))))
rows = [o[0] for o in out]
lp_store = {o[0]["cohort"]: o[1] for o in out}

R = pd.DataFrame(rows)
R.to_csv(OUT / "per_cohort.csv", index=False)
json.dump(lp_store, open(OUT / "linear_predictors.json", "w"))

summary = {}
print("\n=== POOLED TRAINING: gain over pooled clinical (held-out cohorts, random effects) ===")
for m in MODELS[1:]:
    Q = R.dropna(subset=[f"d_{m}_P1"])
    v = mv.dl_pool(Q[f"d_{m}_P1"], Q[f"se_{m}_P1"])
    summary[f"{m}_vs_P1"] = v
    print(f"  {LABEL[m]:13s} {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] I2 {v['I2']:.0f}% k={v['k']}")
print("\n=== POOLED vs SINGLE-COHORT (frozen) TRAINING, same model type (8 primary cohorts) ===")
for p, fz in FROZEN_OF.items():
    Q = R.dropna(subset=[f"d_{p}_{fz}"])
    v = mv.dl_pool(Q[f"d_{p}_{fz}"], Q[f"se_{p}_{fz}"])
    v["accuracy_gain"] = bool(v["ci95"][0] > 0)
    summary[f"{p}_vs_{fz}"] = v
    print(f"  {LABEL[p]:13s} pooled minus single {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] I2 {v['I2']:.0f}% "
          f"k={v['k']} -> {'GAIN' if v['accuracy_gain'] else 'no significant gain'}")
print("\n=== DOES POOLING INCREASE THE EXPRESSION GAIN ITSELF? (pooled gain over pooled clinical) minus (single-cohort gain over single-cohort clinical) ===")
for p in ("P2", "P3"):
    Q = R.dropna(subset=[f"did_{p}"])
    v = mv.dl_pool(Q[f"did_{p}"], Q[f"se_did_{p}"])
    summary[f"did_{p}"] = v
    print(f"  {LABEL[p]:13s} {v['pooled']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] I2 {v['I2']:.0f}% k={v['k']}")
print("\n  mean C over held-out cohorts: " + " | ".join(f"{LABEL[m]} {R[f'C_{m}'].mean():.4f}" for m in MODELS if f"C_{m}" in R))

# ------------------------------------------------------------------ final models on all 9 cohorts
print("\n=== FINAL POOLED MODELS (all 9 cohorts) ===", flush=True)
final = {}
for m in MODELS:
    try:
        lam, cv = choose_lambda(DATA, m, 9)
        beta = fit_strat(DATA, m, lam)
        final[m] = {"lambda": lam, "inner_cv": {str(a): b for a, b in cv.items()}, "coef": beta.tolist()}
        print(f"  {LABEL[m]:13s} lambda {lam}", flush=True)
    except Exception as ex:
        print(f"  {m}: ERROR {ex!r}")
        traceback.print_exc(limit=2)
names = {"P1": [], "P2": mv.G869, "P3": list(mv.MODULES), "P5": list(H50), "P6": mv.COMMON}
for m, v in final.items():
    v["features"] = ["age_z", "female", "stage_II", "stage_III"] + list(names[m])
if "P3" in final:
    print("  pooled 5-module coefficients: " + ", ".join(f"{n} {c:+.3f}" for n, c in zip(names["P3"], final["P3"]["coef"][NC:])))
json.dump(final, open(OUT / "final_pooled_models.json", "w"))

sec = {}
if SECONDARY:
    print("\n=== SECONDARY COHORTS (never used for training): final pooled vs frozen single-cohort ===")
    for d in SECONDARY:
        t, e = d["t"], d["e"]
        lp = {m: X_of(d, m) @ np.array(final[m]["coef"]) for m in final}
        lp.update({"M1": d["C"] @ BF["M1"], "M2": np.hstack([d["C"], d["G"]]) @ BF["M2"], "M3": np.hstack([d["C"], d["M"]]) @ BF["M3"]})
        s = {k: rc.harrell(t, e, v) for k, v in lp.items()}
        for p, fz in FROZEN_OF.items():
            if p in lp:
                se, ci = mv.boot_diff(t, e, lp[fz], lp[p])
                s[f"d_{p}_{fz}"], s[f"ci_{p}_{fz}"] = s[p] - s[fz], ci
        sec[d["name"]] = s
        print(f"  {d['name']:10s} n={len(t)} d={int(e.sum())} | pooled: " + " ".join(f"{LABEL[m]} {s[m]:.3f}" for m in final)
              + f" | frozen: clin {s['M1']:.3f} genes {s['M2']:.3f} modules {s['M3']:.3f}")
        print("             pooled minus single: " + " | ".join(
            f"{LABEL[p]} {s[f'd_{p}_{fz}']:+.3f} [{s[f'ci_{p}_{fz}'][0]:+.3f},{s[f'ci_{p}_{fz}'][1]:+.3f}]" for p, fz in FROZEN_OF.items() if p in lp))

json.dump({"loco": summary, "secondary": sec}, open(OUT / "summary.json", "w"), indent=2, default=float)
print(f"\nSaved to {OUT.resolve()} ({_time.time() - T0:.0f}s)")
