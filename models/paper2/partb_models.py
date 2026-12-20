"""
Part B: does H&E morphology add to stage and a validated transcriptomic score? (analysis plan dated 27 Oct 2026)

Two modes, run in this order:
  develop  TCGA-LUAD only. Builds patient-level slide features, cross-fits the slide score (5-fold x 10 seeds,
           inner 3-fold tuning of PCA size and ridge penalty), estimates Models A-D by nested cross-validation,
           then fits and FREEZES everything on all TCGA patients (outputs/partb/frozen_partb_<model>.json + sha256).
           CPTAC outcome data are never read in this mode.
  test     Refuses to run unless the frozen file and its checksum exist. Applies the frozen models once to
           CPTAC-LUAD and reports the pre-specified comparisons and decision rules.

Models (Cox; clinical = age, sex, stage II/III/IV vs I):
  A clinical | B + transcriptomic score | C + slide score | D + both.   Primary: D vs B.  Secondary: C vs A.
  E clinical + H&E-predicted RNA score (added 29 Oct 2026 before CPTAC was opened): slide features -> standardised ->
    PCA 64 -> ridge regression (penalty by inner 5-fold CV) trained to predict the Part A RNA risk score; no survival
    data are used to build it. Comparison E vs A, same decision rule.
Transcriptomic score: module part of the frozen pooled four-module model of Part A (never trained on TCGA/CPTAC),
  module scores per sample (module mean minus mean of common genes), standardised within cohort.
Slide score (primary): tile features averaged per patient -> standardised -> PCA (8/16/32/64) -> ridge Cox
  (lambda 1/10/100/1000), linear predictor standardised within cohort.

Usage (from HCAF_Project):  python models/paper2/partb_models.py develop phikon
                            python models/paper2/partb_models.py test phikon
Reverse direction (pre-specified secondary analysis): DIRECTION=reverse develops on CPTAC and tests once on TCGA with
  exactly the same code; files are tagged _rev (frozen_partb_<enc>_rev.json, cptac_development_<enc>_rev.json,
  tcga_test_<enc>_rev.json). The forward files are never touched.
"""
import os
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

warnings.simplefilter("ignore")
MODE = sys.argv[1] if len(sys.argv) > 1 else "develop"
ENC = sys.argv[2] if len(sys.argv) > 2 else "phikon"
OUT = Path("outputs/partb")
OUT.mkdir(parents=True, exist_ok=True)
REV = os.environ.get("DIRECTION", "forward") == "reverse"
DEVC, TESTC = (("CPTAC-LUAD", "cptac_luad"), ("TCGA-LUAD", "tcga_luad")) if REV else \
              (("TCGA-LUAD", "tcga_luad"), ("CPTAC-LUAD", "cptac_luad"))
TAG = f"{ENC}_rev" if REV else ENC
FROZEN = OUT / f"frozen_partb_{TAG}.json"
DEVJ = OUT / (f"cptac_development_{TAG}.json" if REV else f"tcga_development_{ENC}.json")
TESTJ = OUT / (f"tcga_test_{TAG}.json" if REV else f"cptac_test_{ENC}.json")
DPM = 30.4375
SEEDS = list(range(100, 110))
KS, LAMS = [8, 16, 32, 64], [1.0, 10.0, 100.0, 1000.0]
N_BOOT = 1000
T0 = time.time()


# ------------------------------------------------------------------ Cox and metrics
def fit_cox(X, t, e, pen):
    order = np.argsort(t, kind="mergesort")
    ts, Xo, eo = t[order], X[order], e[order].astype(float)
    first, last = np.searchsorted(ts, ts, "left"), np.searchsorted(ts, ts, "right") - 1
    D = max(eo.sum(), 1.0)

    def f(b):
        eta = Xo @ b
        c = eta.max()
        w = np.exp(eta - c)
        S = np.cumsum(w[::-1])[::-1][first]
        ll = np.sum(eo * (eta - c - np.log(S)))
        h = np.cumsum(eo / S)[last]
        g = -(Xo.T @ eo - Xo.T @ (w * h))
        return -ll / D + 0.5 * np.sum(pen * b * b), g / D + pen * b

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x


def harrell(t, e, r):
    return float(concordance_index(t, -r, e))


def uno(t, e, r, tau):
    km = KaplanMeierFitter().fit(t, 1 - e)
    G = km.survival_function_at_times(t).to_numpy()
    num = den = 0.0
    for i in np.where((e == 1) & (t < tau))[0]:
        if G[i] <= 0:
            continue
        comp = t > t[i]
        w = 1.0 / G[i] ** 2
        num += w * (np.sum(r[i] > r[comp]) + 0.5 * np.sum(r[i] == r[comp]))
        den += w * comp.sum()
    return num / den if den else np.nan


def boot_diff(t, e, a, b, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        d.append(harrell(t[i], e[i], b[i]) - harrell(t[i], e[i], a[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def zs(x, mu=None, sd=None):
    mu = np.nanmean(x, axis=0) if mu is None else mu
    sd = np.nanstd(x, axis=0) if sd is None else sd
    sd = np.where(sd > 0, sd, 1.0)
    return np.nan_to_num((x - mu) / sd), mu, sd


# ------------------------------------------------------------------ data
def cohort(name, coll):
    c = pd.read_csv(f"outputs/feasibility_multimodal/{name}_cases.csv")
    c = c[c["survival_ok"].astype(bool)].copy()
    c["time"] = pd.to_numeric(c["time_days"], errors="coerce") / DPM
    c["event"] = c["dead"].astype(int)
    c["age"] = pd.to_numeric(c["age_days"], errors="coerce") / 365.25
    c["female"] = c["sex"].astype(str).str.lower().eq("female").astype(float)
    c = c[c["stage"].notna() & (c["time"] > 0)]
    # slide features: mean of all tiles of all the patient's slides
    man = pd.read_csv("data/slides/manifest.csv")
    man = man[man["collection_id"] == coll]
    feats = {}
    for pid, g in man.groupby("PatientID"):
        arrs = [np.load(f) for f in (Path("data/features") / ENC / f"{u}.npy" for u in g["SeriesInstanceUID"]) if f.exists()]
        arrs = [a for a in arrs if len(a)]
        if arrs:
            feats[pid] = np.concatenate(arrs).astype(np.float32).mean(axis=0)
    rna = pd.read_csv(f"data/rna_gdc/{name}_log2tpm.csv.gz", index_col=0)
    keep = c["patient"].isin(feats) & c["patient"].isin(rna.index)
    flow = {"eligible_with_survival_and_stage": int(len(c)), "with_slide_features": int(c["patient"].isin(feats).sum()),
            "with_rna": int(c["patient"].isin(rna.index).sum()), "analysed": int(keep.sum())}
    c = c[keep].reset_index(drop=True)
    F = np.stack([feats[p] for p in c["patient"]])
    return c, F, rna.loc[c["patient"]], flow


def rna_score(rna):
    """Module part of the frozen pooled four-module model from Part A, standardised within cohort."""
    fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    names = fin["P3"]["features"][4:]
    coef = np.array(fin["P3"]["coef"][4:])
    common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
    base = rna[common].mean(axis=1)
    M = np.column_stack([rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base for m in names])
    Mz, _, _ = zs(M)
    s = Mz @ coef
    cover = {m: f"{sum(g in rna.columns for g in mods[m])}/{len(mods[m])}" for m in names}
    return zs(s)[0], cover


def clin(c, age_mu=None, age_sd=None):
    age = c["age"].fillna(c["age"].median()).to_numpy()
    age_mu = age.mean() if age_mu is None else age_mu
    age_sd = age.std() if age_sd is None else age_sd
    st = c["stage"].to_numpy()
    X = np.column_stack([(age - age_mu) / age_sd, c["female"], st == 2, st == 3, st == 4]).astype(float)
    return X, age_mu, age_sd


# ------------------------------------------------------------------ slide model
def slide_fit(F, t, e, k, lam):
    Fz, mu, sd = zs(F)
    U, S, Vt = np.linalg.svd(Fz - Fz.mean(0), full_matrices=False)
    k = min(k, Vt.shape[0])
    P = Fz @ Vt[:k].T
    psd = P.std(0)
    psd[psd == 0] = 1
    b = fit_cox(P / psd, t, e, np.full(k, lam))
    return {"mu": mu, "sd": sd, "V": Vt[:k], "psd": psd, "b": b}


def slide_apply(m, F, within=False):
    Fz = zs(F)[0] if within else zs(F, m["mu"], m["sd"])[0]
    return (Fz @ m["V"].T / m["psd"]) @ m["b"]


def tune(F, t, e, seed):
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(t), int)
    for ev in (0, 1):                                       # stratified by event
        idx = np.where(e == ev)[0]
        folds[rng.permutation(idx)] = np.arange(len(idx)) % 3
    best, res = None, {}
    for k in KS:
        for lam in LAMS:
            cs = []
            for f in range(3):
                tr, te = folds != f, folds == f
                m = slide_fit(F[tr], t[tr], e[tr], k, lam)
                cs.append(harrell(t[te], e[te], slide_apply(m, F[te])))
            res[(k, lam)] = float(np.mean(cs))
    best = max(res, key=lambda kl: (res[kl], -kl[0], kl[1]))
    return best, res


def inner_oof(F, t, e, k, lam, seed):
    """Slide scores for training patients from models that did not see them (3-fold)."""
    rng = np.random.default_rng(seed + 7)
    folds = np.zeros(len(t), int)
    for ev in (0, 1):
        idx = np.where(e == ev)[0]
        folds[rng.permutation(idx)] = np.arange(len(idx)) % 3
    s = np.zeros(len(t))
    for f in range(3):
        tr, te = folds != f, folds == f
        s[te] = slide_apply(slide_fit(F[tr], t[tr], e[tr], k, lam), F[te])
    return s


ALPHAS = np.logspace(-2, 4, 13)
MODELS = "ABCDE"


def reg_fit(F, y, seed=0):
    """Slide features -> RNA risk score: standardise, PCA 64, ridge regression; penalty by 5-fold CV (MSE)."""
    Fz, mu, sd = zs(F)
    _, _, Vt = np.linalg.svd(Fz - Fz.mean(0), full_matrices=False)
    V = Vt[:min(64, Vt.shape[0])]
    P = Fz @ V.T
    pm, psd = P.mean(0), P.std(0)
    psd[psd == 0] = 1
    Pz, ym = (P - pm) / psd, y.mean()
    folds = np.random.default_rng(seed).permutation(len(y)) % 5

    def solve(X, yy, a):
        return np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ (yy - yy.mean()))

    mse = {a: np.mean([np.mean((Pz[folds == f] @ solve(Pz[folds != f], y[folds != f], a) + y[folds != f].mean() - y[folds == f]) ** 2)
                       for f in range(5)]) for a in ALPHAS}
    a = min(mse, key=mse.get)
    return {"mu": mu, "sd": sd, "V": V, "pm": pm, "psd": psd, "w": solve(Pz, y, a), "ym": ym, "alpha": a}


def reg_apply(m, F, within=False):
    Fz = zs(F)[0] if within else zs(F, m["mu"], m["sd"])[0]
    return ((Fz @ m["V"].T - m["pm"]) / m["psd"]) @ m["w"] + m["ym"]


def reg_oof(F, y, seed):
    """H&E-predicted RNA score for training patients from regressions that did not see them (3-fold)."""
    folds = np.random.default_rng(seed + 13).permutation(len(y)) % 3
    h = np.zeros(len(y))
    for f in range(3):
        h[folds == f] = reg_apply(reg_fit(F[folds != f], y[folds != f], seed), F[folds == f])
    return h


def design(C, R, S, model, H=None):
    cols = {"A": [C], "B": [C, R[:, None]], "C": [C, S[:, None]], "D": [C, R[:, None], S[:, None]],
            "E": [C, H[:, None] if H is not None else None]}[model]
    return np.hstack(cols)


def pen(X):
    return np.full(X.shape[1], 1e-3)


# ------------------------------------------------------------------ develop (TCGA only)
def develop():
    c, F, rna, flow = cohort(*DEVC)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, cover = rna_score(rna)
    C, age_mu, age_sd = clin(c)
    print(f"{DEVC[0]} patient flow (development{', REVERSE direction' if REV else ''}): {flow}", flush=True)
    print(f"  analysed {len(t)} patients, {int(e.sum())} deaths | slide features {F.shape[1]} ({ENC}) | "
          f"module genes present {cover}", flush=True)
    oof = {m: np.zeros((len(SEEDS), len(t))) for m in MODELS}
    hcf = np.zeros((len(SEEDS), len(t)))
    chosen = []
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(t), int)
        for ev in (0, 1):
            idx = np.where(e == ev)[0]
            folds[rng.permutation(idx)] = np.arange(len(idx)) % 5
        for f in range(5):
            tr, te = folds != f, folds == f
            (k, lam), _ = tune(F[tr], t[tr], e[tr], seed * 10 + f)
            chosen.append((k, lam))
            S_tr = zs(inner_oof(F[tr], t[tr], e[tr], k, lam, seed * 10 + f))[0]
            m = slide_fit(F[tr], t[tr], e[tr], k, lam)
            s_raw_tr = slide_apply(m, F[tr])
            S_te = zs(slide_apply(m, F[te]), s_raw_tr.mean(), s_raw_tr.std())[0]
            H_tr = zs(reg_oof(F[tr], R[tr], seed * 10 + f))[0]
            rm = reg_fit(F[tr], R[tr], seed * 10 + f)
            h_raw_tr = reg_apply(rm, F[tr])
            H_te = zs(reg_apply(rm, F[te]), h_raw_tr.mean(), h_raw_tr.std())[0]
            hcf[si, te] = reg_apply(rm, F[te])
            for mod in MODELS:
                Xtr = design(C[tr], R[tr], S_tr, mod, H_tr)
                b = fit_cox(Xtr, t[tr], e[tr], pen(Xtr))
                oof[mod][si, te] = design(C[te], R[te], S_te, mod, H_te) @ b
        cs = {mod: harrell(t, e, oof[mod][si]) for mod in MODELS}
        print(f"  seed {seed}: C  A {cs['A']:.3f}  B {cs['B']:.3f}  C {cs['C']:.3f}  D {cs['D']:.3f}  E {cs['E']:.3f} | "
              f"D-B {cs['D'] - cs['B']:+.3f}  C-A {cs['C'] - cs['A']:+.3f}  E-A {cs['E'] - cs['A']:+.3f} | "
              f"r(H&E-RNA, RNA) {np.corrcoef(hcf[si], R)[0, 1]:.2f}  ({time.time() - T0:.0f}s)", flush=True)
    per_seed = {mod: [harrell(t, e, oof[mod][i]) for i in range(len(SEEDS))] for mod in MODELS}
    avg = {mod: np.mean([zs(oof[mod][i])[0] for i in range(len(SEEDS))], axis=0) for mod in MODELS}
    res = {"flow": flow, "n": int(len(t)), "deaths": int(e.sum()), "module_cover": cover,
           "C_mean": {m: float(np.mean(v)) for m, v in per_seed.items()}, "C_sd": {m: float(np.std(v)) for m, v in per_seed.items()},
           "C_seed_avg": {m: harrell(t, e, avg[m]) for m in MODELS},
           "r_HE_RNA_crossfitted": float(np.mean([np.corrcoef(hcf[i], R)[0, 1] for i in range(len(SEEDS))]))}
    for a, b, lab in (("B", "D", "D-B (primary)"), ("A", "C", "C-A"), ("A", "B", "B-A"), ("A", "D", "D-A"), ("A", "E", "E-A")):
        d = [per_seed[b][i] - per_seed[a][i] for i in range(len(SEEDS))]
        ci = boot_diff(t, e, avg[a], avg[b])
        res[lab] = {"mean": float(np.mean(d)), "seeds_positive": int(np.sum(np.array(d) > 0)),
                    "seed_avg": res["C_seed_avg"][b] - res["C_seed_avg"][a], "ci95": ci}
    s1 = c["stage"].to_numpy() == 1
    res["stageI"] = {"n": int(s1.sum()), "deaths": int(e[s1].sum()),
                     "D-B": harrell(t[s1], e[s1], avg["D"][s1]) - harrell(t[s1], e[s1], avg["B"][s1]),
                     "ci95": boot_diff(t[s1], e[s1], avg["B"][s1], avg["D"][s1])}
    print(f"\n=== {DEVC[0]}, nested cross-validation (5 folds x 10 seeds) ===")
    for m in MODELS:
        print(f"  Model {m}: Harrell C {res['C_mean'][m]:.4f} (SD {res['C_sd'][m]:.4f}) | seed-averaged {res['C_seed_avg'][m]:.4f}")
    for lab in ("D-B (primary)", "C-A", "B-A", "D-A", "E-A"):
        v = res[lab]
        print(f"  {lab:14s} mean {v['mean']:+.4f}, positive in {v['seeds_positive']}/10 seeds | seed-averaged "
              f"{v['seed_avg']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print(f"  H&E-predicted RNA score vs measured RNA score: cross-fitted r = {res['r_HE_RNA_crossfitted']:.3f}")
    print(f"  stage I (n={res['stageI']['n']}, deaths {res['stageI']['deaths']}): D-B {res['stageI']['D-B']:+.4f} "
          f"[{res['stageI']['ci95'][0]:+.4f}, {res['stageI']['ci95'][1]:+.4f}]")
    kc = pd.Series([k for k, _ in chosen]).value_counts().to_dict()
    lc = pd.Series([l for _, l in chosen]).value_counts().to_dict()
    print(f"  tuning choices over 50 outer folds: PCA size {kc} | ridge {lc}")

    # ----- final models on all TCGA, then freeze
    (k, lam), grid = tune(F, t, e, 999)
    S_cf = np.mean([zs(inner_oof(F, t, e, k, lam, s))[0] for s in SEEDS], axis=0)
    S_cf = zs(S_cf)[0]
    final = slide_fit(F, t, e, k, lam)
    H_cf = zs(np.mean([zs(reg_oof(F, R, s))[0] for s in SEEDS], axis=0))[0]
    regm = reg_fit(F, R, 999)
    coefs = {m: fit_cox(design(C, R, S_cf, m, H_cf), t, e, pen(design(C, R, S_cf, m, H_cf))).tolist() for m in MODELS}
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "B_lp": design(C, R, S_cf, "B") @ np.array(coefs["B"]), "slide": S_cf}), "T", "E")
    full = cph.log_likelihood_
    red = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "B_lp": design(C, R, S_cf, "B") @ np.array(coefs["B"])}), "T", "E").log_likelihood_
    res["slide_HR_per_SD_adjusted"] = {"HR": float(np.exp(cph.params_["slide"])),
                                       "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["slide"])],
                                       "LRT_p": float(chi2.sf(2 * (full - red), 1))}
    print(f"  slide score in {DEVC[0]} (cross-fitted), adjusted for clinical + RNA: HR per SD {res['slide_HR_per_SD_adjusted']['HR']:.2f} "
          f"[{res['slide_HR_per_SD_adjusted']['ci95'][0]:.2f}, {res['slide_HR_per_SD_adjusted']['ci95'][1]:.2f}], "
          f"LRT p = {res['slide_HR_per_SD_adjusted']['LRT_p']:.3g}")
    frozen = {"encoder": ENC, "k": k, "lambda": lam, "tuning_grid": {f"{a}_{b}": v for (a, b), v in grid.items()},
              "slide_model": {key: np.asarray(val).tolist() for key, val in final.items()},
              "he_rna_model": {key: np.asarray(val).tolist() for key, val in regm.items()},
              "age_mu": float(age_mu), "age_sd": float(age_sd), "cox_coef": coefs,
              "covariates": ["age_z", "female", "stage_II", "stage_III", "stage_IV", "rna_score_z", "slide_score_z"],
              "model_E_covariates": ["age_z", "female", "stage_II", "stage_III", "stage_IV", "he_predicted_rna_score_z"],
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    FROZEN.write_text(json.dumps(frozen))
    digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    (OUT / f"frozen_partb_{TAG}.sha256").write_text(digest + "\n")
    json.dump(res, open(DEVJ, "w"), indent=2, default=float)
    print(f"\nFROZEN: {FROZEN} (PCA size {k}, ridge {lam}) | sha256 {digest[:16]}...  ({time.time() - T0:.0f}s)")
    print(f"{TESTC[0]} outcomes were not read in this mode. Run the test mode only after recording this checksum.")


# ------------------------------------------------------------------ test (CPTAC once)
def test():
    sha = OUT / f"frozen_partb_{TAG}.sha256"
    if not (FROZEN.exists() and sha.exists()):
        sys.exit("Frozen models not found: run 'develop' first.")
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != sha.read_text().strip():
        sys.exit("Checksum mismatch: the frozen file was changed after freezing. Stop.")
    fz = json.load(open(FROZEN))
    m = {k: np.array(v) for k, v in fz["slide_model"].items()}
    c, F, rna, flow = cohort(*TESTC)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, cover = rna_score(rna)
    C, _, _ = clin(c, fz["age_mu"], fz["age_sd"])
    S = zs(slide_apply(m, F, within=True))[0]
    regm = {k: np.array(v) for k, v in fz["he_rna_model"].items()}
    H = zs(reg_apply(regm, F, within=True))[0]
    lp = {mod: design(C, R, S, mod, H) @ np.array(fz["cox_coef"][mod]) for mod in MODELS}
    print(f"{TESTC[0]} patient flow (test{', REVERSE direction' if REV else ''}): {flow}\n  analysed {len(t)} patients, {int(e.sum())} deaths | module genes present {cover}")
    res = {"flow": flow, "n": int(len(t)), "deaths": int(e.sum()),
           "C": {mod: harrell(t, e, lp[mod]) for mod in MODELS},
           "UnoC_24m": {mod: uno(t, e, lp[mod], 24.0) for mod in MODELS},
           "r_HE_RNA": float(np.corrcoef(H, R)[0, 1])}
    print(f"\n=== {TESTC[0]}, frozen models applied once ===")
    for mod in MODELS:
        print(f"  Model {mod}: Harrell C {res['C'][mod]:.4f} | Uno C (24 m) {res['UnoC_24m'][mod]:.4f}")
    print(f"  H&E-predicted RNA score vs measured RNA score in {TESTC[0]}: r = {res['r_HE_RNA']:.3f}")
    for a, b, lab in (("B", "D", "D-B (primary)"), ("A", "C", "C-A"), ("A", "B", "B-A"), ("A", "D", "D-A"), ("A", "E", "E-A")):
        res[lab] = {"diff": res["C"][b] - res["C"][a], "ci95": boot_diff(t, e, lp[a], lp[b])}
        print(f"  {lab:14s} {res[lab]['diff']:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    df = pd.DataFrame({"T": t, "E": e, "B_lp": lp["B"], "slide": S})
    cph = CoxPHFitter().fit(df, "T", "E")
    red = CoxPHFitter().fit(df[["T", "E", "B_lp"]], "T", "E")
    res["slide_HR_per_SD_adjusted"] = {"HR": float(np.exp(cph.params_["slide"])),
                                       "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["slide"])],
                                       "LRT_p": float(chi2.sf(2 * (cph.log_likelihood_ - red.log_likelihood_), 1))}
    v = res["slide_HR_per_SD_adjusted"]
    print(f"  slide score adjusted for clinical + RNA: HR per SD {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}], LRT p = {v['LRT_p']:.3g}")
    slope = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "lp": lp["D"]}), "T", "E").params_["lp"]
    res["calibration_slope_D"] = float(slope)
    for lab, sel in (("stage I", c["stage"].to_numpy() == 1), ("stage IV excluded", c["stage"].to_numpy() != 4)):
        if sel.sum() > 20 and e[sel].sum() >= 5:
            d = harrell(t[sel], e[sel], lp["D"][sel]) - harrell(t[sel], e[sel], lp["B"][sel])
            res[lab] = {"n": int(sel.sum()), "deaths": int(e[sel].sum()), "D-B": d,
                        "ci95": boot_diff(t[sel], e[sel], lp["B"][sel], lp["D"][sel])}
            print(f"  {lab} (n={res[lab]['n']}, deaths {res[lab]['deaths']}): D-B {d:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    print(f"  calibration slope of Model D in {TESTC[0]}: {slope:.2f} (1 = ideal)")
    dev = json.load(open(DEVJ))
    tc_lo = dev["D-B (primary)"]["ci95"][0]
    cp = res["D-B (primary)"]["diff"]
    dn, tn = DEVC[0].split("-")[0], TESTC[0].split("-")[0]
    verdict = ("SUPPORTED: slides add beyond stage and RNA" if tc_lo > 0 and cp > 0 else
               f"SUGGESTED, NOT CONFIRMED: {dn} positive, {tn} not" if tc_lo > 0 else
               f"NOT SUPPORTED: {dn} interval includes zero")
    tc2 = dev["C-A"]["ci95"][0]
    verdict2 = ("SUPPORTED" if tc2 > 0 and res["C-A"]["diff"] > 0 else "SUGGESTED, NOT CONFIRMED" if tc2 > 0 else "NOT SUPPORTED")
    tc3 = dev["E-A"]["ci95"][0]
    verdict3 = ("SUPPORTED" if tc3 > 0 and res["E-A"]["diff"] > 0 else "SUGGESTED, NOT CONFIRMED" if tc3 > 0 else "NOT SUPPORTED")
    res["decision_H1"], res["decision_H2"], res["decision_E"] = verdict, verdict2, verdict3
    print(f"\n=== PRE-SPECIFIED DECISIONS ===\n  H1 (D vs B): {verdict}\n  H2 (C vs A): {verdict2}\n"
          f"  E vs A (H&E-predicted RNA score beyond clinical): {verdict3}")
    json.dump(res, open(TESTJ, "w"), indent=2, default=float)
    print(f"Saved to {OUT.resolve()}")


if __name__ == "__main__":
    {"develop": develop, "test": test}[MODE]()
