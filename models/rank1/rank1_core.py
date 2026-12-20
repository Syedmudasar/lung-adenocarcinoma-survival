"""
Rank 1 model: clinically anchored penalized Cox (core library).

  log h(t|x) = log h0(t) + b_c'x_c + b_g'x_g
  clinical terms ~unpenalized (ridge 1e-3), gene terms ridge-penalized (lambda tuned in inner CV)

Contains: data loading for GSE68465 + TCGA-LUAD, leak-free preprocessing, the Cox solver,
Breslow baseline hazard, and survival metrics (Harrell C, Uno C, time-dependent AUC,
IPCW Brier score / IBS, calibration, LRT, KM groups). numpy/scipy/lifelines only.
"""
import re
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

DAYS_PER_MONTH = 30.4375
CLIN_COLS = ["age", "female", "T2", "T3", "T4", "N1", "N2"]
NCLIN = len(CLIN_COLS)
CLIN_RIDGE = 1e-3


# ----------------------------------------------------------------------------- data
def _parse_gse_tn(s):
    m = re.match(r"^pN(\w)pT(\w)$", str(s).strip())
    if not m:
        return np.nan, np.nan
    n, t = m.group(1), m.group(2)
    return (np.nan if n == "X" else min(int(n), 2)), (np.nan if t == "X" else int(t))


def _parse_tcga(s, letter):
    m = re.match(rf"^{letter}(\d|X)", str(s).strip())
    if not m or m.group(1) == "X":
        return np.nan
    return min(int(m.group(1)), 2) if letter == "N" else int(m.group(1))


def load_gse(root):
    surv = pd.read_csv(root / "survival_labels.csv")
    clin = pd.read_csv(root / "clinical_covariates.csv")
    genes = pd.read_csv(root / "gene_expression_verified_symbols.csv")
    ids = surv["sample_id"].astype(str).tolist()
    for name, d in [("clinical", clin), ("genes", genes)]:
        if d["sample_id"].astype(str).tolist() != ids:
            raise ValueError(f"{name} IDs/order do not match survival labels.")
    tn = clin["disease_stage"].map(_parse_gse_tn)
    df = pd.DataFrame({
        "sample_id": surv["sample_id"].astype(str),
        "time": pd.to_numeric(surv["survival_time_months"], errors="coerce"),
        "event": pd.to_numeric(surv["event"], errors="coerce"),
        "age": pd.to_numeric(clin["age"], errors="coerce"),
        "female": clin["Sex"].astype(str).str.strip().str.lower().eq("female").astype(float),
        "pN": [x[0] for x in tn], "pT": [x[1] for x in tn],
    })
    keep = df["pN"].notna() & df["pT"].notna() & (df["time"] > 0) & df["event"].notna()
    gene_cols = [c for c in genes.columns if c != "sample_id"]
    G = genes.loc[keep.to_numpy(), gene_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    return df[keep].reset_index(drop=True), G, int((~keep).sum())


def load_tcga(clin_csv, expr_csv, gene_cols):
    tc_clin = pd.read_csv(clin_csv)
    hdr = pd.read_csv(expr_csv, nrows=0).columns
    shared = [g for g in gene_cols if g in hdr]
    tc_expr = pd.read_csv(expr_csv, usecols=["patient_id"] + shared)
    tc_expr["patient_id"] = tc_expr["patient_id"].astype(str)
    tc_clin["patient_id"] = tc_clin["patient_id"].astype(str)
    tc = tc_clin.merge(tc_expr, on="patient_id", how="inner")
    df = pd.DataFrame({
        "patient_id": tc["patient_id"],
        "time": pd.to_numeric(tc["os_time_days"], errors="coerce") / DAYS_PER_MONTH,
        "event": pd.to_numeric(tc["os_event"], errors="coerce"),
        "age": pd.to_numeric(tc["age_years"], errors="coerce"),
        "female": tc["gender"].astype(str).str.strip().str.lower().eq("female").astype(float),
        "pT": tc["pT_raw"].map(lambda s: _parse_tcga(s, "T")),
        "pN": tc["pN_raw"].map(lambda s: _parse_tcga(s, "N")),
        "stage4": tc["ajcc_pathologic_tumor_stage"].astype(str).str.startswith("Stage IV"),
    })
    G = tc[shared].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    return df, G, shared


# ----------------------------------------------------------------------------- preprocessing
class Prep:
    """All statistics are fitted on the training patients passed to fit()."""

    def fit(self, df, G):
        self.age_fill = float(df["age"].median())
        a = df["age"].fillna(self.age_fill)
        self.age_mean, self.age_sd = float(a.mean()), float(a.std(ddof=0) or 1.0)
        self.g_med = G.median(axis=0)
        gf = G.fillna(self.g_med)
        self.g_mu, self.g_sd = gf.mean(axis=0), gf.std(axis=0, ddof=0).replace(0, np.nan)
        return self

    def clin(self, df):
        a = (df["age"].fillna(self.age_fill) - self.age_mean) / self.age_sd
        return np.column_stack([a, df["female"], df["pT"] == 2, df["pT"] == 3, df["pT"] == 4,
                                df["pN"] == 1, df["pN"] == 2]).astype(float)

    def genes(self, G):
        return ((G.fillna(self.g_med) - self.g_mu) / self.g_sd).fillna(0.0).to_numpy(float)

    def full(self, df, G):
        return np.hstack([self.clin(df), self.genes(G)])

    def to_dict(self, gene_names):
        return {"age_fill": self.age_fill, "age_mean": self.age_mean, "age_sd": self.age_sd,
                "gene_median": dict(zip(gene_names, self.g_med.to_numpy().tolist())),
                "gene_mean": dict(zip(gene_names, self.g_mu.to_numpy().tolist())),
                "gene_sd": dict(zip(gene_names, self.g_sd.fillna(0).to_numpy().tolist()))}


def within_cohort_z(G):
    """External cohort: genes standardized within the cohort (no outcome used)."""
    g = G.fillna(G.median(axis=0))
    sd = g.std(axis=0, ddof=0).replace(0, np.nan)
    return ((g - g.mean(axis=0)) / sd).fillna(0.0).to_numpy(float)


# ----------------------------------------------------------------------------- Cox solver
def _nll_grad(beta, X, info, pen):
    order, first, last, e = info
    Xs = X[order]
    eta = Xs @ beta
    eta = eta - eta.max()
    w = np.exp(eta)
    S = np.cumsum(w[::-1])[::-1]
    Si = S[first]
    d = max(e.sum(), 1.0)
    ll = np.sum(e * (eta - np.log(Si)))
    h = np.cumsum(e / Si)[last]
    grad = -(Xs.T @ e - Xs.T @ (w * h)) / d
    return -ll / d + 0.5 * np.sum(pen * beta ** 2), grad + pen * beta


def fit_cox(X, t, e, pen, maxiter=3000):
    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    first = np.searchsorted(ts, ts, side="left")
    last = np.searchsorted(ts, ts, side="right") - 1
    info = (order, first, last, e[order].astype(float))
    res = minimize(_nll_grad, np.zeros(X.shape[1]), args=(X, info, pen), jac=True,
                   method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 2 * maxiter})
    return res.x, bool(res.success)


def pen_vec(p, lam):
    v = np.full(p, np.inf if lam is None else lam, float)
    v[:NCLIN] = CLIN_RIDGE
    return v


def fit_model(X, t, e, lam):
    """lam=None -> clinical-only (gene columns dropped). Returns full-length beta."""
    beta = np.zeros(X.shape[1])
    if lam is None:
        b, ok = fit_cox(X[:, :NCLIN], t, e, np.full(NCLIN, CLIN_RIDGE))
        beta[:NCLIN] = b
    else:
        beta, ok = fit_cox(X, t, e, pen_vec(X.shape[1], lam))
    return beta, ok


# ----------------------------------------------------------------------------- baseline hazard
def breslow(lp, t, e):
    """Breslow cumulative baseline hazard at the distinct event times (lp as given)."""
    ev_times = np.unique(t[e == 1])
    w = np.exp(lp)
    H = np.cumsum([e[t == u].sum() / w[t >= u].sum() for u in ev_times])
    return ev_times, H


def surv_prob(bh, lp, horizons):
    times, H = bh
    horizons = np.atleast_1d(horizons)
    idx = np.searchsorted(times, horizons, side="right") - 1
    H0 = np.where(idx >= 0, H[np.clip(idx, 0, None)], 0.0)
    return np.exp(-np.outer(np.exp(lp), H0))          # (n, len(horizons))


# ----------------------------------------------------------------------------- metrics
def harrell(t, e, risk):
    return float(concordance_index(t, -risk, e))


def _km_censoring(t, e):
    """Kaplan-Meier of the censoring distribution, G(x) = P(C > x), right-continuous."""
    ut = np.unique(t)
    G, s = [], 1.0
    for u in ut:
        n = np.sum(t >= u)
        dc = np.sum((t == u) & (e == 0))
        s *= 1.0 - dc / n if n > 0 else 1.0
        G.append(s)
    return ut, np.array(G)


def _G_at(cens, x):
    ut, G = cens
    idx = np.searchsorted(ut, np.atleast_1d(x), side="right") - 1
    return np.where(idx >= 0, G[np.clip(idx, 0, None)], 1.0)


def uno_c(t, e, risk, tau, cens=None):
    """Uno's IPCW C-index truncated at tau (weights 1/G(T_i)^2, as in scikit-survival)."""
    cens = cens or _km_censoring(t, e)
    g = _G_at(cens, t)
    num = den = 0.0
    for i in np.where((e == 1) & (t < tau))[0]:
        if g[i] <= 0:
            continue
        comp = t > t[i]
        if not comp.any():
            continue
        w = 1.0 / g[i] ** 2
        num += w * (np.sum(risk[i] > risk[comp]) + 0.5 * np.sum(risk[i] == risk[comp]))
        den += w * comp.sum()
    return float(num / den) if den > 0 else np.nan


def td_auc(t, e, risk, horizon, cens=None):
    """Cumulative/dynamic AUC at one horizon with IPCW for cases."""
    cens = cens or _km_censoring(t, e)
    cases = (t <= horizon) & (e == 1)
    ctrl = t > horizon
    if cases.sum() == 0 or ctrl.sum() == 0:
        return np.nan
    w = 1.0 / np.maximum(_G_at(cens, t[cases]), 1e-12)
    rc, rk = risk[cases], risk[ctrl]
    cmp = (rc[:, None] > rk[None, :]) + 0.5 * (rc[:, None] == rk[None, :])
    return float(np.sum(w[:, None] * cmp) / (w.sum() * ctrl.sum()))


def brier(t, e, surv_h, horizon, cens=None):
    """IPCW Brier score at one horizon (Graf et al.); surv_h = predicted S(horizon|x)."""
    cens = cens or _km_censoring(t, e)
    g_t = np.maximum(_G_at(cens, t), 1e-12)
    g_h = max(float(_G_at(cens, horizon)[0]), 1e-12)
    died = (t <= horizon) & (e == 1)
    alive = t > horizon
    return float(np.mean(died * surv_h ** 2 / g_t + alive * (1 - surv_h) ** 2 / g_h))


def ibs(t, e, bh, lp, grid, cens=None):
    cens = cens or _km_censoring(t, e)
    S = surv_prob(bh, lp, grid)
    bs = np.array([brier(t, e, S[:, k], h, cens) for k, h in enumerate(grid)])
    return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(bs, grid) / (grid[-1] - grid[0]))


def calibration(t, e, lp, bh, horizon, n_groups=5):
    """Calibration slope (Cox on lp) + grouped observed (KM) vs predicted risk at horizon."""
    d = pd.DataFrame({"T": t, "E": e, "lp": lp})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = CoxPHFitter().fit(d, "T", "E")
    s = c.summary.loc["lp"]
    pred = 1 - surv_prob(bh, lp, horizon)[:, 0]
    grp = pd.qcut(pred, n_groups, labels=False, duplicates="drop")
    rows = []
    for gk in np.unique(grp):
        m = grp == gk
        km = KaplanMeierFitter().fit(t[m], e[m])
        obs = 1 - float(km.survival_function_at_times(horizon).iloc[0])
        rows.append({"group": int(gk) + 1, "n": int(m.sum()), "events": int(e[m].sum()),
                     "predicted_risk": float(pred[m].mean()), "observed_risk_KM": obs})
    km_all = KaplanMeierFitter().fit(t, e)
    return {"slope": float(s["coef"]), "slope_ci95": [float(s["coef lower 95%"]), float(s["coef upper 95%"])],
            "mean_predicted_risk": float(pred.mean()),
            "observed_risk_KM": 1 - float(km_all.survival_function_at_times(horizon).iloc[0]),
            "groups": rows}


def lrt_added(t, e, clin_lp, gene_lp):
    """Does the gene score add to the clinical score? LRT (df=1) + HR per SD of the gene score."""
    z = lambda v: (v - v.mean()) / (v.std() or 1.0)
    d = pd.DataFrame({"T": t, "E": e, "clin": z(clin_lp), "gene": z(gene_lp)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = CoxPHFitter().fit(d[["T", "E", "clin"]], "T", "E")
        m1 = CoxPHFitter().fit(d, "T", "E")
    stat = 2 * (m1.log_likelihood_ - m0.log_likelihood_)
    s = m1.summary.loc["gene"]
    return {"lrt_chi2": float(stat), "lrt_p": float(chi2.sf(stat, 1)),
            "gene_HR_per_SD": float(s["exp(coef)"]),
            "gene_HR_ci95": [float(s["exp(coef) lower 95%"]), float(s["exp(coef) upper 95%"])]}


def risk_groups(lp, cutpoints):
    return np.digitize(lp, cutpoints)               # 0 = low, 1 = mid, 2 = high
