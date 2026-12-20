"""
Part B, clinical follow-up of the slide-predicted RNA score (H&E-RNA score) and pooling of both directions.
Written before running (30 Oct 2026). Nothing is refit on outcomes; every score comes from a frozen model or from
cross-fitting that uses no survival data.

  1. Stage I risk groups. Scores: measured RNA score (Part A frozen module score) and the H&E-predicted RNA score.
     TCGA: H&E-RNA score cross-fitted (3-fold, averaged over the 10 development seeds; built from RNA, never from
     survival). CPTAC: frozen TCGA regression applied once. Both scores standardised within cohort.
     High risk = above the 67th percentile of the same score among TCGA stage I patients (cutpoint fixed in TCGA,
     so in CPTAC the group size is free). Per cohort: n, deaths, 3-year overall survival by group (Kaplan-Meier),
     HR high vs low (Cox) and log-rank p; agreement of the two scores' groups (% and Cohen's kappa);
     fixed-effect pooled HR over the two cohorts.
  2. Decision curves in CPTAC only (external; frozen TCGA Cox coefficients for Models A, B, E). Baseline hazard
     re-estimated within CPTAC (identical for all models, as in Part A). Horizon 36 months, or 24 months if fewer
     than 30 CPTAC patients remain at risk at 36. Net benefit at thresholds 5-40%, all patients and stage I.
  3. Both directions pooled. If the reverse-direction test file exists (tcga_test_<enc>_rev.json), the forward
     CPTAC estimate and the reverse TCGA estimate of D-B, C-A and E-A are pooled by inverse variance
     (SE from the bootstrap interval / 3.92).

Usage (from HCAF_Project):  python models/paper2/partb_clinical.py midnight_t500
Outputs: outputs/partb/clinical_<enc>.json, fig_stageI_km_<enc>.{png,pdf}, fig_decision_curve_<enc>.{png,pdf}
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ENC_ARG = sys.argv[1] if len(sys.argv) > 1 else "midnight_t500"
sys.argv = [sys.argv[0], "develop", ENC_ARG]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402  (forward direction)
import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
from lifelines import CoxPHFitter, KaplanMeierFitter                  # noqa: E402
from lifelines.statistics import logrank_test                         # noqa: E402
from scipy.stats import norm                                          # noqa: E402

ENC, OUT = p.ENC, p.OUT
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8a84", "#1f1f1c", "#5a5a55"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a94",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
res = {"encoder": ENC}

# ------------------------------------------------------------------ frozen model (forward) with checksum check
FZ = OUT / f"frozen_partb_{ENC}.json"
digest = hashlib.sha256(FZ.read_bytes()).hexdigest()
if digest != (OUT / f"frozen_partb_{ENC}.sha256").read_text().strip():
    sys.exit("Checksum mismatch on the frozen file. Stop.")
fz = json.load(open(FZ))
regm = {k: np.array(v) for k, v in fz["he_rna_model"].items()}

# ------------------------------------------------------------------ scores
coh = {}
c, F, rna, _ = p.cohort("TCGA-LUAD", "tcga_luad")
R, _ = p.rna_score(rna)
H = p.zs(np.mean([p.zs(p.reg_oof(F, R, s))[0] for s in p.SEEDS], axis=0))[0]      # identical to develop's H_cf
coh["TCGA"] = dict(c=c, R=R, H=H)
c, F, rna, _ = p.cohort("CPTAC-LUAD", "cptac_luad")
R, _ = p.rna_score(rna)
H = p.zs(p.reg_apply(regm, F, within=True))[0]
C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
lp = {m: p.design(C, R, np.zeros(len(R)), m, H) @ np.array(fz["cox_coef"][m]) for m in "ABE"}
coh["CPTAC"] = dict(c=c, R=R, H=H, lp=lp)
for k, d in coh.items():
    d["t"], d["e"] = d["c"]["time"].to_numpy(), d["c"]["event"].to_numpy()
    d["s1"] = d["c"]["stage"].to_numpy() == 1
    print(f"{k}: {len(d['t'])} patients, {int(d['e'].sum())} deaths | stage I {int(d['s1'].sum())} "
          f"({int(d['e'][d['s1']].sum())} deaths) | r(H&E-RNA, RNA) = {np.corrcoef(d['H'], d['R'])[0, 1]:.3f}")

tc = coh["CPTAC"]["t"]
HZN = 36.0 if np.sum(tc >= 36.0) >= 30 else 24.0                  # horizon set by CPTAC follow-up (plan)
res["horizon_months"] = HZN

# ------------------------------------------------------------------ 1. stage I risk groups
T1 = coh["TCGA"]["s1"]
CUT = {"R": float(np.quantile(coh["TCGA"]["R"][T1], 2 / 3)), "H": float(np.quantile(coh["TCGA"]["H"][T1], 2 / 3))}
LAB = {"R": "Measured RNA score", "H": "H&E-predicted RNA score"}
res["cutpoints_SD_units"] = CUT


def km_at(t, e, h):
    km = KaplanMeierFitter().fit(t, e)
    return float(km.survival_function_at_times(h).iloc[0]) if t.max() >= h else float("nan")


def group_stats(t, e, hi):
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "hi": hi.astype(float)}), "T", "E")
    return {"n": int(len(t)), "deaths": int(e.sum()), "n_high": int(hi.sum()), "deaths_high": int(e[hi].sum()),
            "OS_low": km_at(t[~hi], e[~hi], HZN), "OS_high": km_at(t[hi], e[hi], HZN),
            "HR": float(np.exp(cph.params_["hi"])), "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["hi"])],
            "logHR": float(cph.params_["hi"]), "se": float(cph.standard_errors_["hi"]),
            "logrank_p": float(logrank_test(t[hi], t[~hi], e[hi], e[~hi]).p_value)}


print("\n=== 1. STAGE I RISK GROUPS (high = top third; cutpoint fixed in TCGA stage I) ===")
res["stageI"] = {}
for k, d in coh.items():
    s1, t, e = d["s1"], d["t"][d["s1"]], d["e"][d["s1"]]
    res["stageI"][k] = {}
    for sc in "RH":
        hi = d[sc][s1] > CUT[sc]
        g = group_stats(t, e, hi)
        res["stageI"][k][sc] = g
        print(f"  {k:5s} {LAB[sc]:24s} high {g['n_high']:3d}/{g['n']} | {HZN:.0f}-month OS {g['OS_high']:.0%} vs {g['OS_low']:.0%} | "
              f"HR {g['HR']:.2f} [{g['ci95'][0]:.2f}, {g['ci95'][1]:.2f}] | log-rank p {g['logrank_p']:.3g}")
    a, b = d["R"][s1] > CUT["R"], d["H"][s1] > CUT["H"]
    po, pe = np.mean(a == b), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    res["stageI"][k]["agreement"] = {"percent": float(po), "kappa": float((po - pe) / (1 - pe))}
    print(f"  {k:5s} same group by both scores: {po:.0%} (kappa {(po - pe) / (1 - pe):.2f})")
res["stageI"]["pooled"] = {}
for sc in "RH":
    w = np.array([1 / res["stageI"][k][sc]["se"] ** 2 for k in coh])
    b = np.array([res["stageI"][k][sc]["logHR"] for k in coh])
    est, se = float(np.sum(w * b) / w.sum()), float(w.sum() ** -0.5)
    q = float(np.sum(w * (b - est) ** 2))
    res["stageI"]["pooled"][sc] = {"HR": float(np.exp(est)), "ci95": [float(np.exp(est - 1.96 * se)), float(np.exp(est + 1.96 * se))],
                                   "p": float(2 * norm.sf(abs(est / se))), "I2": float(max(0.0, (q - 1) / q)) if q > 0 else 0.0}
    v = res["stageI"]["pooled"][sc]
    print(f"  pooled {LAB[sc]:24s} HR {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}], p {v['p']:.3g}, I2 {v['I2']:.0%}")

# figure: stage I Kaplan-Meier, rows = cohort, columns = score
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
TICKS = [0, 12, 24, 36, 48, 60]
for i, (k, d) in enumerate(coh.items()):
    s1, t, e = d["s1"], d["t"][d["s1"]], d["e"][d["s1"]]
    for j, sc in enumerate("RH"):
        ax = axs[i, j]
        hi = d[sc][s1] > CUT[sc]
        xmax = 60 if k == "TCGA" else int(min(60, 12 * np.ceil(t.max() / 12)))
        for grp, col, name in ((~hi, BLUE, "Low risk"), (hi, ORANGE, "High risk, top third")):
            km = KaplanMeierFitter().fit(t[grp], e[grp])
            sf = km.survival_function_
            ax.step(sf.index, sf.iloc[:, 0], where="post", color=col, lw=1.8, label=f"{name} (n = {int(grp.sum())})")
            cens = t[grp][(e[grp] == 0) & (t[grp] <= xmax)]
            ax.plot(cens, km.survival_function_at_times(cens).to_numpy(), "|", color=col, ms=4, mew=0.8)
            for x in [x for x in TICKS if x <= xmax]:                         # numbers at risk
                ax.text(x, -0.30 if col == BLUE else -0.38, str(int(np.sum(t[grp] >= x))), color=col, ha="center",
                        fontsize=6.5, transform=ax.get_xaxis_transform())
        g = res["stageI"][k][sc]
        ax.text(0.03, 0.06, f"HR {g['HR']:.2f} ({g['ci95'][0]:.2f}–{g['ci95'][1]:.2f})\nlog-rank p = {g['logrank_p']:.2g}",
                transform=ax.transAxes, fontsize=7, color=INK, va="bottom")
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1.02)
        ax.set_xticks([x for x in TICKS if x <= xmax])
        ax.grid(axis="y", color="#e6e6e2", lw=0.6)
        ax.set_title(f"{k}, stage I · {LAB[sc]}", fontsize=8, color=INK, loc="left", fontweight="bold")
        if j == 0:
            ax.set_ylabel("Overall survival")
            ax.text(-0.10, -0.34, "At risk", ha="right", fontsize=6.5, color=MUTED, transform=ax.transAxes)
        ax.set_xlabel("Months since diagnosis", labelpad=2)
        ax.legend(frameon=False, fontsize=6.8, loc="upper right")
fig.tight_layout(h_pad=3.2)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_stageI_km_{ENC}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ 2. decision curves (CPTAC, external)
d = coh["CPTAC"]
t, e = d["t"], d["e"]
print(f"\n=== 2. DECISION CURVES, CPTAC (frozen Models A, B, E; horizon {HZN:.0f} months; "
      f"{int(np.sum(t >= HZN))} patients still at risk) ===")


def risk_at(lp, t, e, h):
    """Predicted risk at h with the baseline hazard re-estimated in this cohort (Breslow), lp held fixed."""
    r = np.exp(lp - lp.max())
    H0 = sum(1.0 / r[t >= ti].sum() for ti in np.sort(t[(e == 1) & (t <= h)]))
    return 1 - np.exp(-H0 * r)


def net_benefit(risk, t, e, h, pt):
    sel = risk >= pt
    if sel.sum() == 0:
        return 0.0
    ev = 1 - km_at(t[sel], e[sel], h) if t[sel].max() >= h else 1 - float(KaplanMeierFitter().fit(t[sel], e[sel]).survival_function_.iloc[-1, 0])
    return float(sel.mean() * ev - sel.mean() * (1 - ev) * pt / (1 - pt))


THS = np.round(np.arange(0.05, 0.401, 0.05), 2)
res["decision_curve"] = {"horizon_months": HZN}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
for ax, (lab, sel) in zip(axs, (("All patients", np.ones(len(t), bool)), ("Stage I", d["s1"]))):
    tt, ee = t[sel], e[sel]
    rk = {m: risk_at(d["lp"][m][sel], tt, ee, HZN) for m in "ABE"}
    base = 1 - km_at(tt, ee, HZN)
    nb = {"Treat all": [float(base - (1 - base) * pt / (1 - pt)) for pt in THS]}
    for m, name in (("A", "Clinical (Model A)"), ("E", "Clinical + H&E-predicted RNA (E)"), ("B", "Clinical + measured RNA (B)")):
        nb[name] = [net_benefit(rk[m], tt, ee, HZN, pt) for pt in THS]
    res["decision_curve"][lab] = {"thresholds": THS.tolist(), "n": int(sel.sum()), "deaths": int(ee.sum()),
                                  "event_rate_at_horizon": float(base), "net_benefit": nb}
    print(f"  {lab} (n={sel.sum()}, deaths {int(ee.sum())}, {HZN:.0f}-month death rate {base:.0%})")
    print("    threshold " + " ".join(f"{x:>6.0%}" for x in THS))
    for name, v in nb.items():
        print(f"    {name:34s}" + " ".join(f"{x * 100:+6.1f}" for x in v) + "  (net benefit per 100)")
    sty = {"Treat all": (GREY, "--"), "Clinical (Model A)": (INK, "-"), "Clinical + H&E-predicted RNA (E)": (ORANGE, "-"),
           "Clinical + measured RNA (B)": (BLUE, "-")}
    for name, v in nb.items():
        col, ls = sty[name]
        ax.plot(THS * 100, np.array(v) * 100, color=col, ls=ls, lw=1.8 if name != "Treat all" else 1.2, label=name,
                marker="o" if name != "Treat all" else None, ms=3)
    ax.axhline(0, color="#9a9a94", lw=0.8)
    ax.set_xlabel(f"Threshold risk of death by {HZN:.0f} months (%)")
    ax.set_ylabel("Net benefit per 100 patients")
    ax.set_title(f"CPTAC (external) · {lab}", fontsize=8, color=INK, loc="left", fontweight="bold")
    ax.set_ylim(bottom=min(-2, min(min(v) for v in nb.values() if v) * 100 - 1))
    ax.grid(axis="y", color="#e6e6e2", lw=0.6)
axs[0].legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_decision_curve_{ENC}.{ext}", dpi=600 if ext == "png" else None, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ 3. both directions pooled
rev = OUT / f"tcga_test_{ENC}_rev.json"
fwd = json.load(open(OUT / f"cptac_test_{ENC}.json"))
if rev.exists():
    rv = json.load(open(rev))
    print("\n=== 3. BOTH DIRECTIONS (forward: TCGA->CPTAC; reverse: CPTAC->TCGA), inverse-variance pooled ===")
    res["both_directions"] = {}
    for lab in ("D-B (primary)", "C-A", "E-A", "B-A"):
        est = np.array([fwd[lab]["diff"], rv[lab]["diff"]])
        se = np.array([(x[lab]["ci95"][1] - x[lab]["ci95"][0]) / 3.92 for x in (fwd, rv)])
        w = 1 / se ** 2
        pe, pse = float(np.sum(w * est) / w.sum()), float(w.sum() ** -0.5)
        res["both_directions"][lab] = {"forward_CPTAC": float(est[0]), "reverse_TCGA": float(est[1]),
                                       "pooled": pe, "ci95": [pe - 1.96 * pse, pe + 1.96 * pse]}
        print(f"  {lab:14s} forward {est[0]:+.4f} | reverse {est[1]:+.4f} | pooled {pe:+.4f} "
              f"[{pe - 1.96 * pse:+.4f}, {pe + 1.96 * pse:+.4f}]")
    print(f"  reverse-direction decisions: H1 {rv['decision_H1']} | H2 {rv['decision_H2']} | E {rv['decision_E']}")
else:
    print(f"\n(3. skipped: {rev.name} not found; run the reverse direction first)")

json.dump(res, open(OUT / f"clinical_{ENC}.json", "w"), indent=2, default=float)
print(f"\nsaved {OUT / f'clinical_{ENC}.json'} and figures fig_stageI_km_{ENC}.png/pdf, fig_decision_curve_{ENC}.png/pdf")
