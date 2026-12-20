"""
Part B paper figures (no new analysis: the same frozen / cross-fitted scores as partb_clinical.py).
  fig_partb_forest      every Part B comparison (D-B, C-A, E-A, B-A): both encoders, both directions, pooled
  fig_partb_stageI_km   stage I Kaplan-Meier, rows TCGA / CPTAC, columns measured RNA, H&E-predicted (Phikon),
                        H&E-predicted (Midnight-12k); cutpoints = top third among TCGA stage I patients
  fig_partb_decision    CPTAC decision curves (36 months), all patients and stage I; Models A, B, E (both encoders)
Each as 600-dpi PNG and vector PDF in outputs/partb/.
Usage (from HCAF_Project):  python models/paper2/partb_figures.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = [sys.argv[0], "develop", "phikon"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402
import matplotlib                                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402
from lifelines import CoxPHFitter, KaplanMeierFitter                  # noqa: E402
from lifelines.statistics import logrank_test                         # noqa: E402
import pandas as pd                                                   # noqa: E402

OUT = p.OUT
ENCS = {"phikon": "Phikon", "midnight_t500": "Midnight-12k"}
BLUE, ORANGE, INK, MUTED, GRID, GREY = "#2a78d6", "#eb6834", "#1f1f1c", "#5a5a55", "#e6e6e2", "#8a8a84"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a94",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8})


FINAL = Path("outputs/final_figures")
FINAL.mkdir(parents=True, exist_ok=True)


def save(fig, name, final):
    for ext in ("png", "pdf"):
        for d, nm in ((OUT, name), (FINAL, final)):
            fig.savefig(d / f"{nm}.{ext}", dpi=600 if ext == "png" else None, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / name}.png / .pdf  and  {FINAL / final}.png / .pdf")


# ================================================================== 1. forest plot
def j(name):
    f = OUT / name
    return json.load(open(f)) if f.exists() else None


COMPS = [("D-B (primary)", "D − B (primary)\nslides beyond\nstage + RNA"), ("C-A", "C − A\nslides beyond\nstage"),
         ("E-A", "E − A\nH&E-predicted RNA\nbeyond stage"), ("B-A", "B − A (reference)\nmeasured RNA\nbeyond stage")]
SETTINGS = [("TCGA development", "dev"), ("CPTAC test", "test"), ("CPTAC development (reverse)", "rdev"),
            ("TCGA test (reverse)", "rtest"), ("Pooled tests", "pool")]
rows = []                                  # (label, encoder, est, lo, hi, is_pooled)
for enc, enc_lab in ENCS.items():
    src = {"dev": j(f"tcga_development_{enc}.json"), "test": j(f"cptac_test_{enc}.json"),
           "rdev": j(f"cptac_development_{enc}_rev.json"), "rtest": j(f"tcga_test_{enc}_rev.json"),
           "pool": (j(f"clinical_{enc}.json") or {}).get("both_directions")}
    for set_lab, key in SETTINGS:
        vals = {}
        for comp, _ in COMPS:
            d = src[key]
            if d is None or comp not in d:
                continue
            v = d[comp]
            est = v.get("seed_avg", v.get("diff", v.get("pooled")))
            vals[comp] = (est, v["ci95"][0], v["ci95"][1])
        rows.append((set_lab, enc, vals, key == "pool"))

fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.9), sharey=True, sharex=True, gridspec_kw={"wspace": 0.12})
ypos = []
y = 0
for i, (set_lab, enc, vals, pooled) in enumerate(rows):
    if i == len(SETTINGS):
        y += 0.8                                                     # gap between encoders
    ypos.append(y)
    y += 1
for ax, (comp, title) in zip(axs, COMPS):
    for (set_lab, enc, vals, pooled), yy in zip(rows, ypos):
        if comp not in vals:
            continue
        est, lo, hi = vals[comp]
        col = BLUE if enc == "phikon" else ORANGE
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.2, solid_capstyle="round", zorder=2)
        ax.plot(est, yy, marker="D" if pooled else "o", ms=5.5 if pooled else 4.2, color=col if pooled else "white",
                mec=col, mew=1.3, zorder=3)
    ax.axvline(0, color="#9a9a94", lw=0.8, zorder=1)
    ax.set_xticks([-0.05, 0, 0.05, 0.10])
    ax.set_xticklabels(["\u22120.05", "0", "0.05", "0.10"])
    ax.set_title(title, fontsize=7, color=INK, loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Change in Harrell's C")
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(ypos)
axs[0].set_yticklabels([r[0] for r in rows], fontsize=6.8, color=INK)
axs[0].invert_yaxis()
for (set_lab, enc, vals, pooled), yy in zip(rows, ypos):
    if set_lab == "TCGA development":
        axs[0].annotate(ENCS[enc], xy=(0, yy - 0.75), xycoords=("axes fraction", "data"), xytext=(-118, 0),
                        textcoords="offset points", fontsize=7.2, fontweight="bold",
                        color=BLUE if enc == "phikon" else ORANGE, va="center")
fig.legend(handles=[Line2D([], [], color=INK, marker="o", mfc="white", lw=1.2, ms=4.2, label="Single estimate (95% CI)"),
                    Line2D([], [], color=INK, marker="D", lw=1.2, ms=5.5, label="Pooled over both test directions")],
           loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.55, -0.06))
save(fig, "fig_partb_forest", "fig4_partb_forest")

# ================================================================== scores for the clinical figures
sc = {}
for enc in ENCS:
    p.ENC = enc                                                      # cohort() reads features of this encoder
    fz_path = OUT / f"frozen_partb_{enc}.json"
    if hashlib.sha256(fz_path.read_bytes()).hexdigest() != (OUT / f"frozen_partb_{enc}.sha256").read_text().strip():
        sys.exit(f"Checksum mismatch on {fz_path.name}. Stop.")
    fz = json.load(open(fz_path))
    regm = {k: np.array(v) for k, v in fz["he_rna_model"].items()}
    c, F, rna, _ = p.cohort("TCGA-LUAD", "tcga_luad")
    R, _ = p.rna_score(rna)
    H = p.zs(np.mean([p.zs(p.reg_oof(F, R, s))[0] for s in p.SEEDS], axis=0))[0]
    sc.setdefault("TCGA", dict(c=c, R=R))["H_" + enc] = H
    c, F, rna, _ = p.cohort("CPTAC-LUAD", "cptac_luad")
    R, _ = p.rna_score(rna)
    H = p.zs(p.reg_apply(regm, F, within=True))[0]
    C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
    d = sc.setdefault("CPTAC", dict(c=c, R=R))
    d["H_" + enc] = H
    for m in "AB":
        d["lp_" + m] = p.design(C, R, np.zeros(len(R)), m, H) @ np.array(fz["cox_coef"][m])
    d["lp_E_" + enc] = p.design(C, R, np.zeros(len(R)), "E", H) @ np.array(fz["cox_coef"]["E"])
for d in sc.values():
    d["t"], d["e"], d["s1"] = d["c"]["time"].to_numpy(), d["c"]["event"].to_numpy(), d["c"]["stage"].to_numpy() == 1

# ================================================================== 2. stage I Kaplan-Meier, 2 x 3
COLS = [("R", "Measured RNA score"), ("H_phikon", "H&E-predicted RNA score, Phikon"),
        ("H_midnight_t500", "H&E-predicted RNA score, Midnight-12k")]
T1 = sc["TCGA"]["s1"]
CUT = {k: float(np.quantile(sc["TCGA"][k][T1], 2 / 3)) for k, _ in COLS}
TICKS = [0, 12, 24, 36, 48, 60]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.3), sharey=True)
for i, coh in enumerate(("TCGA", "CPTAC")):
    d = sc[coh]
    s1 = d["s1"]
    t, e = d["t"][s1], d["e"][s1]
    for jj, (key, lab) in enumerate(COLS):
        ax = axs[i, jj]
        hi = d[key][s1] > CUT[key]
        for grp, col, name, row in ((~hi, BLUE, "Low risk", 0), (hi, ORANGE, "High risk (top third)", 1)):
            km = KaplanMeierFitter().fit(t[grp], e[grp])
            sf = km.survival_function_
            ax.step(sf.index, sf.iloc[:, 0], where="post", color=col, lw=1.5, label=f"{name}, n = {int(grp.sum())}")
            cens = t[grp][(e[grp] == 0) & (t[grp] <= 60)]
            ax.plot(cens, km.survival_function_at_times(cens).to_numpy(), "|", color=col, ms=3.5, mew=0.7)
            for x in TICKS:
                ax.text(x, -0.29 - 0.075 * row, str(int(np.sum(t[grp] >= x))), color=col, ha="center", fontsize=6,
                        transform=ax.get_xaxis_transform())
        cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "hi": hi.astype(float)}), "T", "E")
        hr, (lo, up) = np.exp(cph.params_["hi"]), np.exp(cph.confidence_intervals_.loc["hi"])
        pv = logrank_test(t[hi], t[~hi], e[hi], e[~hi]).p_value
        ax.text(0.04, 0.05, f"HR {hr:.2f} ({lo:.2f}–{up:.2f})\nlog-rank p = {pv:.2g}", transform=ax.transAxes,
                fontsize=6.6, color=INK, va="bottom")
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(TICKS)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("Months", labelpad=1)
        if i == 0:
            ax.set_title(lab, fontsize=7, color=INK, fontweight="bold", loc="left")
        if jj == 0:
            ax.set_ylabel(f"{coh}, stage I\noverall survival", fontsize=7)
            ax.text(-0.11, -0.29, "At risk", ha="right", fontsize=6, color=MUTED, transform=ax.transAxes)
fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.5, label="Low risk (lower two-thirds)"),
                    Line2D([], [], color=ORANGE, lw=1.5, label="High risk (top third; cutpoint fixed in TCGA stage I)")],
           loc="upper center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(h_pad=3.0, w_pad=0.8, rect=(0, 0, 1, 0.97))
save(fig, "fig_partb_stageI_km", "fig5_partb_stageI_km")

# ================================================================== 3. decision curves, CPTAC
d = sc["CPTAC"]
HZN = 36.0 if np.sum(d["t"] >= 36.0) >= 30 else 24.0


def km_at(t, e, h):
    km = KaplanMeierFitter().fit(t, e)
    return float(km.survival_function_at_times(min(h, t.max())).iloc[0])


def risk_at(lp, t, e, h):
    r = np.exp(lp - lp.max())
    H0 = sum(1.0 / r[t >= ti].sum() for ti in np.sort(t[(e == 1) & (t <= h)]))
    return 1 - np.exp(-H0 * r)


def net_benefit(risk, t, e, h, pt):
    sel = risk >= pt
    if sel.sum() == 0:
        return 0.0
    ev = 1 - km_at(t[sel], e[sel], h)
    return float(sel.mean() * ev - sel.mean() * (1 - ev) * pt / (1 - pt))


THS = np.round(np.arange(0.05, 0.401, 0.05), 2)
LINES = [("lp_A", "Clinical (Model A)", INK, "-"), ("lp_B", "Clinical + measured RNA (B)", BLUE, "-"),
         ("lp_E_midnight_t500", "Clinical + H&E-predicted RNA, Midnight-12k (E)", ORANGE, "-"),
         ("lp_E_phikon", "Clinical + H&E-predicted RNA, Phikon (E)", ORANGE, (0, (3, 2)))]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, (lab, sel) in zip(axs, (("All patients", np.ones(len(d["t"]), bool)), ("Stage I", d["s1"]))):
    t, e = d["t"][sel], d["e"][sel]
    base = 1 - km_at(t, e, HZN)
    ax.plot(THS * 100, [100 * (base - (1 - base) * pt / (1 - pt)) for pt in THS], color=GREY, ls="--", lw=1.0,
            label="Treat all")
    for key, name, col, ls in LINES:
        rk = risk_at(d[key][sel], t, e, HZN)
        ax.plot(THS * 100, [100 * net_benefit(rk, t, e, HZN, pt) for pt in THS], color=col, ls=ls, lw=1.5,
                marker="o", ms=2.8, label=name, mfc=col if ls == "-" else "white")
    ax.axhline(0, color="#9a9a94", lw=0.8)
    ax.set_ylim(-5, None)
    ax.set_xlim(4, 41)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel(f"Threshold risk of death by {HZN:.0f} months (%)")
    ax.set_ylabel("Net benefit per 100 patients")
    ax.set_title(f"CPTAC (external) · {lab}  (n = {int(sel.sum())}, deaths {int(e.sum())})", fontsize=7,
                 color=INK, fontweight="bold", loc="left")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, -0.17),
           handlelength=3)
fig.tight_layout()
save(fig, "fig_partb_decision", "figS2_partb_decision")
