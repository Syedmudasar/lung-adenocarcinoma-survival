"""
Final Part A figures (harmonised with Part B): 7 pt type, 7.2-inch two-column width, no titles inside figures
(titles go in the captions), one colour meaning across the paper (black = clinical, blue = RNA module score,
aqua = 869-gene model, orange = high risk / slides), 600-dpi PNG + vector PDF in outputs/final_figures/.
Reads only saved results; nothing is refitted.
  fig2_multicohort_forest   gain over the clinical model per primary cohort + random-effects pool  <- outputs/multicohort/
  fig3_stageI_km_decision   (a) stage I Kaplan-Meier, high vs low module risk, 8 cohorts pooled
                            (b) stage I decision curves, 3-year death                              <- outputs/stage1_utility/
  figS1_loco                pooled training minus single-cohort training per held-out cohort        <- outputs/loco_pooled/
Usage (from HCAF_Project):  python models/rank1/paper_figures.py
"""
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

OUT = Path("outputs/final_figures")
OUT.mkdir(parents=True, exist_ok=True)
BLUE, AQUA, ORANGE, INK, MUTED, GREY, GRID = "#2a78d6", "#1baf7a", "#eb6834", "#1f1f1c", "#5a5a55", "#8a8a84", "#e6e6e2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a94",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
                     "legend.frameon": False})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {OUT / name}.png / .pdf")


def ci(x):
    return ast.literal_eval(x) if isinstance(x, str) else list(x)


def dl_pool(y, se):
    y, se = np.asarray(y, float), np.asarray(se, float)
    w = 1 / se ** 2
    f = np.sum(w * y) / np.sum(w)
    Q, k = float(np.sum(w * (y - f) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = np.sum(ws * y) / np.sum(ws), np.sqrt(1 / np.sum(ws))
    return est, est - 1.96 * s, est + 1.96 * s, (max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0)


def forest(ax, R, series, xlabel):
    """series: (diff col, se col, ci col, label, colour, marker). One row per cohort + pooled diamond; the pooled
    estimate is written into the legend so no number floats outside the plot."""
    n, off = len(R), np.linspace(0.16, -0.16, len(series))
    for j, (d, se, c, lab, col, mk) in enumerate(series):
        y = np.arange(n)[::-1] + 2 + off[j]
        lo, hi = [ci(v)[0] for v in R[c]], [ci(v)[1] for v in R[c]]
        ax.hlines(y, lo, hi, color=col, lw=1.2)
        est, l, h, i2 = dl_pool(R[d], R[se])
        ax.plot(R[d], y, mk, ms=4.2, color=col, mec="white", mew=0.8,
                label=f"{lab}: pooled {est:+.3f} ({l:+.3f} to {h:+.3f}), I² {i2:.0f}%")
        yp = 0.6 + off[j] * 1.6
        ax.fill([l, est, h, est], [yp, yp + 0.17, yp, yp - 0.17], color=col, lw=0)
    ax.axvline(0, color="#9a9a94", lw=0.8)
    ax.set_yticks(list(np.arange(n)[::-1] + 2) + [0.6])
    ax.set_yticklabels([f"{c}  (n = {k}, deaths {e})" for c, k, e in zip(R["cohort"], R["n"], R["deaths"])]
                       + ["Pooled (random effects)"], color=INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.1, n + 2.9)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=6.6, handletextpad=0.4)


def fig2():
    R = pd.read_csv("outputs/multicohort/per_cohort.csv")
    R = R[R["primary"]].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    forest(ax, R, [("d_M2_M1", "se_M2_M1", "ci_M2_M1", "Clinical + 869 genes", AQUA, "s"),
                   ("d_M3_M1", "se_M3_M1", "ci_M3_M1", "Clinical + 4 modules", BLUE, "o")],
           "Gain in Harrell's C over the clinical model (95% CI)")
    save(fig, "fig2_multicohort_forest")


def fig3():
    P = pd.read_csv("outputs/stage1_utility/stageI_patients.csv")
    S = json.load(open("outputs/stage1_utility/summary.json"))
    G, D = S["A_stageI_groups"], S["B_decision_curves"]
    fig = plt.figure(figsize=(7.2, 3.2))
    ax = fig.add_axes([0.075, 0.30, 0.40, 0.64])
    axr = fig.add_axes([0.075, 0.02, 0.40, 0.12])
    axd = fig.add_axes([0.585, 0.30, 0.40, 0.64])
    grid = np.arange(0, 121, 24)
    rows = []
    for hv, lab, col in ((0, "Low risk (lower two-thirds)", BLUE), (1, "High risk (top third)", ORANGE)):
        d = P[P["high"] == hv]
        km = KaplanMeierFitter().fit(d["T"], d["E"])
        sf, cb = km.survival_function_, km.confidence_interval_
        ax.step(sf.index, sf.iloc[:, 0], where="post", color=col, lw=1.5, label=f"{lab}, n = {len(d)}")
        ax.fill_between(cb.index, cb.iloc[:, 0], cb.iloc[:, 1], step="post", color=col, alpha=0.12, lw=0)
        rows.append((col, [int((d["T"] >= g).sum()) for g in grid]))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(grid)
    ax.set_ylabel("Overall survival, stage I")
    ax.set_xlabel("Months after surgery", labelpad=1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    hr, st = G["pooled_HR"], G["stratified_HR"]
    ax.text(0.03, 0.05, f"Pooled HR {hr['HR']:.2f} ({hr['ci95'][0]:.2f}–{hr['ci95'][1]:.2f}), I² {hr['I2']:.0f}%\n"
            f"Cohort-stratified Cox p = {st['p']:.1g}", transform=ax.transAxes, fontsize=6.6, color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17), fontsize=6.6)
    axr.set_xlim(0, 120)
    axr.set_ylim(-0.6, 1.6)
    axr.axis("off")
    axr.text(-3, 1.55, "At risk", ha="right", va="center", fontsize=6.2, color=MUTED)
    for i, (col, nums) in enumerate(rows):
        for g, v in zip(grid, nums):
            axr.text(g, 1 - i, str(v), ha="center", va="center", fontsize=6.2, color=col)
    th = sorted(float(k) for k in D["M1"])
    get = lambda k: [100 * (D[k][str(t)] if str(t) in D[k] else D[k][repr(t)]) for t in th]
    x = [100 * t for t in th]
    axd.plot(x, get("all"), color=GREY, lw=1.0, ls="--", label="Treat all")
    axd.axhline(0, color="#9a9a94", lw=0.8)
    axd.plot(x, get("M1"), color=INK, lw=1.5, marker="o", ms=3, label="Clinical")
    axd.plot(x, get("M3"), color=BLUE, lw=1.5, marker="o", ms=3, label="Clinical + 4 modules")
    axd.set_ylim(-3, max(get("all") + get("M3")) + 1.5)
    axd.set_xticks(x)
    axd.set_xlabel("Threshold risk of death within 3 years (%)")
    axd.set_ylabel("Net benefit per 100 patients, stage I")
    axd.grid(axis="y", color=GRID, lw=0.6)
    axd.set_axisbelow(True)
    axd.legend(fontsize=6.6, loc="upper right")
    for a, letter in ((ax, "a"), (axd, "b")):
        a.text(-0.13, 1.03, letter, transform=a.transAxes, fontsize=9, fontweight="bold", color=INK)
    save(fig, "fig3_stageI_km_decision")


def figS1():
    R = pd.read_csv("outputs/loco_pooled/per_cohort.csv")
    R = R.dropna(subset=["d_P2_M2"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    forest(ax, R, [("d_P2_M2", "se_P2_M2", "ci_P2_M2", "869 genes", AQUA, "s"),
                   ("d_P3_M3", "se_P3_M3", "ci_P3_M3", "4 modules", BLUE, "o")],
           "Harrell's C, pooled training minus single-cohort training (95% CI)")
    save(fig, "figS1_loco")


if __name__ == "__main__":
    for f in (fig2, fig3, figS1):
        try:
            f()
        except Exception as ex:
            print(f"  {f.__name__}: ERROR {ex!r}")
    print(f"Figures in {OUT.resolve()}")
