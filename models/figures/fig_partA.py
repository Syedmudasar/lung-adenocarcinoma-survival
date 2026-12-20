"""
Part A figures at journal print size (reads saved results only; nothing is refitted, except S3 panel a, which
recomputes the frozen models' predicted 3-year risks exactly as calibration_partA.py does, without its bootstraps).

  Figure3   gain in C over the clinical model per primary cohort + random-effects pool   <- outputs/multicohort/per_cohort.csv
  Figure4   (a) stage I Kaplan-Meier by module risk, (b) stage I decision curves         <- outputs/stage1_utility/
  FigureS2  pooled training minus single-cohort training (leave one cohort out)          <- outputs/loco_pooled/per_cohort.csv
  FigureS3  (a) 3-year calibration, (b) calibration slope of M3 per cohort               <- outputs/calibration/ (+ inputs)
  FigureS4  subgroup gains in C and HR per SD                                            <- outputs/subgroups/summary.json

Usage (from HCAF_Project):  python models/figures/fig_partA.py [3 4 S2 S3 S4]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hdstyle as S                                                    # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.lines import Line2D                                    # noqa: E402
from matplotlib.transforms import blended_transform_factory as blend   # noqa: E402

GENES = ("Clinical + 869 genes", S.AQUA, "s")
MODS = ("Clinical + 4 modules", S.BLUE, "o")


# =================================================================== forest with numeric columns (Figure 3, S2)
def forest_table(R, series, xlabel, name, width=S.W, xlim=None, col_titles=None):
    """R: one row per cohort (cohort, n, deaths, and per series: estimate, SE, CI). series: list of
    (est col, se col, ci col, label, colour, marker). Draws cohort | patients | deaths | plot | one numeric column per
    series, and a random-effects (DerSimonian-Laird) pooled row."""
    n = len(R)
    row_h = 0.255
    top, bottom = 0.30, 0.46
    H = top + bottom + row_h * (n + 1.6)
    fig = plt.figure(figsize=(width, H))
    # column widths measured in the font actually used, so nothing collides with wider fonts
    NUM_FS = 6.5
    titles = col_titles or [s_[3] for s_ in series]
    cis_txt = []
    for d, se, c, *_ in series:
        cis_txt += [S.fmt_ci(e_, *S.ci_list(v)) for e_, v in zip(R[d], R[c])]
    num_w = max(S.max_width(cis_txt, NUM_FS, "bold") + 0.1, S.max_width(titles, 6.8, "bold") + 0.18)
    n_w = max(S.text_width("Patients", 6.8, "bold"), S.max_width([f"{int(R['n'].sum()):,}"], 6.6, "bold"))
    d_w = max(S.text_width("Deaths", 6.8, "bold"), S.max_width([f"{int(R['deaths'].sum()):,}"], 6.6, "bold"))
    for pooled_label in ("Pooled (random effects)", "Pooled"):
        lab_w = max(S.max_width(R["cohort"], 6.8), S.text_width(pooled_label, 6.8, "bold"))
        xl = 0.09
        xn = xl + lab_w + 0.14 + n_w
        xd = xn + 0.14 + d_w
        a0_ = xd + 0.16
        n1 = width - 0.06 - num_w
        n0 = n1 - 0.06 - num_w
        a1_ = n0 - 0.14
        if a1_ - a0_ >= 0.38 * width - 0.6:
            break
    x_lab, x_n, x_d = xl / width, xn / width, xd / width - 0.02
    ax0, ax1 = a0_ / width, a1_ / width
    num_x = [n0 / width, n1 / width]
    ax = fig.add_axes([ax0, bottom / H, ax1 - ax0, (H - top - bottom) / H])
    off = np.linspace(0.17, -0.17, len(series))
    ys = np.arange(n)[::-1] + 1.6                            # cohort rows; pooled row at y = 0.45
    trans = blend(fig.transFigure, ax.transData)
    pooled = []
    lo_all, hi_all = [], []
    for j, (d, se, c, lab, col, mk) in enumerate(series):
        cis = [S.ci_list(v) for v in R[c]]
        lo, hi = np.array([v[0] for v in cis]), np.array([v[1] for v in cis])
        y = ys + off[j]
        ax.hlines(y, lo, hi, color=col, lw=1.0, zorder=2)
        ax.plot(R[d], y, mk, ms=3.9, color=col, mec="white", mew=0.6, zorder=3)
        est, l_, h_, i2 = S.dl_pool(R[d], R[se])
        pooled.append((est, l_, h_, i2))
        yp = 0.45 + off[j]
        ax.fill([l_, est, h_, est], [yp, yp + 0.15, yp, yp - 0.15], color=col, lw=0, zorder=3)
        for yy, e_, a_, b_ in zip(ys, R[d], lo, hi):
            fig.text(num_x[j], yy + 0.0, S.fmt_ci(e_, a_, b_), transform=trans, va="center", ha="left", fontsize=NUM_FS,
                     color=S.INK)
        fig.text(num_x[j], 0.45, S.fmt_ci(est, l_, h_), transform=trans, va="center", ha="left", fontsize=NUM_FS,
                 color=S.INK, fontweight="bold")
        lo_all += list(lo) + [l_]
        hi_all += list(hi) + [h_]
    for yy, (_, r) in zip(ys, R.iterrows()):
        fig.text(x_lab, yy, str(r["cohort"]), transform=trans, va="center", ha="left", fontsize=6.8, color=S.INK)
        fig.text(x_n, yy, f"{int(r['n']):,}", transform=trans, va="center", ha="right", fontsize=6.6, color=S.INK2)
        fig.text(x_d + 0.02, yy, f"{int(r['deaths']):,}", transform=trans, va="center", ha="right", fontsize=6.6, color=S.INK2)
    fig.text(x_lab, 0.45, pooled_label, transform=trans, va="center", ha="left", fontsize=6.8,
             color=S.INK, fontweight="bold")
    fig.text(x_n, 0.45, f"{int(R['n'].sum()):,}", transform=trans, va="center", ha="right", fontsize=6.6, color=S.INK,
             fontweight="bold")
    fig.text(x_d + 0.02, 0.45, f"{int(R['deaths'].sum()):,}", transform=trans, va="center", ha="right", fontsize=6.6,
             color=S.INK, fontweight="bold")
    # header
    yh = ys[0] + 0.95
    for x, s, ha in ((x_lab, "Cohort", "left"), (x_n, "Patients", "right"), (x_d + 0.02, "Deaths", "right")):
        fig.text(x, yh, s, transform=trans, va="center", ha=ha, fontsize=6.8, fontweight="bold", color=S.INK)
    for j, (d, se, c, lab, col, mk) in enumerate(series):
        fig.text(num_x[j] + 0.13 / width, yh, titles[j], transform=trans, va="center", ha="left", fontsize=6.8, fontweight="bold",
                 color=col)
        fig.add_artist(Line2D([num_x[j] + 0.04 / width], [yh], transform=trans, marker=mk, color=col, ms=4.0, mec="white",
                              mew=0.5, ls=""))
        fig.text(num_x[j], 0.45 - 0.62, f"I² = {pooled[j][3]:.0f}%", transform=trans, va="center", ha="left", fontsize=6.2,
                 color=S.MUTED)
    fig.text(ax0 + (ax1 - ax0) / 2, yh, "Δ Harrell's C (95% CI)", transform=trans, va="center", ha="center", fontsize=6.8,
             fontweight="bold", color=S.INK)
    ax.axvline(0, color=S.REF, lw=0.7, zorder=1)
    ax.axhline(1.0, color=S.GRID, lw=0.6, zorder=0)
    ax.set_ylim(-0.25, ys[0] + 0.55)
    if xlim is None:
        lo_, hi_ = min(lo_all + [0]), max(hi_all + [0])
        pad = 0.06 * (hi_ - lo_)
        xlim = (lo_ - pad, hi_ + pad)
    ax.set_xlim(*xlim)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=6.8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else S.minus(v, "{:g}")))
    S.xgrid(ax)
    # faint row bands for reading across
    ax.set_facecolor("none")
    for k, yy in enumerate(ys):
        if k % 2 == 0:
            fig.add_artist(plt.Rectangle((0.004, yy - 0.5), 0.992, 1.0, transform=trans, fc="#f4f5f7", ec="none",
                                         zorder=-5))
    S.save(fig, name)


def fig3():
    R = pd.read_csv("outputs/multicohort/per_cohort.csv")
    R = R[R["primary"].astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    forest_table(R, [("d_M2_M1", "se_M2_M1", "ci_M2_M1", *GENES), ("d_M3_M1", "se_M3_M1", "ci_M3_M1", *MODS)],
                 "Gain in Harrell's C over the clinical model", "Figure3")


def figS2():
    R = pd.read_csv("outputs/loco_pooled/per_cohort.csv")
    R = R.dropna(subset=["d_P2_M2"]).reset_index(drop=True)
    forest_table(R, [("d_P2_M2", "se_P2_M2", "ci_P2_M2", "869 genes", S.AQUA, "s"),
                     ("d_P3_M3", "se_P3_M3", "ci_P3_M3", "4 modules", S.BLUE, "o")],
                 "Harrell's C, pooled training minus GSE68465 training", "FigureS2", width=S.WS,
                 col_titles=["Gene model", "Module model"])


# =================================================================== Figure 4
def fig4():
    Pt = pd.read_csv("outputs/stage1_utility/stageI_patients.csv")
    Sm = json.load(open("outputs/stage1_utility/summary.json"))
    G, D = Sm["A_stageI_groups"], Sm["B_decision_curves"]
    fig = plt.figure(figsize=(S.W, 3.05))
    ax = fig.add_axes([0.085, 0.335, 0.39, 0.60])
    axr = fig.add_axes([0.085, 0.035, 0.39, 0.13])
    axd = fig.add_axes([0.595, 0.335, 0.39, 0.60])
    grid = np.arange(0, 121, 24)
    groups = ((0, "Low risk (lower two-thirds)", "Low", S.BLUE), (1, "High risk (top third)", "High", S.ORANGE))
    for hv, lab, short, col in groups:
        d = Pt[Pt["high"] == hv]
        t, s, lo, hi, _ = S.km_steps(d["T"], d["E"])
        ax.step(t, s, where="post", color=col, lw=1.3, label=f"{lab}, n = {len(d)}", zorder=3)
        ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.13, lw=0, zorder=2)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(grid)
    ax.set_ylabel("Overall survival, stage I")
    ax.set_xlabel("Months after surgery", labelpad=1.5)
    S.ygrid(ax)
    hr, st = G["pooled_HR"], G["stratified_HR"]
    ax.text(0.03, 0.05, f"Pooled HR {hr['HR']:.2f} ({hr['ci95'][0]:.2f}–{hr['ci95'][1]:.2f}), I² {hr['I2']:.0f}%\n"
            f"Cohort-stratified Cox p = {S.pfmt(st['p'])}",
            transform=ax.transAxes, fontsize=6.6, color=S.INK, va="bottom")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.19), fontsize=6.6, handlelength=1.6)
    # numbers at risk, aligned with the x axis
    axr.set_xlim(0, 120)
    axr.set_ylim(-0.7, 2.2)
    axr.axis("off")
    axr.text(-24, 2.0, "Number at risk", ha="left", va="center", fontsize=6.6, color=S.INK, fontweight="bold")
    for i, (hv, lab, short, col) in enumerate(groups):
        d = Pt[Pt["high"] == hv]
        axr.text(-9, 1 - i, short, ha="right", va="center", fontsize=6.6, color=col, fontweight="bold")
        for g, v in zip(grid, S.at_risk(d["T"], grid)):
            axr.text(g, 1 - i, f"{v}", ha="center", va="center", fontsize=6.6, color=col)
    # (b) decision curves
    th = sorted(float(k) for k in D["M1"])

    def get(k):
        return [100 * D[k][next(s for s in D[k] if abs(float(s) - t) < 1e-9)] for t in th]

    x = [100 * t for t in th]
    axd.axhline(0, color=S.REF, lw=0.7)
    axd.plot(x, get("all"), color=S.MUTED, lw=0.9, ls=(0, (3, 2)), label="Treat all")
    axd.plot(x, [0] * len(x), color=S.REF, lw=0.0, label=None)
    axd.plot(x, get("M1"), color=S.INK, lw=1.3, marker="s", ms=3.0, label="Clinical")
    axd.plot(x, get("M3"), color=S.BLUE, lw=1.3, marker="o", ms=3.2, label="Clinical + 4 modules")
    ymax = max(get("all") + get("M3") + get("M1"))
    axd.set_ylim(-3, ymax + 1.5)
    axd.set_xlim(x[0] - 1.5, x[-1] + 1.5)
    axd.set_xticks(x)
    axd.set_xlabel("Threshold risk of death within 3 years (%)", labelpad=1.5)
    axd.set_ylabel("Net benefit per 100 patients, stage I")
    axd.text(x[0] - 1.2, 0.3, "Treat none", ha="left", va="bottom", fontsize=6.2, color=S.MUTED)
    axd.yaxis.set_major_locator(plt.MultipleLocator(5))
    axd.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: S.minus(v, "{:.0f}")))
    S.ygrid(axd)
    axd.legend(fontsize=6.6, loc="upper right")
    S.panel(ax, "a", x=-0.17, y=1.02)
    S.panel(axd, "b", x=-0.17, y=1.02)
    S.save(fig, "Figure4")


# =================================================================== Figure S3
def calibration_points():
    """Patient-level predicted 3-year risks of the frozen M1 and M3 in the 11 external cohorts.
    Cached in outputs/figures_hd/data/; otherwise computed with the definitions and data loading of
    models/paper2/calibration_partA.py (its code up to the analysis loop is executed unchanged)."""
    cache = S.OUT / "data" / "calibration_points_36m.csv"
    if cache.exists():
        return pd.read_csv(cache)
    src = S.models_dir() / "paper2" / "calibration_partA.py"
    code = src.read_text()
    marker = "\nrows, pts = [], []"
    if marker not in code:
        raise RuntimeError(f"cannot find the analysis loop in {src}")
    ns = {"__file__": str(src), "__name__": "calibration_prefix"}
    print("    S3: recomputing frozen-model risks with calibration_partA.py definitions (no bootstraps) ...", flush=True)
    exec(compile(code.split(marker)[0], str(src), "exec"), ns)
    pts = []
    for name, (df, F) in ns["data"].items():
        t, e = df["time"].to_numpy(float), df["event"].to_numpy(int)
        lp = ns["lps"](ns["clin_X"](df), ns["rc"].within_cohort_z(ns["module_scores"](F)),
                       ns["rc"].within_cohort_z(F.reindex(columns=ns["G869"])))
        for k in ("M1", "M3"):
            pts.append(pd.DataFrame({"cohort": name, "model": k, "T": t, "E": e,
                                     "pred36": 1 - np.exp(-ns["H_at"](ns["BH_DEV"][k], 36.0) * np.exp(lp[k]))}))
    P = pd.concat(pts, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    P.to_csv(cache, index=False)
    return P


def figS3():
    from lifelines import KaplanMeierFitter
    R = pd.read_csv("outputs/calibration/per_cohort.csv")
    Sm = json.load(open("outputs/calibration/summary.json"))
    fig = plt.figure(figsize=(S.WS, 3.05))
    a1 = fig.add_axes([0.085, 0.14, 0.36, 0.80])
    a2 = fig.add_axes([0.72, 0.14, 0.265, 0.80])
    try:
        P = calibration_points()
        have_ci = True
    except Exception as ex:                                       # fall back to the saved decile points (no CIs)
        print(f"    S3: patient-level risks not available ({ex!r}); using saved decile points without CIs")
        P, have_ci = None, False
    calib = {}
    for k, lab, col, mk in (("M1", "Clinical (M1)", S.INK, "s"), ("M3", "Clinical + 4 modules (M3)", S.BLUE, "o")):
        if have_ci:
            d = P[P["model"] == k].copy()
            d["bin"] = pd.qcut(d["pred36"].rank(method="first"), 10, labels=False)
            xs, ys, lo, hi = [], [], [], []
            for _, g in d.groupby("bin"):
                km = KaplanMeierFitter().fit(g["T"], g["E"])
                s = float(km.survival_function_at_times(36.0).iloc[0])
                ci = km.confidence_interval_survival_function_
                j = np.searchsorted(ci.index.to_numpy(), 36.0, side="right") - 1
                xs.append(100 * g["pred36"].mean())
                ys.append(100 * (1 - s))
                lo.append(100 * (1 - float(ci.iloc[max(j, 0), 1])))
                hi.append(100 * (1 - float(ci.iloc[max(j, 0), 0])))
            dx = -0.6 if k == "M1" else 0.6                       # small dodge so the bars do not overlap
            a1.errorbar(np.array(xs) + dx, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt=mk,
                        color=col, ms=3.4, lw=0.8, capsize=0, mec="white", mew=0.5, label=lab, zorder=3)
        else:
            xs, ys = Sm["calibration_deciles_36m"][k]["pred"], Sm["calibration_deciles_36m"][k]["obs"]
            a1.plot(xs, ys, mk, color=col, ms=3.6, mec="white", mew=0.5, label=lab, zorder=3)
        calib[k] = (xs, ys)
    m = max(max(calib["M1"][0] + calib["M3"][0]), max(calib["M1"][1] + calib["M3"][1])) * 1.1
    m = min(100.0, np.ceil(m / 10) * 10)
    a1.plot([0, m], [0, m], color=S.REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    a1.text(m * 0.97, m * 0.90, "ideal", ha="right", va="top", fontsize=6.2, color=S.MUTED, rotation=45,
            rotation_mode="anchor")
    a1.set_xlim(0, m)
    a1.set_ylim(0, m)
    a1.set_aspect("equal", adjustable="box")
    a1.set_xlabel("Predicted 3-year risk of death (%)")
    a1.set_ylabel("Observed 3-year risk of death (%)")
    a1.grid(color=S.GRID, lw=0.5)
    a1.legend(loc="upper left", fontsize=6.4, handletextpad=0.3)
    # (b) slope per cohort
    n = len(R)
    y = np.arange(n)[::-1] + 1.6
    a2.hlines(y, R["slope_M3"] - 1.96 * R["slope_se_M3"], R["slope_M3"] + 1.96 * R["slope_se_M3"], color=S.BLUE, lw=1.0)
    a2.plot(R["slope_M3"], y, "o", color=S.BLUE, ms=3.6, mec="white", mew=0.5)
    p = Sm["pooled"]["slope_M3"]
    a2.fill([p["ci95"][0], p["pooled"], p["ci95"][1], p["pooled"]], [0.5, 0.68, 0.5, 0.32], color=S.BLUE, lw=0)
    a2.axvline(1, color=S.REF, lw=0.7, ls=(0, (3, 2)))
    a2.set_yticks(list(y) + [0.5])
    a2.set_yticklabels([f"{c}  ({int(k):,})" for c, k in zip(R["cohort"], R["n"])] +
                       [f"Pooled {p['pooled']:.2f} ({p['ci95'][0]:.2f}–{p['ci95'][1]:.2f})"], fontsize=6.5, color=S.INK)
    a2.get_yticklabels()[-1].set_fontweight("bold")
    a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)
    a2.set_ylim(0.0, n + 1.1)
    a2.set_xlabel("Calibration slope of M3 (1 = ideal)")
    S.xgrid(a2)
    fig.text(0.008, 0.965, "a", fontsize=9, fontweight="bold", color=S.INK, va="top")
    fig.text(0.545, 0.965, "b", fontsize=9, fontweight="bold", color=S.INK, va="top")
    S.save(fig, "FigureS3")


# =================================================================== Figure S4
def figS4():
    import matplotlib.ticker as mt
    Sm = json.load(open("outputs/subgroups/summary.json"))
    p_all, rows, inter = Sm["overall"], Sm["subgroups"], Sm["interaction"]
    per = Sm.get("per_cohort_overall", [])
    lines = [("Overall", "overall", {"dC": p_all["pooled"], "dC_ci": p_all["ci95"], "interpret": True,
                                     "n": int(sum(r["n"] for r in per)) if per else None,
                                     "deaths": int(sum(r["deaths"] for r in per)) if per else None}, None)]
    for g in ["Sex", "Age", "Stage", "Smoking", "EGFR", "Platform", "Region"]:
        it = inter.get(g, {})
        pv = (it.get("cox_interaction") or {}).get("p", it.get("between_group_p"))
        word = "between-group" if g in ("Platform", "Region") else "interaction"
        lines.append((g, "header", None, None if pv is None else f"{word} p = {pv:.2f}"))
        for r in rows:
            if r["group"] == g and "dC" in r:
                lines.append((r["level"].replace("<=", "≤").replace(">=", "≥"), "level", r, None))
    ny = len(lines)
    rh = 0.178
    H = rh * ny + 0.75
    Wd = S.WS
    fig = plt.figure(figsize=(Wd, H))
    bot, top = 0.48 / H, 1 - 0.27 / H
    lab_w = max([S.text_width(l[0], 6.7) + 0.11 for l in lines if l[1] == "level"] +
                [S.text_width(l[0], 6.8, "bold") + 0.1 + (S.text_width(l[3], 6.2, style="italic") if l[3] else 0)
                 for l in lines if l[1] == "header"] + [S.text_width("Overall", 6.7, "bold")])
    num_w = max(S.text_width("Patients / deaths", 6.5, "bold"),
                S.max_width([f"{int(l[2]['n']):,} / {int(l[2]['deaths']):,}" for l in lines if l[2] and l[2].get("n")], 6.4))
    x_note = (0.075 + lab_w) / Wd
    a1x = 0.075 + lab_w + 0.12
    avail = Wd - a1x - num_w - 0.2 - 0.2
    a1 = fig.add_axes([a1x / Wd, bot, 0.62 * avail / Wd, top - bot])
    a2 = fig.add_axes([(a1x + 0.62 * avail + 0.2) / Wd, bot, 0.38 * avail / Wd, top - bot], sharey=a1)
    ys = np.arange(ny)[::-1]
    trans = blend(fig.transFigure, a1.transData)
    for yy, (lab, kind, r, note) in zip(ys, lines):
        if kind == "header":
            fig.text(0.012, yy, lab, transform=trans, va="center", ha="left", fontsize=6.8, fontweight="bold", color=S.INK)
            if note:
                fig.text(x_note, yy, note, transform=trans, va="center", ha="right", fontsize=6.2, color=S.MUTED,
                         style="italic")
            continue
        bold = kind == "overall"
        fig.text(0.012 if bold else 0.03, yy, lab, transform=trans, va="center", ha="left", fontsize=6.7, color=S.INK,
                 fontweight="bold" if bold else "normal")
        col = S.BLUE if r.get("interpret", True) else "#9fb9dc"
        a1.hlines(yy, r["dC_ci"][0], r["dC_ci"][1], color=col, lw=1.0)
        a1.plot(r["dC"], yy, "D" if bold else "o", color=col, ms=4.0 if bold else 3.4, mec="white", mew=0.5)
        if "HR" in r:
            a2.hlines(yy, r["HR_ci"][0], r["HR_ci"][1], color=col, lw=1.0)
            a2.plot(r["HR"], yy, "o", color=col, ms=3.4, mec="white", mew=0.5)
        if r.get("n") is not None:
            fig.text(0.99, yy, f"{int(r['n']):,} / {int(r['deaths']):,}", transform=trans, va="center", ha="right",
                     fontsize=6.4, color=S.INK2 if r.get("interpret", True) else S.MUTED)
    fig.text(0.99, ys[0] + 1.0, "Patients / deaths", transform=trans, va="center", ha="right", fontsize=6.5,
             fontweight="bold", color=S.INK)
    a1.axvline(0, color=S.REF, lw=0.7, ls=(0, (3, 2)))
    a1.axvline(p_all["pooled"], color=S.BLUE, lw=0.6, ls=(0, (1, 1.5)))
    a1.set_xlabel("Gain in Harrell's C (95% CI)")
    a1.xaxis.set_major_locator(plt.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else S.minus(v, "{:g}")))
    a2.set_xscale("log")
    a2.axvline(1, color=S.REF, lw=0.7, ls=(0, (3, 2)))
    a2.set_xticks([0.5, 1, 2, 4])
    a2.set_xticklabels(["0.5", "1", "2", "4"])
    a2.xaxis.set_minor_formatter(mt.NullFormatter())
    a2.set_xlabel("HR per SD (95% CI)")
    for ax in (a1, a2):
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.7, ny - 0.4)
        S.xgrid(ax)
    lo_ = min([r["HR_ci"][0] for r in rows if "HR_ci" in r] + [0.8])
    hi_ = max([r["HR_ci"][1] for r in rows if "HR_ci" in r] + [1.3])
    a2.set_xlim(max(0.3, lo_ * 0.85), min(8, hi_ * 1.15))
    plt.setp(a2.get_yticklabels(), visible=False)
    a1.text(0.0, 1.0, "a", transform=a1.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    a2.text(0.0, 1.0, "b", transform=a2.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    S.save(fig, "FigureS4")


ALL = {"3": fig3, "4": fig4, "S2": figS2, "S3": figS3, "S4": figS4}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        try:
            ALL[k.upper().replace("FIGURE", "")]()
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(f"  Figure {k}: ERROR {ex!r}")
