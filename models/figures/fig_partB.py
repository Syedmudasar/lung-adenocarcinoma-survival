"""
Part B figures at journal print size. Figures 5, 6 and 9 read saved results only. Figures S1 and S5 recompute the
slide scores exactly as models/paper2/partb_figures.py does (frozen models, checksum-verified; cross-fitted TCGA scores),
which takes a few minutes on CPU.

  Figure5   slide-predicted vs measured RNA module scores (Pearson r), both encoders  <- outputs/final_checks/final_checks.json
  Figure6   late-fusion comparisons, both encoders and directions                     <- outputs/partb/*.json
  Figure9   six established deep survival models in CPTAC-LUAD                        <- outputs/partb/baselines/test_*.json
  FigureS1  CPTAC decision curves at 36 months                                        <- partb_models (frozen scores)
  FigureS5  stage I Kaplan-Meier, TCGA and CPTAC, measured and H&E-predicted RNA      <- partb_models (frozen scores)

Usage (from HCAF_Project):  python models/figures/fig_partB.py [5 6 9 S1 S5]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hdstyle as S                                                    # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize       # noqa: E402
from matplotlib.lines import Line2D                                    # noqa: E402

PARTB = Path("outputs/partb")
ENCS = {"phikon": "Phikon", "midnight_t500": "Midnight-12k"}
ENC_COL = {"phikon": S.PHIKON, "midnight_t500": S.MIDNIGHT}
CMAP_R = LinearSegmentedColormap.from_list("r_div", ["#1f4e9c", "#6f9fd8", "#f6f6f4", "#f0a07a", "#b8361f"])


# =================================================================== Figure 5
def fig5():
    fc = json.load(open("outputs/final_checks/final_checks.json"))["C_image_modules"]
    panels = [(enc, cname) for enc in ENCS for cname in fc[enc]]
    K = len(fc["phikon"][panels[0][1]]["labels"])
    labels = fc["phikon"][panels[0][1]]["labels"]
    Wd, Hd = S.W, 2.72
    cw, gap, gap2 = 1.30, 0.08, 0.26
    left = max(0.86, 0.26 + S.max_width(labels, 6.6))
    fig = plt.figure(figsize=(Wd, Hd))
    bottom, side = 0.78, cw
    xs = [left, left + cw + gap, left + 2 * cw + gap + gap2, left + 3 * cw + 2 * gap + gap2]
    norm = Normalize(-1, 1)
    axes = []
    for k, ((enc, cname), x0) in enumerate(zip(panels, xs)):
        ax = fig.add_axes([x0 / Wd, bottom / Hd, side / Wd, side / Hd])
        axes.append(ax)
        d = fc[enc][cname]
        Rm = np.array(d["r"], float)
        ax.imshow(Rm, cmap=CMAP_R, norm=norm, interpolation="nearest")
        for i in range(K):
            for j in range(K):
                v = Rm[i, j]
                ax.text(j, i, S.minus(v, "{:.2f}"), ha="center", va="center", fontsize=6.0 if i != j else 6.3,
                        color="white" if abs(v) > 0.5 else S.INK, fontweight="bold" if i == j else "normal")
        for i in range(K):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fc="none", ec=S.INK, lw=0.9))
        ax.set_xticks(range(K))
        ax.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=6.5)
        ax.set_yticks(range(K))
        ax.set_yticklabels(labels if k == 0 else [], fontsize=6.6)
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        coh, how = cname.split(" (")[0], cname.split("(")[1].rstrip(")")
        ax.set_title(f"{coh}\n{how}, n = {d['n']}", fontsize=6.6, color=S.INK2, pad=3, linespacing=1.15)
    # encoder headers with a rule over their two panels
    for e_i, enc in enumerate(ENCS):
        x0 = xs[2 * e_i] / Wd
        x1 = (xs[2 * e_i + 1] + side) / Wd
        y = (bottom + side + 0.38) / Hd
        fig.text((x0 + x1) / 2, y + 0.012, ENCS[enc], ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                 color=ENC_COL[enc])
        fig.add_artist(Line2D([x0 + 0.004, x1 - 0.004], [y, y], transform=fig.transFigure, color=ENC_COL[enc], lw=0.9))
    fig.text(0.012, (bottom + side / 2) / Hd, "Measured by RNA", rotation=90, ha="left", va="center", fontsize=6.8,
             color=S.INK2)
    fig.text((xs[0] + xs[-1] + side) / 2 / Wd, 0.02, "Predicted from H&E slides", ha="center", va="bottom",
             fontsize=6.8, color=S.INK2)
    cax = fig.add_axes([(xs[-1] + side + 0.14) / Wd, bottom / Hd, 0.075 / Wd, side / Hd])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP_R), cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels([S.minus(v, "{:g}") for v in (-1, -0.5, 0, 0.5, 1)], fontsize=6.2)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2, width=0.5)
    cb.set_label("Pearson r", fontsize=6.6, labelpad=2)
    S.save(fig, "Figure5", check=True)


# =================================================================== Figure 6
COMPS = [("D-B (primary)", "D − B (primary)", "slides beyond stage + RNA"),
         ("C-A", "C − A", "slides beyond stage"),
         ("E-A", "E − A", "H&E-predicted RNA beyond stage"),
         ("B-A", "B − A (reference)", "measured RNA beyond stage")]
SETTINGS = [("TCGA development", "dev"), ("CPTAC test", "test"), ("CPTAC development (reverse)", "rdev"),
            ("TCGA test (reverse)", "rtest"), ("Pooled tests", "pool")]


def _j(name):
    f = PARTB / name
    return json.load(open(f)) if f.exists() else None


def fig6():
    rows = []
    for enc in ENCS:
        src = {"dev": _j(f"tcga_development_{enc}.json"), "test": _j(f"cptac_test_{enc}.json"),
               "rdev": _j(f"cptac_development_{enc}_rev.json"), "rtest": _j(f"tcga_test_{enc}_rev.json"),
               "pool": (_j(f"clinical_{enc}.json") or {}).get("both_directions")}
        for set_lab, key in SETTINGS:
            vals = {}
            for comp, _, _ in COMPS:
                d = src[key]
                if d is None or comp not in d:
                    continue
                v = d[comp]
                est = v.get("seed_avg", v.get("diff", v.get("pooled")))
                vals[comp] = (est, v["ci95"][0], v["ci95"][1])
            rows.append((set_lab, enc, vals, key == "pool"))
    ypos, y = [], 0.0
    for i in range(len(rows)):
        if i == len(SETTINGS):
            y += 1.25
        ypos.append(y)
        y += 1
    Hd = 3.7
    fig = plt.figure(figsize=(S.W, Hd))
    left = 0.1 + max(S.max_width([r[0] for r in rows if not r[3]], 6.6), S.max_width(["Pooled tests"], 6.6, "bold"),
                     S.max_width(ENCS.values(), 7.2, "bold") - 0.1)
    right, gap = 0.14, 0.17
    pw = (S.W - left - right - 3 * gap) / 4
    bot, top = 0.66, 0.62
    axs = []
    allv = [v for _, _, vals, _ in rows for t in vals.values() for v in t]
    lo_, hi_ = min(allv + [0]), max(allv + [0])
    pad = 0.07 * (hi_ - lo_)
    for k, (comp, title, sub) in enumerate(COMPS):
        ax = fig.add_axes([(left + k * (pw + gap)) / S.W, bot / Hd, pw / S.W, (Hd - bot - top) / Hd])
        axs.append(ax)
        for (set_lab, enc, vals, pooled), yy in zip(rows, ypos):
            if comp not in vals:
                continue
            est, lo, hi = vals[comp]
            col = ENC_COL[enc]
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.0, zorder=2)
            ax.plot(est, yy, marker="D" if pooled else "o", ms=4.6 if pooled else 3.6,
                    color=col if pooled else "white", mec=col, mew=1.0, zorder=3)
        ax.axvline(0, color=S.REF, lw=0.7, zorder=1)
        ax.set_xlim(lo_ - pad, hi_ + pad)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else S.minus(v, "{:g}")))
        ax.set_ylim(ypos[-1] + 0.7, -1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        S.xgrid(ax)
        ax.set_xlabel("Change in Harrell's C", fontsize=6.6)
        if S.text_width(sub, 6.4) > pw - 0.04:                         # wrap long subtitles (wide fonts)
            words = sub.split()
            best = min(range(1, len(words)), key=lambda i: abs(S.text_width(" ".join(words[:i]), 6.4)
                                                                - S.text_width(" ".join(words[i:]), 6.4)))
            sub = " ".join(words[:best]) + "\n" + " ".join(words[best:])
        ax.text(0.0, 1.0 + 0.36 / (Hd - bot - top), title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0,
                fontweight="bold", color=S.INK)
        ax.text(0.0, 1.0 + 0.08 / (Hd - bot - top), sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4,
                color=S.INK2, linespacing=1.1)
        for yy in ypos:                                                  # light row guides
            ax.axhline(yy, color="#f0f1f3", lw=0.5, zorder=0)
    a0 = axs[0]
    for (set_lab, enc, vals, pooled), yy in zip(rows, ypos):
        a0.text(-0.06 / pw, yy, set_lab, transform=a0.get_yaxis_transform(), ha="right", va="center",
                fontsize=6.6, color=S.INK, fontweight="bold" if pooled else "normal")
        if set_lab == "TCGA development":
            a0.text(-(left - 0.04) / pw, yy - 1.0, ENCS[enc], transform=a0.get_yaxis_transform(), ha="left",
                    va="center", fontsize=7.2, fontweight="bold", color=ENC_COL[enc])
    fig.legend(handles=[Line2D([], [], color=S.INK, marker="o", mfc="white", lw=1.0, ms=3.6, label="Single estimate (95% CI)"),
                        Line2D([], [], color=S.INK, marker="D", lw=1.0, ms=4.6, label="Pooled over both test directions")],
               loc="lower center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.55, -0.005))
    S.save(fig, "Figure6")


# =================================================================== Figure 9
METHODS = [("abmil", "ABMIL"), ("transmil", "TransMIL"), ("snn", "SNN"), ("porpoise", "PORPOISE"), ("mcat", "MCAT"),
           ("survpath", "SurvPath")]


def fig9():
    B = PARTB / "baselines"
    rows = []
    for m, lab in METHODS:
        encs = ["phikon"] if m == "snn" else list(ENCS)
        for enc in encs:
            f = B / f"test_{m}_{enc}.json"
            if not f.exists():
                print(f"    Figure 9: {f} not found, row skipped")
                continue
            d = json.load(open(f))
            rows.append({"label": f"{lab} (genes only)" if m == "snn" else f"{lab} · {ENCS[enc]}",
                         "enc": "genes" if m == "snn" else enc, "YB": d["Y-B (primary)"], "XB": d["X-B"]})
    n = len(rows)
    Hd = 0.235 * n + 0.95
    fig = plt.figure(figsize=(S.W, Hd))
    left, gap, right = 0.12 + S.max_width([r["label"] for r in rows], 6.7), 0.32, 0.1
    pw = (S.W - left - gap - right) / 2
    bot, top = 0.48, 0.47
    ys = np.arange(n)
    style = {"phikon": (S.PHIKON, "o"), "midnight_t500": (S.MIDNIGHT, "s"), "genes": ("#4d5560", "D")}
    for k, (key, title) in enumerate((("YB", "Added to clinical + RNA (Y − B)"),
                                      ("XB", "Instead of the RNA score (X − B)"))):
        ax = fig.add_axes([(left + k * (pw + gap)) / S.W, bot / Hd, pw / S.W, (Hd - bot - top) / Hd])
        for yy, r in zip(ys, rows):
            v = r[key]
            col, mk = style[r["enc"]]
            sig = v["ci95"][0] > 0 or v["ci95"][1] < 0
            ax.plot(v["ci95"], [yy, yy], color=col, lw=1.1, zorder=2)
            ax.plot(v["diff"], yy, mk, ms=4.4, color=col if sig else "white", mec=col, mew=1.1, zorder=3)
            if yy % 2 == 0:
                ax.axhspan(yy - 0.5, yy + 0.5, color="#f4f5f7", lw=0, zorder=0)
        ax.axvline(0, color=S.INK2, lw=0.8, zorder=1)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"] for r in rows] if k == 0 else [], fontsize=6.7, color=S.INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else S.minus(v, "{:g}")))
        S.xgrid(ax)
        ax.set_xlabel("Change in Harrell's C in CPTAC-LUAD (95% CI)", fontsize=6.7)
        ax.text(0, 1.0 + 0.08 / (Hd - bot - top), f"{'ab'[k]}", transform=ax.transAxes, fontsize=9, fontweight="bold",
                va="bottom", ha="right" if False else "left", color=S.INK)
        ax.text(0.06 * 0 + 0.045, 1.0 + 0.08 / (Hd - bot - top), title, transform=ax.transAxes, fontsize=7.0,
                fontweight="bold", va="bottom", ha="left", color=S.INK)
        lo = min(min(r[key]["ci95"][0] for r in rows), 0)
        hi = max(max(r[key]["ci95"][1] for r in rows), 0)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    hd = [Line2D([], [], color=S.PHIKON, marker="o", lw=1.1, ms=4.4, label="Phikon"),
          Line2D([], [], color=S.MIDNIGHT, marker="s", lw=1.1, ms=4.4, label="Midnight-12k"),
          Line2D([], [], color="#4d5560", marker="D", lw=1.1, ms=4.4, label="Genes only"),
          Line2D([], [], color=S.MUTED, marker="o", mfc="white", lw=0, ms=4.4, label="open: 95% CI includes 0")]
    fig.legend(handles=hd, loc="upper center", ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
               columnspacing=1.6)
    S.save(fig, "Figure9")


# =================================================================== scores for S1 and S5 (as partb_figures.py)
_SC = None


def partb_scores():
    global _SC
    if _SC is not None:
        return _SC
    sys.argv = [sys.argv[0], "develop", "phikon"]
    sys.path.insert(0, str(S.models_dir() / "rank1"))
    sys.path.insert(0, str(S.models_dir() / "paper2"))
    import partb_models as p                                         # noqa: E402
    sc = {}
    for enc in ENCS:
        p.ENC = enc
        fz_path = PARTB / f"frozen_partb_{enc}.json"
        if hashlib.sha256(fz_path.read_bytes()).hexdigest() != (PARTB / f"frozen_partb_{enc}.sha256").read_text().strip():
            raise SystemExit(f"Checksum mismatch on {fz_path.name}. Stop.")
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
        print(f"    scores ready for {ENCS[enc]}", flush=True)
    for d in sc.values():
        d["t"], d["e"], d["s1"] = d["c"]["time"].to_numpy(), d["c"]["event"].to_numpy(), d["c"]["stage"].to_numpy() == 1
    _SC = sc
    return sc


# =================================================================== Figure S5
def figS5():
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test
    sc = partb_scores()
    COLS = [("R", "Measured RNA score"), ("H_phikon", "H&E-predicted, Phikon"),
            ("H_midnight_t500", "H&E-predicted, Midnight-12k")]
    T1 = sc["TCGA"]["s1"]
    CUT = {k: float(np.quantile(sc["TCGA"][k][T1], 2 / 3)) for k, _ in COLS}
    TICKS = [0, 12, 24, 36, 48, 60]
    Wd, Hd = S.WS, 5.62
    fig = plt.figure(figsize=(Wd, Hd))
    left, right, gap = 0.66, 0.1, 0.3
    pw = (Wd - left - right - 2 * gap) / 3
    ph = 1.6
    row_y = [Hd - 0.5 - ph, Hd - 0.5 - ph - 1.08 - ph]
    for i, coh in enumerate(("TCGA", "CPTAC")):
        d = sc[coh]
        s1 = d["s1"]
        t, e = d["t"][s1], d["e"][s1]
        for jj, (key, lab) in enumerate(COLS):
            ax = fig.add_axes([(left + jj * (pw + gap)) / Wd, row_y[i] / Hd, pw / Wd, ph / Hd])
            hi = d[key][s1] > CUT[key]
            for grp, col, row in ((~hi, S.BLUE, 0), (hi, S.ORANGE, 1)):
                tt, ss, lo_, hi_, km = S.km_steps(t[grp], e[grp])
                ax.step(tt, ss, where="post", color=col, lw=1.2, zorder=3)
                cens = t[grp][(e[grp] == 0) & (t[grp] <= 60)]
                ax.plot(cens, km.survival_function_at_times(cens).to_numpy(), "|", color=col, ms=3.0, mew=0.6, zorder=3)
                for x in TICKS:
                    ax.text(x, -(0.47 + 0.15 * row) / ph, str(int(np.sum(t[grp] >= x))), color=col, ha="center",
                            va="center", fontsize=6.2, transform=ax.get_xaxis_transform())
            cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "hi": hi.astype(float)}), "T", "E")
            hr, (lo, up) = np.exp(cph.params_["hi"]), np.exp(cph.confidence_intervals_.loc["hi"])
            pv = logrank_test(t[hi], t[~hi], e[hi], e[~hi]).p_value
            ax.text(0.04, 0.05, f"HR {hr:.2f} ({lo:.2f}–{up:.2f})\nlog-rank p = {S.pfmt(pv)}", transform=ax.transAxes,
                    fontsize=6.4, color=S.INK, va="bottom")
            ax.set_xlim(0, 60)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(TICKS)
            S.ygrid(ax)
            ax.set_xlabel("Months", labelpad=1, fontsize=6.6)
            if jj:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(lab, fontsize=7.0, color=S.INK, fontweight="bold", loc="left", pad=4)
            if jj == 0:
                ax.set_ylabel(f"{coh}-LUAD, stage I\noverall survival", fontsize=6.8)
                ax.text(-0.09, -0.47 / ph, "Low", ha="right", va="center", fontsize=6.2, color=S.BLUE, fontweight="bold",
                        transform=ax.transAxes)
                ax.text(-0.09, -0.62 / ph, "High", ha="right", va="center", fontsize=6.2, color=S.ORANGE,
                        fontweight="bold", transform=ax.transAxes)
                ax.text(-0.09, -0.32 / ph, "At risk", ha="right", va="center", fontsize=6.2, color=S.INK2,
                        transform=ax.transAxes)
    fig.legend(handles=[Line2D([], [], color=S.BLUE, lw=1.3, label="Low risk (lower two-thirds)"),
                        Line2D([], [], color=S.ORANGE, lw=1.3, label="High risk (top third; cutpoint fixed in TCGA stage I)")],
               loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.5, 1.0))
    S.save(fig, "FigureS5")


# =================================================================== Figure S1
def figS1():
    from lifelines import KaplanMeierFitter
    sc = partb_scores()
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
    LINES = [("lp_A", "Clinical (A)", S.INK, "-", "s"), ("lp_B", "Clinical + measured RNA (B)", S.BLUE, "-", "o"),
             ("lp_E_midnight_t500", "Clinical + H&E-predicted RNA, Midnight-12k (E)", S.ORANGE, "-", "o"),
             ("lp_E_phikon", "Clinical + H&E-predicted RNA, Phikon (E)", S.ORANGE, (0, (3, 2)), "o")]
    Wd, Hd = S.WS, 2.95
    fig = plt.figure(figsize=(Wd, Hd))
    for k, (lab, sel) in enumerate((("All patients", np.ones(len(d["t"]), bool)), ("Stage I", d["s1"]))):
        ax = fig.add_axes([(0.55 + k * 3.0) / Wd, 0.95 / Hd, 2.55 / Wd, 1.68 / Hd])
        t, e = d["t"][sel], d["e"][sel]
        base = 1 - km_at(t, e, HZN)
        ax.axhline(0, color=S.REF, lw=0.7)
        ax.plot(THS * 100, [100 * (base - (1 - base) * pt / (1 - pt)) for pt in THS], color=S.MUTED, ls=(0, (3, 2)),
                lw=0.9, label="Treat all")
        for key, name, col, ls, mk in LINES:
            rk = risk_at(d[key][sel], t, e, HZN)
            ax.plot(THS * 100, [100 * net_benefit(rk, t, e, HZN, pt) for pt in THS], color=col, ls=ls, lw=1.2,
                    marker=mk, ms=2.8, label=name, mfc=col if ls == "-" else "white", mec=col)
        ax.set_ylim(-5, None)
        ax.set_xlim(4, 41)
        ax.set_xticks(THS * 100)
        S.ygrid(ax)
        ax.set_xlabel(f"Threshold risk of death by {HZN:.0f} months (%)", labelpad=1.5)
        ax.set_ylabel("Net benefit per 100 patients")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: S.minus(v, "{:g}")))
        ax.set_title(f"{lab} (n = {int(sel.sum())}, deaths {int(e.sum())})", fontsize=7.0, color=S.INK,
                     fontweight="bold", loc="left", pad=4)
    h, l_ = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, fontsize=6.4, bbox_to_anchor=(0.5, 0.0), handlelength=2.6,
               columnspacing=1.5)
    S.save(fig, "FigureS1")


ALL = {"5": fig5, "6": fig6, "9": fig9, "S1": figS1, "S5": figS5}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        try:
            ALL[k.upper().replace("FIGURE", "")]()
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(f"  Figure {k}: ERROR {ex!r}")
