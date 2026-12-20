"""
Schematic figures (no data are read):
  Figure 1   study flowchart (cohort screening and eligibility)
  Figure 2   overview of the study workflow (Parts A, B and C, from patient data to clinical output)
  Figure 10  conceptual clinical decision-support pathway
Figure 2 shows real H&E images when assets are available: figures/assets/slide_thumb.png and tile_01..16.png
(written by fig_slides.py from the CPTAC-LUAD example slides); otherwise it draws stylised tissue.
"""
import os
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, FancyBboxPatch, Circle

import hdstyle as S
from diagram import Canvas, lighten, mix

HERE = Path(__file__).resolve().parent
# images for Figure 2: FIG_ASSETS if set, then the shipped models/figures/assets (cut from Figures 7 and 8),
# then those written by fig_slides.py; a stylised texture is drawn if none is found
ASSETS = [Path(p) for p in (os.environ.get("FIG_ASSETS"),) if p] + [HERE / "assets", S.OUT / "assets"]


# ====================================================================== Figure 1: study flowchart
def figure1():
    c = Canvas(S.W, 6.55)
    ax = c.ax
    FS = 7.2

    def box(x0, x1, yc, h, text, fc="white", ec="black", lw=0.8, ls="-", bold=False, size=FS, ha="center",
            bold_first=False):
        c.rect(x0, yc - h / 2, x1 - x0, h, fc=fc, ec=ec, lw=lw, ls=ls)
        xt = (x0 + x1) / 2 if ha == "center" else x0 + 0.06
        bx = (x0, x1, yc - h / 2, yc + h / 2)
        if bold_first:
            first, rest = text.split("\n", 1)
            n = text.count("\n") + 1
            lh = size * 1.3 / 72
            top = yc + n * lh / 2
            c.text(xt, top, first, box=bx, size=size, ha=ha, va="top", fontweight="bold", linespacing=1.3)
            c.text(xt, top - lh, rest, box=bx, size=size, ha=ha, va="top", linespacing=1.3)
        else:
            c.text(xt, yc, text, box=bx, size=size, ha=ha, fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        c.arrow(x0, y0, x1, y1, color="black", lw=1.0, ms=9, z=1)

    def line(xs, ys):
        c.line(xs, ys, color="black", lw=1.0, z=1)

    def label(x, y, text, **kw):
        c.text(x, y, text, size=FS - 0.2, style="italic", color="#333333", linespacing=1.25, **kw)

    A0, A1 = 0.06, 1.90
    B0, B1, BS0, BS1 = 2.06, 3.52, 3.62, 4.96
    C0, C1, CS0, CS1 = 5.12, 6.50, 6.56, 7.14
    AM, BM, CM = (A0 + A1) / 2, (B0 + B1) / 2, (C0 + C1) / 2
    for x0, x1, t, fc in ((A0, A1, "Part A: development", "#dbe9f6"), (B0, BS1, "Part A: external validation", "#e3f1df"),
                          (C0, CS1, "Part B: paired H&E slides and RNA", "#fbe8d3")):
        box(x0, x1, 6.33, 0.30, t, fc=fc, lw=0, bold=True, size=8.2)
    # Part A: development
    box(A0, A1, 5.62, 0.66, "GSE68465 (Director's Challenge)\nresected lung adenocarcinoma\nAffymetrix U133A")
    arrow(AM, 5.29, AM, 4.83)
    box(A0, A1, 4.40, 0.86, "Development cohort\n439 patients, 235 deaths\nnested cross-validation;\nmodels M1–M4 frozen",
        bold_first=True)
    box(A0, A1, 2.82, 0.90, "Secondary cohorts\n(used before the multi-cohort plan)\nTCGA-LUAD: 464 patients, 160 deaths\n"
        "GSE50081: 127 patients, 51 deaths", ec="#555555", ls=(0, (4, 2.5)), bold_first=True)
    # Part A: external validation
    box(B0, B1, 5.62, 0.66, "12 GEO series of resected\nlung adenocarcinoma with\nsurvival data screened")
    line([BM, BM], [5.29, 3.86])
    line([BM, BS0], [4.60, 4.60])
    box(BS0, BS1, 4.60, 1.30, "Excluded series (n = 4)\nGSE11969: duplicate of\n   GSE13213\nGSE42127: duplicate of\n   GSE41271\n"
        "GSE29016: survival coding\n   not verifiable\nGSE3141: no clinical data", ha="left", bold_first=True)
    arrow(BM, 3.90, BM, 3.78)
    box(B0, B1, 3.33, 0.90, "8 primary microarray\nvalidation cohorts\n1,251 patients, 461 deaths\n(named in the plan\nbefore analysis)",
        bold_first=True)
    box(BS0, BS1, 3.33, 0.90, "3 RNA-seq cohorts\n(added later: GSE81089,\nOncoSG, CAS)\n317 patients, 98 deaths", bold_first=True)
    SM = (BS0 + BS1) / 2
    line([BM, BM], [2.88, 2.66])
    line([SM, SM], [2.88, 2.66])
    line([BM, SM], [2.66, 2.66])
    VM = (B0 + BS1) / 2
    arrow(VM, 2.66, VM, 2.44)
    box(B0 + 0.12, BS1 - 0.12, 2.13, 0.62, "External validation of the frozen models\n11 cohorts, 1,568 patients, 559 deaths",
        bold=True, lw=1.3)
    # Part B
    box(C0, C1, 5.62, 0.66, "TCGA-LUAD\n524 diagnostic H&E slides\n(Imaging Data Commons)", bold_first=True)
    arrow(CM, 5.29, CM, 5.01)
    box(C0, C1, 4.68, 0.66, "462 patients with slide,\nRNA-seq and survival\n(162 deaths)")
    line([CM, CM], [4.35, 3.92])
    line([CM, CS0], [4.10, 4.10])
    box(CS0, CS1, 3.94, 0.98, "Excluded\n(n = 12)\nno slide\nfeatures,\nRNA or\nstage", size=6.8, bold_first=True)
    arrow(CM, 3.96, CM, 3.84)
    box(C0, C1, 3.39, 0.90, "Part B development\n(TCGA-LUAD)\n450 patients, 159 deaths\ncross-fitted; models frozen",
        bold_first=True)
    box(C0, C1, 2.13, 0.66, "CPTAC-LUAD\n597 primary-tumour slides\n(Imaging Data Commons)", bold_first=True)
    arrow(CM, 1.80, CM, 1.52)
    box(C0, C1, 1.07, 0.90, "Part B external test\n(CPTAC-LUAD)\n205 patients, 55 deaths\nfrozen models applied once",
        bold_first=True, lw=1.3)
    line([C1, 6.82], [3.20, 3.20])
    line([6.82, 6.82], [3.20, 1.07])
    arrow(6.82, 1.07, C1, 1.07)
    label(6.93, 2.13, "frozen models", rotation=90)
    ax.add_patch(FancyArrowPatch((VM, 1.82), (C0, 1.07), connectionstyle="angle,angleA=-90,angleB=180,rad=0",
                                 arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#555555", ls=(0, (4, 2.5)), zorder=1,
                                 shrinkA=0, shrinkB=0))
    label((VM + C0) / 2, 0.93, "frozen RNA module\nscore from Part A")
    box(A0, CS1, 0.28, 0.44, "Patient-level exclusions in every cohort: non-adenocarcinoma histology, normal-tissue samples, "
        "missing survival or zero follow-up;\ndistant metastasis (stage IV) excluded in Part A only. Deaths are from any cause.",
        ec="#555555", size=FS - 0.2)
    c.finish("Figure1")
    S.save(c.fig, "Figure1", svg=True, check=False)


# ====================================================================== Figure 10: decision-support pathway
def figure10():
    H = 7.72
    c = Canvas(S.W, H)
    c.ax.set_ylim(0, H)
    c.text(S.W / 2, H - 0.17, "Clinical decision-support pathway for survival prediction after resection of lung adenocarcinoma",
           size=8.6, fontweight="bold", color="#1f3b57")
    c.text(S.W / 2, H - 0.37, "Layers 1–4 were developed and externally validated in this study; layers 5–6 are proposed and "
           "were not evaluated", size=7.0, color="#8a5a00", style="italic")
    LAYERS = [
        ("Layer 1", "Clinical input", "#fbe3d4", "#d9825b", False,
         ["Resected tumour\n(surgical specimen)", "Pathological stage\n(TNM, stage group)", "Age and sex",
          "Tumour RNA profile\n(microarray or\nRNA-seq)", "H&E whole-slide\nimage (tested:\nno added value)*"]),
        ("Layer 2", "Pre-processing", "#dde8f6", "#5b84b8", False,
         ["Probe-to-gene mapping\nand log transform", "Within-batch\nstandardisation",
          "Four Hallmark module scores\n(proliferation, IFN-γ, EMT, hypoxia)"]),
        ("Layer 3", "Prognostic model", "#e6e0f2", "#7a68ad", False,
         ["Frozen Cox model:\nage + sex + stage + 4 modules", "Risk score\n(linear predictor)",
          "Stage I high-risk flag\n(> 67th development percentile)"]),
        ("Layer 4", "Decision-support\noutput", "#fdf1c7", "#c9a227", False,
         ["Low risk", "High risk\n(stage I: about 2× the\nrisk of death)", "Module profile\n(what drives the risk)",
          "3- and 5-year survival\n(after local\nrecalibration)†"]),
        ("Layer 5", "Deployment", "#e2f0de", "#6c9e5f", True,
         ["Laboratory information\nsystem / EHR integration", "Structured report for\nthe tumour board",
          "Site-level recalibration\nof absolute risks"]),
        ("Layer 6", "Prospective\nvalidation", "#d8eeee", "#4f9a9a", True,
         ["Prospective multicentre\ncohort", "Trial of adjuvant therapy\nin high-risk stage I", "Monitoring of drift\nand recalibration"]),
    ]
    LH, GAP, TOP = 0.86, 0.25, H - 0.56
    X0, X1, LB0, LB1, IT0, IT1, IG = 0.05, 7.15, 0.12, 1.22, 1.31, 7.08, 0.07
    DASH = (0, (3.5, 2.2))
    for k, (num, name, fc, ec, proposed, items) in enumerate(LAYERS):
        y1 = TOP - k * (LH + GAP)
        y0 = y1 - LH
        c.rbox(X0, y0, X1 - X0, LH, fc=fc, ec=ec, lw=1.0, r=0.10, ls=DASH, z=1, alpha=0.55 if proposed else 1.0)
        c.rbox(LB0, y0 + 0.09, LB1 - LB0, LH - 0.18, fc="white", ec=ec, lw=1.1, r=0.07, z=2)
        lb = (LB0, LB1, y0 + 0.09, y1 - 0.09)
        nl = name.count("\n") + 1
        c.text((LB0 + LB1) / 2, (y0 + y1) / 2 + 0.065 * nl, num, box=lb, size=7.4, fontweight="bold")
        c.text((LB0 + LB1) / 2, (y0 + y1) / 2 - 0.075, name, box=lb, size=7.4, fontweight="bold")
        n = len(items)
        w = (IT1 - IT0 - (n - 1) * IG) / n
        for j, it in enumerate(items):
            bx = IT0 + j * (w + IG)
            grey = it.endswith("*")
            dashed = proposed or it[-1] in "*†"
            c.rbox(bx, y0 + 0.11, w, LH - 0.22, fc="#ededed" if grey else "white", ec="#777777" if dashed else "#333333",
                   lw=0.9, r=0.06, ls=DASH if dashed else "-", z=2)
            c.text(bx + w / 2, (y0 + y1) / 2, it, box=(bx, bx + w, y0 + 0.11, y1 - 0.11), size=6.9 if n < 5 else 6.7,
                   color="#6b6b6b" if grey else "#1a1a1a")
        if k < len(LAYERS) - 1:
            for xa in (IT0 + (IT1 - IT0) * f for f in (0.18, 0.5, 0.82)):
                c.arrow(xa, y0 - 0.03, xa, y0 - GAP + 0.03, color="#333333", lw=1.1, ms=9, z=3)
    foot = ("* H&E slides were analysed with pathology foundation models, late fusion, distillation, deep fusion and six "
            "established deep survival models; none added to\n   stage and RNA in the external cohort, so slides are not part "
            "of the pathway.   † Absolute risks need local recalibration (examined post hoc).\n"
            "Boxes with solid outlines: developed and validated in this study. Boxes with dashed outlines: proposed, not "
            "implemented or evaluated.\nEHR, electronic health record; EMT, epithelial–mesenchymal transition.")
    c.text(0.08, 0.30, foot, ha="left", size=6.5, color="#333333", linespacing=1.3)
    c.finish("Figure10")
    S.save(c.fig, "Figure10", svg=True, check=False)


# ====================================================================== Figure 2: study overview (redesigned)
def _asset(name):
    for d in ASSETS:
        f = d / name
        if f.exists():
            from PIL import Image
            return np.asarray(Image.open(f).convert("RGB"))
    return None


def _fake_he(n=96, seed=0):
    """Stylised H&E texture (used only when no real tile image is available)."""
    rng = np.random.default_rng(seed)
    img = np.ones((n, n, 3)) * np.array([0.93, 0.74, 0.84])
    yy, xx = np.mgrid[:n, :n]
    for _ in range(int(n * 0.55)):
        cx, cy, r = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(n * 0.03, n * 0.07)
        m = ((xx - cx) / r) ** 2 + ((yy - cy) / (r * rng.uniform(0.7, 1.1))) ** 2 < 1
        img[m] = np.array([0.42, 0.25, 0.55]) * rng.uniform(0.8, 1.15)
    return np.clip(img, 0, 1)


def figure2():
    """Overview of the study: three parts drawn on the same four steps, from patient data to clinical output."""
    Wd, Hd = S.W, 7.44
    c = Canvas(Wd, Hd)
    ax = c.ax
    BLUE, ORANGE, PURPLE = "#1f63b8", "#d4572a", "#6a4aa8"
    TINT = {BLUE: "#eef4fb", ORANGE: "#fdf1ea", PURPLE: "#f3effa"}
    GREY, LINE = "#5d6470", "#b8bec7"
    MOD = [("Proliferation", "#cf3a45"), ("IFN-γ", "#18a07a"), ("EMT", "#e09a22"), ("Hypoxia", "#4a68d0")]
    COL = [(0.30, 1.86), (2.04, 3.66), (3.84, 5.50), (5.68, 7.12)]
    STEP = ["Patients and data", "What the model sees", "Survival model", "Clinical output"]

    # ---------------------------------------------------------------- step header
    yh = Hd - 0.18
    for i, ((x0, x1), lab) in enumerate(zip(COL, STEP)):
        ax.add_patch(Circle((x0 + 0.10, yh), 0.085, fc=S.INK, ec="none", zorder=5))
        c.text(x0 + 0.10, yh - 0.004, str(i + 1), size=6.6, color="white", fontweight="bold")
        c.text(x0 + 0.23, yh, lab, ha="left", size=7.6, fontweight="bold", color=S.INK, box=(x0, x1 + 0.12, yh - 0.12, yh + 0.12))
        if i < 3:
            c.arrow(x1 - 0.05, yh, COL[i + 1][0] - 0.04, yh, color=LINE, lw=0.9, ms=7)

    # ---------------------------------------------------------------- helpers
    def band(y0, y1, col, letter, title, question):
        c.rbox(0.05, y0, Wd - 0.10, y1 - y0, fc=TINT[col], ec=lighten(col, 0.55), lw=0.8, r=0.09, z=0)
        c.rect(0.05, y0 + 0.09, 0.16, y1 - y0 - 0.18, fc=col, ec="none", z=1)
        c.rbox(0.05, y0, 0.16, y1 - y0, fc=col, ec="none", r=0.06, z=1)
        c.text(0.13, y1 - 0.15, letter, size=10, color="white", fontweight="bold")
        c.text(0.13, (y0 + y1) / 2 - 0.08, title, size=7.6, color="white", fontweight="bold", rotation=90)
        c.text(0.30, y1 - 0.15, question, ha="left", size=7.4, color=col, fontweight="bold", style="italic",
               box=(0.28, Wd - 0.1, y1 - 0.3, y1))
        return y0 + 0.10, y1 - 0.30                                       # card bottom, card top

    def card(x0, x1, y0, y1, col, title=None, fc="white"):
        c.rbox(x0, y0, x1 - x0, y1 - y0, fc=fc, ec=lighten(col, 0.45), lw=0.8, r=0.06, z=2)
        if title:
            c.text((x0 + x1) / 2, y1 - 0.12, title, size=7.0, fontweight="bold", color=col, box=(x0, x1, y1 - 0.25, y1))

    def flow(i, y, col):
        c.arrow(COL[i][1] + 0.015, y, COL[i + 1][0] - 0.015, y, color=col, lw=1.6, ms=9, z=6)

    def note(x0, x1, y, s, italic=True, size=6.2, color=None):
        c.text((x0 + x1) / 2, y, s, size=size, color=color or S.INK2, style="italic" if italic else "normal",
               box=(x0, x1, y - 0.2, y + 0.2))

    def result(x0, x1, y0, y1, col, big, small, glyph=None):
        c.rbox(x0, y0, x1 - x0, y1 - y0, fc="white", ec=col, lw=1.0, r=0.06, z=3)
        tx = x0 + 0.10
        if glyph:
            glyph(x0 + 0.08, y0 + 0.14, 0.44, y1 - y0 - 0.30)
            tx = x0 + 0.60
        c.text(tx, y1 - 0.20, big, ha="left", size=8.6, fontweight="bold", color=col, box=(tx - 0.02, x1, y1 - 0.36, y1))
        c.text(tx, y1 - 0.34, small, ha="left", va="top", size=6.2, color=S.INK2, box=(tx - 0.02, x1, y0, y1 - 0.3))

    def heatmap(x0, y0, w, h, nr, nc, seed, z=4):
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap("RdBu_r")
        rng = np.random.default_rng(seed)
        M = np.clip(rng.normal(0, 1, (nr, nc)) + np.linspace(-0.9, 0.9, nc)[None, :] * rng.choice([-1, 1], (nr, 1)), -2.2, 2.2)
        for i in range(nr):
            for j in range(nc):
                col = cmap((M[i, j] + 2.2) / 4.4)
                ax.add_patch(Rectangle((x0 + j * w / nc, y0 + i * h / nr), w / nc, h / nr, fc=col, ec=col, lw=0.1, zorder=z))
        ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=S.INK2, lw=0.5, zorder=z + 0.1))

    def tile(x0, y0, s, k, z=4):
        im = _asset(f"tile_{k:02d}.png")
        c.image(im if im is not None else _fake_he(96, k), x0, y0, s, s, z=z)
        ax.add_patch(Rectangle((x0, y0), s, s, fc="none", ec="white", lw=0.5, zorder=z + 0.1))

    def chips(x0, y_top, w, h, gap, labelled=True):
        for i, (m, col) in enumerate(MOD):
            yy = y_top - i * (h + gap)
            c.rbox(x0, yy - h, w, h, fc=col, ec="none", r=0.035, z=4)
            if labelled:
                c.text(x0 + w / 2, yy - h / 2, m, size=6.0, color="white", fontweight="bold", box=(x0, x0 + w, yy - h, yy))

    def g_forest(x0, y0, w, h):
        vals = [0.62, 0.30, 0.55, 0.45, 0.20, 0.70]
        zero = x0 + 0.16 * w
        c.line([zero, zero], [y0, y0 + h], color=GREY, lw=0.6, ls=(0, (2, 1.5)))
        for i, v in enumerate(vals):
            yy = y0 + h - 0.03 - i * (h - 0.22) / (len(vals) - 1)
            cx = zero + v * 0.62 * w
            c.line([cx - 0.16 * w, cx + 0.16 * w], [yy, yy], color=BLUE, lw=0.8)
            ax.add_patch(Rectangle((cx - 0.016, yy - 0.016), 0.032, 0.032, fc=BLUE, ec="none", zorder=5))
        p = zero + 0.45 * 0.62 * w
        ax.add_patch(Polygon([[p - 0.10 * w, y0 + 0.05], [p, y0 + 0.10], [p + 0.10 * w, y0 + 0.05], [p, y0]],
                             fc=BLUE, ec="none", zorder=5))

    def g_km(x0, y0, w, h):
        t = np.linspace(0, 1, 50)
        for col, rate in ((BLUE, 0.35), (S.ORANGE, 1.0)):
            s = np.exp(-rate * t ** 1.15)
            ax.plot(x0 + np.repeat(t, 2)[1:] * w, y0 + 0.03 + np.repeat(s, 2)[:-1] * (h - 0.06), color=col, lw=1.2, zorder=5)
        c.line([x0, x0], [y0, y0 + h], color=S.INK2, lw=0.6)
        c.line([x0, x0 + w], [y0, y0], color=S.INK2, lw=0.6)

    def g_null(x0, y0, w, h):
        zero = x0 + 0.5 * w
        c.line([zero, zero], [y0, y0 + h], color=GREY, lw=0.6, ls=(0, (2, 1.5)))
        for i, (v, col) in enumerate(((0.02, ORANGE), (-0.10, ORANGE), (-0.04, ORANGE), (0.05, ORANGE), (-0.07, ORANGE))):
            yy = y0 + h - 0.04 - i * (h - 0.08) / 4
            cx = zero + v * w * 2.2
            c.line([cx - 0.30 * w, cx + 0.30 * w], [yy, yy], color=col, lw=0.8)
            ax.add_patch(Circle((cx, yy), 0.022, fc="white", ec=col, lw=0.8, zorder=5))

    # ================================================================ a: tumour RNA
    a1 = Hd - 0.36
    a0 = a1 - 2.33
    yb, yt = band(a0, a1, BLUE, "a", "Tumour RNA", "Does tumour gene expression add to age, sex and stage?")
    ym = (yb + yt) / 2
    # 1 cohorts
    x0, x1 = COL[0]
    card(x0, x1, yb, yt, BLUE, "12 cohorts, 3 continents")
    c.cylinder(x0 + 0.14, yt - 0.72, 0.40, 0.32, fc="#3b7fd0", ec="#1f4f8f", lw=0.6)
    c.text(x0 + 0.34, yt - 0.56, "439", size=7.0, color="white", fontweight="bold")
    c.text(x0 + 0.66, yt - 0.52, "Development\nGSE68465", ha="left", size=6.6, color=S.INK, fontweight="bold",
           box=(x0 + 0.6, x1, yt - 0.8, yt - 0.25))
    for k, (dx, lab, fc) in enumerate(((0.0, "8", "#8db6e6"), (0.22, "3", "#b9d2f0"))):
        c.cylinder(x0 + 0.13 + dx, yt - 1.17, 0.19, 0.20, fc=fc, ec="#1f4f8f", lw=0.5)
        c.text(x0 + 0.225 + dx, yt - 1.07, lab, size=6.4, color=S.INK, fontweight="bold")
    c.text(x0 + 0.66, yt - 1.02, "External\nvalidation", ha="left", size=6.6, color=S.INK, fontweight="bold",
           box=(x0 + 0.6, x1, yt - 1.3, yt - 0.8))
    c.text((x0 + x1) / 2, yt - 1.42, "8 microarray + 3 RNA-seq\n1,568 patients, 559 deaths", size=6.3, color=S.INK2,
           box=(x0, x1, yt - 1.62, yt - 1.2))
    c.line([x0 + 0.12, x1 - 0.12], [yb + 0.34, yb + 0.34], color=lighten(BLUE, 0.6), lw=0.6)
    c.person(x0 + 0.30, yb + 0.17, s=0.20, color="#41618a")
    c.text(x0 + 0.46, yb + 0.17, "age · sex · stage", ha="left", size=6.6, color=S.INK, fontweight="bold",
           box=(x0 + 0.4, x1, yb, yb + 0.33))
    flow(0, ym, BLUE)
    # 2 genes -> modules
    x0, x1 = COL[1]
    card(x0, x1, yb, yt, BLUE, "Tumour gene expression")
    heatmap(x0 + 0.12, yt - 1.10, 0.60, 0.78, 14, 12, 3)
    c.text(x0 + 0.42, yt - 1.24, "869 genes", size=6.6, color=S.INK, fontweight="bold")
    c.arrow(x0 + 0.77, yt - 0.71, x0 + 0.90, yt - 0.71, color=BLUE, lw=1.0, ms=7)
    chips(x0 + 0.94, yt - 0.34, 0.58, 0.155, 0.045)
    c.text(x0 + 1.23, yt - 1.24, "4 Hallmark\nmodules", size=6.6, color=S.INK, fontweight="bold", box=(x0 + 0.8, x1, yt - 1.42, yt - 1.1))
    note(x0, x1, yb + 0.25, "standardised within each cohort;\nno outcome used")
    flow(1, ym, BLUE)
    # 3 Cox model
    x0, x1 = COL[2]
    card(x0, x1, yb, yt, BLUE, "Penalised Cox model")
    for i, (m, lab) in enumerate((("M1", "age + sex + stage"), ("M2", "M1 + 869 genes"), ("M3", "M1 + 4 modules"),
                                  ("M4", "M1 + genes + modules"))):
        yy = yt - 0.42 - i * 0.212
        c.rbox(x0 + 0.12, yy - 0.085, 0.32, 0.17, fc=BLUE if m == "M3" else lighten(BLUE, 0.78), ec="none", r=0.04, z=4)
        c.text(x0 + 0.28, yy, m, size=6.6, fontweight="bold", color="white" if m == "M3" else BLUE)
        c.text(x0 + 0.52, yy, lab, ha="left", size=6.6, color=S.INK, box=(x0 + 0.48, x1, yy - 0.1, yy + 0.1))
    note(x0, x1, yb + 0.55, "clinical terms unpenalised;\nnested cross-validation", italic=False)
    c.lock(x0 + 0.26, yb + 0.21, s=0.14, color=S.INK)
    c.text(x0 + 0.40, yb + 0.20, "frozen, then applied\nunchanged to 11 cohorts", ha="left", size=6.3, color=S.INK,
           box=(x0 + 0.36, x1, yb + 0.02, yb + 0.4))
    flow(2, ym, BLUE)
    # 4 results
    x0, x1 = COL[3]
    hh = (yt - yb - 0.08) / 2
    result(x0, x1, yt - hh, yt, BLUE, "ΔC +0.028", "over stage in 11\nexternal cohorts", g_forest)
    result(x0, x1, yb, yb + hh, S.ORANGE, "HR 2.08", "stage I: high-risk\nthird vs the rest", g_km)

    # ================================================================ b: H&E slides
    b1 = a0 - 0.13
    b0 = b1 - 2.50
    yb, yt = band(b0, b1, ORANGE, "b", "H&E slides", "Do routine H&E slides add beyond stage and the RNA score?")
    ym = (yb + yt) / 2
    # 1 slides
    x0, x1 = COL[0]
    card(x0, x1, yb, yt, ORANGE, "Diagnostic H&E slides")
    gx0, gw, gh = x0 + 0.10, x1 - x0 - 0.20, 0.80
    gy0 = yt - 0.32 - gh
    c.rbox(gx0, gy0, gw, gh, fc="#f5f6f8", ec="#9aa3ad", lw=0.6, r=0.03, z=3)
    c.rect(gx0 + 0.01, gy0 + 0.01, 0.26, gh - 0.02, fc="#dfe4ea", ec="none", z=3.1)
    c.text(gx0 + 0.14, gy0 + gh / 2, "LUAD", size=6.0, color=GREY, rotation=90)
    th = _asset("slide_thumb.png")
    th = _fake_he(160, 7) if th is None else th
    ih_, iw_ = th.shape[:2]
    ih = gh - 0.08
    iw = ih * iw_ / ih_
    if iw > gw - 0.36:
        iw = gw - 0.36
        ih = iw * ih_ / iw_
    c.image(th, gx0 + 0.29 + (gw - 0.31 - iw) / 2, gy0 + (gh - ih) / 2, iw, ih, z=4)
    c.text(x0 + 0.12, yt - 1.32, "TCGA-LUAD", ha="left", size=6.6, color=S.INK, fontweight="bold", box=(x0, x1, yt - 1.45, yt - 1.2))
    c.text(x1 - 0.12, yt - 1.32, "450 patients", ha="right", size=6.6, color=S.INK, box=(x0, x1, yt - 1.45, yt - 1.2))
    c.text(x0 + 0.12, yt - 1.50, "CPTAC-LUAD", ha="left", size=6.6, color=S.INK, fontweight="bold", box=(x0, x1, yt - 1.63, yt - 1.38))
    c.text(x1 - 0.12, yt - 1.50, "205 patients", ha="right", size=6.6, color=S.INK, box=(x0, x1, yt - 1.63, yt - 1.38))
    note(x0, x1, yb + 0.22, "+ age · sex · stage\n+ frozen RNA score from a", italic=False)
    flow(0, ym, ORANGE)
    # 2 tiles -> foundation model -> embeddings
    x0, x1 = COL[1]
    card(x0, x1, yb, yt, ORANGE, "Tiles and foundation model")
    s_, g_ = 0.15, 0.018
    ty = yt - 0.36
    for i, k in enumerate([1, 3, 4, 5, 9, 10, 11, 13, 14]):
        tile(x0 + 0.10 + (i % 3) * (s_ + g_), ty - (i // 3 + 1) * s_ - (i // 3) * g_, s_, k)
    mid = ty - (3 * s_ + 2 * g_) / 2
    fx = x0 + 0.71
    c.arrow(x0 + 0.60, mid, fx - 0.01, mid, color=ORANGE, lw=1.0, ms=6)
    ax.add_patch(Polygon([[fx, mid + 0.30], [fx + 0.40, mid + 0.15], [fx + 0.40, mid - 0.15], [fx, mid - 0.30]], closed=True,
                         fc=ORANGE, ec="none", zorder=4))
    c.text(fx + 0.19, mid, "FM", size=7.0, color="white", fontweight="bold")
    ex = fx + 0.52
    c.arrow(fx + 0.41, mid, ex - 0.01, mid, color=ORANGE, lw=1.0, ms=6)
    rng = np.random.default_rng(5)
    for i in range(4):
        for j in range(7):
            ax.add_patch(Rectangle((ex + i * 0.055, mid + 0.245 - j * 0.07), 0.045, 0.058,
                                   fc=mix("#ffffff", ORANGE, rng.uniform(0.2, 1.0)), ec="none", zorder=4))
    c.text(x0 + 0.34, ty - 0.62, "tiles, 0.5 µm/px", size=6.0, color=S.INK2, box=(x0, x0 + 0.72, ty - 0.74, ty - 0.5))
    c.text(ex + 0.105, ty - 0.62, "tile\nfeatures", size=6.0, color=S.INK2, box=(ex - 0.15, x1, ty - 0.8, ty - 0.45))
    c.text((x0 + x1) / 2, yt - 1.40, "Foundation model (FM):\nPhikon (768 features) or\nMidnight-12k (3,072 features)",
           size=6.4, color=S.INK, box=(x0, x1, yt - 1.68, yt - 1.12))
    note(x0, x1, yb + 0.16, "frozen encoders, not fine-tuned")
    flow(1, ym, ORANGE)
    # 3 strategies
    x0, x1 = COL[2]
    card(x0, x1, yb, yt, ORANGE, "Ways to combine slides and RNA")
    for i, (h_, d_) in enumerate((("Late fusion (primary)", "slide score added to the Cox model"),
                                  ("H&E-predicted RNA", "slides in place of RNA testing"),
                                  ("Attention learning", "ABMIL slide score"),
                                  ("Six published models", "ABMIL · TransMIL · SNN\nPORPOISE · MCAT · SurvPath"))):
        hgt = 0.42 if i == 3 else 0.33
        top = yt - 0.30 - i * 0.375 - (0.0 if i < 3 else 0.0)
        c.rbox(x0 + 0.08, top - hgt, x1 - x0 - 0.16, hgt, fc=TINT[ORANGE], ec="none", r=0.04, z=3)
        c.text(x0 + 0.15, top - 0.09, h_, ha="left", size=6.6, fontweight="bold", color=ORANGE,
               box=(x0 + 0.1, x1 - 0.08, top - hgt, top))
        c.text(x0 + 0.15, top - 0.18, d_, ha="left", va="top", size=6.0, color=S.INK2, box=(x0 + 0.1, x1 - 0.08, top - hgt, top - 0.14))
    note(x0, x1, yb + 0.12, "each added to age + sex + stage + RNA", size=6.1)
    flow(2, ym, ORANGE)
    # 4 protocol + result
    x0, x1 = COL[3]
    card(x0, x1, yb + 0.80, yt, ORANGE, "Locked protocol")
    for i, (h_, d_) in enumerate((("Develop", "TCGA, cross-fitted"), ("Freeze", "SHA-256 checksum"),
                                  ("Test once", "CPTAC, external"), ("Reverse", "CPTAC → TCGA"))):
        yy = yt - 0.37 - i * 0.245
        ax.add_patch(Circle((x0 + 0.17, yy), 0.072, fc=ORANGE if i == 2 else "white", ec=ORANGE, lw=0.9, zorder=5))
        c.text(x0 + 0.17, yy - 0.003, str(i + 1), size=6.0, color="white" if i == 2 else ORANGE, fontweight="bold")
        c.text(x0 + 0.31, yy + 0.045, h_, ha="left", size=6.6, fontweight="bold", color=S.INK, box=(x0 + 0.26, x1, yy - 0.13, yy + 0.14))
        c.text(x0 + 0.31, yy - 0.075, d_, ha="left", size=6.0, color=S.INK2, box=(x0 + 0.26, x1, yy - 0.15, yy + 0.08))
        if i < 3:
            c.line([x0 + 0.17, x0 + 0.17], [yy - 0.072, yy - 0.245 + 0.072], color=ORANGE, lw=0.8)
    result(x0, x1, yb, yb + 0.72, ORANGE, "No gain", "beyond stage + RNA\nin CPTAC: ΔC from\n−0.017 to +0.003", g_null)

    # ================================================================ c: distillation and deep fusion
    c1_ = b0 - 0.13
    c0_ = c1_ - 1.84
    yb, yt = band(c0_, c1_, PURPLE, "c", "Distillation", "Can slides learn what the RNA knows, and does fusing them with RNA help?")
    ym = (yb + yt) / 2
    # 1 teacher
    x0, x1 = COL[0]
    card(x0, x1, yb, yt, PURPLE, "Teacher: tumour RNA")
    heatmap(x0 + 0.14, yt - 0.92, 0.46, 0.56, 10, 9, 8)
    c.arrow(x0 + 0.66, yt - 0.64, x0 + 0.79, yt - 0.64, color=PURPLE, lw=1.0, ms=6)
    c.rbox(x0 + 0.83, yt - 0.56, 0.60, 0.20, fc=PURPLE, ec="none", r=0.04, z=4)
    c.text(x0 + 1.13, yt - 0.46, "RNA score", size=6.3, color="white", fontweight="bold", box=(x0 + 0.83, x0 + 1.43, yt - 0.56, yt - 0.36))
    for i, (m, col) in enumerate(MOD):
        c.rbox(x0 + 0.83 + i * 0.155, yt - 0.86, 0.135, 0.20, fc=col, ec="none", r=0.03, z=4)
    c.text(x0 + 1.13, yt - 0.98, "4 module scores", size=6.0, color=S.INK2, box=(x0 + 0.7, x1, yt - 1.1, yt - 0.88))
    note(x0, x1, yb + 0.22, "frozen Part A model; never\ntrained on TCGA or CPTAC")
    flow(0, ym, PURPLE)
    # 2 student
    x0, x1 = COL[1]
    card(x0, x1, yb, yt, PURPLE, "Student: slides only")
    for i, k in enumerate([2, 6, 12, 15]):
        tile(x0 + 0.12 + (i % 2) * 0.215, yt - 0.52 - (i // 2) * 0.215, 0.195, k)
    c.arrow(x0 + 0.58, yt - 0.62, x0 + 0.71, yt - 0.62, color=PURPLE, lw=1.0, ms=6)
    c.rbox(x0 + 0.75, yt - 0.86, 0.76, 0.48, fc=lighten(PURPLE, 0.84), ec=PURPLE, lw=0.8, r=0.05, z=4)
    c.text(x0 + 1.13, yt - 0.62, "learns to predict\nthe RNA score\nand modules", size=6.1, color=PURPLE, fontweight="bold",
           box=(x0 + 0.75, x0 + 1.51, yt - 0.86, yt - 0.38))
    note(x0, x1, yb + 0.22, "teacher targets from training\npatients only; ± survival loss")
    flow(1, ym, PURPLE)
    # 3 deep fusion
    x0, x1 = COL[2]
    card(x0, x1, yb, yt, PURPLE, "Deep fusion")
    for i, (lab, col) in enumerate((("student output", PURPLE), ("774 module genes", "#8f7bc6"))):
        yy = yt - 0.46 - i * 0.30
        c.rbox(x0 + 0.08, yy - 0.10, 0.80, 0.20, fc=col, ec="none", r=0.04, z=4)
        c.text(x0 + 0.48, yy, lab, size=6.1, color="white", fontweight="bold", box=(x0 + 0.08, x0 + 0.88, yy - 0.1, yy + 0.1))
        c.arrow(x0 + 0.89, yy, x0 + 0.98, yt - 0.61, color=PURPLE, lw=0.9, ms=6)
    c.rbox(x0 + 1.00, yt - 0.85, 0.56, 0.48, fc=PURPLE, ec="none", r=0.05, z=4)
    c.text(x0 + 1.28, yt - 0.61, "fusion\nnetwork\n→ risk", size=6.2, color="white", fontweight="bold",
           box=(x0 + 1.0, x0 + 1.56, yt - 0.85, yt - 0.37))
    note(x0, x1, yb + 0.22, "an RNA-anchored variant\nstarts from the RNA model")
    flow(2, ym, PURPLE)
    # 4 results
    x0, x1 = COL[3]
    hh = (yt - yb - 0.08) / 2
    result(x0, x1, yt - hh, yt, PURPLE, "8 of 8 runs", "slide-only student fell\nshort of the RNA model")
    result(x0, x1, yb, yb + hh, PURPLE, "No gain", "deep fusion did not beat\nthe RNA model externally")

    c.finish("Figure2")
    S.save(c.fig, "Figure2", photo=True, svg=True, check=False)


ALL = {"1": figure1, "2": figure2, "10": figure10}

if __name__ == "__main__":
    import sys
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
