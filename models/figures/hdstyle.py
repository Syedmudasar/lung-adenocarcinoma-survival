"""
Shared style for every figure of the paper (journal print size, one font, one colour meaning).

Size      Every figure is drawn at its printed size: 7.2 in (183 mm) wide = the two-column text width of the
          journal layout (supplement: 6.3 in = its A4 text width), so LaTeX places it at 100 % and the type is
          exactly the size set here (6.5-9 pt).
Font      Arial / Helvetica if installed, otherwise Liberation Sans (Arial-compatible; shipped in fonts/), otherwise
          TeX Gyre Heros, Nimbus Sans, FreeSans, otherwise DejaVu Sans. Force one with FIG_FONT="Liberation Sans" or give a
          .ttf/.otf file with FIG_FONT_FILE=/path/font.ttf. Fonts are embedded (TrueType) in PDF output.
Output    outputs/figures_hd/<Name>.pdf  vector (best for LaTeX/Overleaf and for the journal upload)
                             <Name>.png  600 dpi (Word, slides)
                             <Name>.tif  LZW-compressed TIFF; 1000 dpi for line art, 600 dpi for figures with
                                         slide images (Elsevier artwork guidance: line art 1000 dpi, combination
                                         artwork 500 dpi, photographs 300 dpi)
Colours   black = clinical model, blue = RNA module score (and Phikon), aqua-green = 869-gene model,
          orange = high risk (and Midnight-12k), grey = reference lines. Same hues as in the paper text.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib import font_manager                                 # noqa: E402

OUT = Path(os.environ.get("FIG_OUT", "outputs/figures_hd"))
W = 7.2                                                             # printed width, inches (two columns)
W1 = 3.45                                                           # one column
WS = 6.3                                                            # supplement text width (A4, 2.5 cm margins)

INK, INK2, MUTED, GRID, REF = "#1b1f24", "#3d434b", "#6b7280", "#e7e8eb", "#9aa0a8"
BLUE, AQUA, ORANGE, RED = "#2a6fd1", "#16a37b", "#e8622c", "#c8323b"
PURPLE, GOLD = "#6c4fb0", "#d99a1e"
PHIKON, MIDNIGHT = BLUE, ORANGE
MODULE_COLOURS = {"Proliferation": "#cf3a45", "IFN-γ": "#18a07a", "EMT": "#e09a22", "Hypoxia": "#4a68d0"}

_PREFERRED = ("Arial", "Helvetica", "Liberation Sans", "TeX Gyre Heros", "Nimbus Sans", "Nimbus Sans L", "FreeSans",
              "Arimo", "DejaVu Sans")


def _register_bundled_fonts():
    """Fonts shipped in models/figures/fonts (Liberation Sans, SIL OFL 1.1) so that output is the same on every machine."""
    d = Path(__file__).resolve().parent / "fonts"
    for f in sorted(d.glob("*.[ot]tf")) if d.is_dir() else []:
        try:
            font_manager.fontManager.addfont(str(f))
        except Exception:
            pass


def _pick_font():
    _register_bundled_fonts()
    f = os.environ.get("FIG_FONT_FILE")
    if f and Path(f).exists():
        font_manager.fontManager.addfont(f)
        return font_manager.FontProperties(fname=f).get_name()
    want = os.environ.get("FIG_FONT")
    names = {x.name for x in font_manager.fontManager.ttflist}
    if want and want in names:
        return want
    for n in _PREFERRED:
        if n in names:
            return n
    return "DejaVu Sans"


FONT = _pick_font()
plt.rcParams.update({
    "font.family": FONT, "font.size": 7.0, "axes.titlesize": 7.5, "axes.labelsize": 7.0, "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6, "legend.fontsize": 6.6, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.linewidth": 0.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "lines.linewidth": 1.1, "lines.solid_capstyle": "round", "patch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "mathtext.default": "regular",
    "figure.dpi": 150, "savefig.dpi": 600, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name, photo=False, svg=False, check=True):
    """Write <name>.pdf (vector), .png (600 dpi) and .tif (1000 dpi line art / 600 dpi with photographs).
    With check=True, warns if any text or axis sticks out of the page (it would be cut off)."""
    OUT.mkdir(parents=True, exist_ok=True)
    if check:
        warn_outside(fig, name)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    try:
        fig.savefig(OUT / f"{name}.tif", dpi=600 if photo else 1000, pil_kwargs={"compression": "tiff_lzw"})
    except Exception as ex:                                          # very old Pillow: skip TIFF, keep PDF/PNG
        print(f"    (TIFF not written for {name}: {ex!r})")
    if svg:
        fig.savefig(OUT / f"{name}.svg")
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"  saved {OUT / name}.pdf / .png / .tif   ({w:.2f} x {h:.2f} in = {w * 25.4:.0f} x {h * 25.4:.0f} mm, font {FONT})",
          flush=True)


def _drawn_texts(fig):
    """Texts that will actually be drawn (tick labels outside the view limits are skipped)."""
    out = list(fig.texts)
    for leg in fig.legends:
        out += leg.get_texts()
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison and not ax.texts:
            continue
        out += list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        if ax.get_legend():
            out += ax.get_legend().get_texts()
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(axis.get_view_interval())
                eps = 1e-9 * max(1.0, abs(hi - lo))
                for tk in axis.get_major_ticks():
                    if lo - eps <= tk.get_loc() <= hi + eps:
                        out += [tk.label1, tk.label2]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def warn_outside(fig, name, tol=0.01):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W_, H_ = fig.get_size_inches() * fig.dpi
    bad = []
    for t in _drawn_texts(fig):
        bb = t.get_window_extent(r)
        if bb.x0 < -tol * fig.dpi or bb.y0 < -tol * fig.dpi or bb.x1 > W_ + tol * fig.dpi or bb.y1 > H_ + tol * fig.dpi:
            bad.append(t.get_text()[:30])
    if bad:
        print(f"    WARNING {name}: text outside the page: {bad[:6]}")


def panel(ax, letter, x=-0.12, y=1.04, size=9.0, upper=False):
    ax.text(x, y, letter.upper() if upper else letter, transform=ax.transAxes, fontsize=size, fontweight="bold",
            color=INK, va="bottom", ha="left")


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def minus(x, fmt="{:+.3f}"):
    """Typographic minus sign for numbers in labels (a value that rounds to zero is written without a minus)."""
    out = fmt.format(x)
    if out.lstrip("+-").strip("0.") == "" and out.startswith("-"):
        out = fmt.format(0.0)
    return out.replace("-", "\u2212")


def dl_pool(y, se):
    """DerSimonian-Laird random-effects pooling (as in the analysis scripts)."""
    import numpy as np
    y, se = np.asarray(y, float), np.asarray(se, float)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[ok], se[ok]
    w = 1 / se ** 2
    f = np.sum(w * y) / np.sum(w)
    Q, k = float(np.sum(w * (y - f) ** 2)), len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w))) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2)
    est, s = float(np.sum(ws * y) / np.sum(ws)), float(np.sqrt(1 / np.sum(ws)))
    i2 = float(max(0.0, (Q - (k - 1)) / Q) * 100) if Q > 0 else 0.0
    return est, est - 1.96 * s, est + 1.96 * s, i2


def ci_list(x):
    """Confidence interval stored as a list or as its string form '[lo, hi]' (pandas CSV)."""
    import ast
    return ast.literal_eval(x) if isinstance(x, str) else list(x)


def fmt_ci(est, lo, hi, nd=3, sign=True):
    f = "{:+.%df}" % nd if sign else "{:.%df}" % nd
    return minus(est, f) + " (" + minus(lo, f) + ", " + minus(hi, f) + ")"


def km_steps(t, e):
    """Kaplan-Meier estimate with 95% CI (Greenwood, log-log), as step arrays; no lifelines needed for plotting."""
    from lifelines import KaplanMeierFitter
    km = KaplanMeierFitter().fit(t, e)
    sf, cb = km.survival_function_, km.confidence_interval_
    return sf.index.to_numpy(), sf.iloc[:, 0].to_numpy(), cb.iloc[:, 0].to_numpy(), cb.iloc[:, 1].to_numpy(), km


def at_risk(t, grid):
    import numpy as np
    t = np.asarray(t)
    return [int((t >= g).sum()) for g in grid]


def pfmt(p):
    """p value as text: 0.03, 0.002, or 9 x 10^-9 (superscript exponent) below 0.001."""
    if p is None or not p == p:
        return "n/a"
    if p >= 0.001:
        return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"
    mant, ex = f"{p:.1e}".split("e")
    mant = mant.rstrip("0").rstrip(".")
    return f"{mant} × 10$^{{\\minus{int(abs(int(ex)))}}}$".replace("\\minus", "-")


def models_dir():
    """models/ folder of the project (holds rank1/, paper2/, figures/), whether or not figures/ is a symlink."""
    for d in (Path(__file__).absolute().parents[1], Path.cwd() / "models", Path(__file__).resolve().parents[1]):
        if (d / "paper2").is_dir():
            return d
    raise FileNotFoundError("models/paper2 not found: run from the project folder (HCAF_Project)")


_MEASURE = {}


def text_width(s, size=7.0, weight="normal", style="normal"):
    """Printed width of a text in inches, in the font actually used (layouts adapt to wider fonts)."""
    key = (s, size, weight, style)
    if key not in _MEASURE:
        if "fig" not in _MEASURE:
            f = plt.figure(figsize=(2, 2), dpi=72)
            _MEASURE["fig"], _MEASURE["r"] = f, f.canvas.get_renderer()
        f = _MEASURE["fig"]
        t = f.text(0, 0, s, fontsize=size, fontweight=weight, style=style)
        _MEASURE[key] = t.get_window_extent(_MEASURE["r"]).width / 72.0
        t.remove()
    return _MEASURE[key]


def max_width(items, size=7.0, weight="normal", style="normal"):
    return max([text_width(str(x), size, weight, style) for x in items] + [0.0])
