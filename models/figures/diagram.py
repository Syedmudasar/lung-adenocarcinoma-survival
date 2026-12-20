"""
Small drawing toolkit for the schematic figures (1, 2 and 10). Coordinates are inches on a canvas of the printed size.
Every label is measured after drawing: if it does not fit inside its box (for example because a different font is
installed), its size is reduced in 0.2-pt steps until it fits, and anything still outside is reported.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon, Ellipse, Circle, PathPatch
from matplotlib.path import Path as MPath

from hdstyle import INK, FONT


class Canvas:
    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.W, self.H = w, h
        self.labels = []                              # (text artist, box (x0, x1, y0, y1) or None, min size)

    # ------------------------------------------------------------------ shapes
    def rbox(self, x0, y0, w, h, fc="white", ec=INK, lw=0.8, r=0.06, ls="-", z=2, alpha=1.0):
        p = FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                           zorder=z, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def rect(self, x0, y0, w, h, fc="white", ec="none", lw=0.6, z=2, ls="-", alpha=1.0):
        p = Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def arrow(self, x0, y0, x1, y1, color=INK, lw=1.0, ms=8, z=4, style="-|>", ls="-", conn=None):
        kw = dict(arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=z, ls=ls)
        if conn:
            kw["connectionstyle"] = conn
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), **kw))

    def line(self, xs, ys, color=INK, lw=0.9, z=3, ls="-"):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, ls=ls, solid_capstyle="butt")

    def cylinder(self, x, y, w, h, fc, ec, lw=0.8, z=3, rim=0.16):
        """Database cylinder; (x, y) = bottom-left of the body."""
        ax, e = self.ax, rim * w
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="none", zorder=z))
        ax.add_patch(Ellipse((x + w / 2, y), w, e, fc=fc, ec=ec, lw=lw, zorder=z))
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="none", zorder=z + 0.1))
        ax.plot([x, x], [y, y + h], color=ec, lw=lw, zorder=z + 0.2)
        ax.plot([x + w, x + w], [y, y + h], color=ec, lw=lw, zorder=z + 0.2)
        ax.add_patch(Ellipse((x + w / 2, y + h), w, e, fc=_lighten(fc, 0.35), ec=ec, lw=lw, zorder=z + 0.3))
        th = np.linspace(np.pi, 2 * np.pi, 60)
        ax.plot(x + w / 2 + w / 2 * np.cos(th), y + e / 2 * np.sin(th), color=ec, lw=lw, zorder=z + 0.2)

    def image(self, img, x0, y0, w, h, z=3, interp="lanczos"):
        self.ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), zorder=z, interpolation=interp, aspect="auto")

    def lock(self, x, y, s=0.16, color=INK, z=6):
        """Padlock icon centred at (x, y)."""
        ax = self.ax
        ax.add_patch(FancyBboxPatch((x - s / 2, y - s / 2), s, s * 0.78, boxstyle=f"round,pad=0,rounding_size={s * 0.12}",
                                    fc=color, ec="none", zorder=z))
        th = np.linspace(0, np.pi, 40)
        ax.plot(x + s * 0.30 * np.cos(th), y + s * 0.28 + s * 0.30 * np.sin(th), color=color, lw=1.6 * s / 0.16,
                zorder=z, solid_capstyle="butt")
        ax.plot([x - s * 0.30, x - s * 0.30], [y + s * 0.20, y + s * 0.28], color=color, lw=1.6 * s / 0.16, zorder=z)
        ax.plot([x + s * 0.30, x + s * 0.30], [y + s * 0.20, y + s * 0.28], color=color, lw=1.6 * s / 0.16, zorder=z)
        ax.add_patch(Circle((x, y - s * 0.13), s * 0.09, fc="white", ec="none", zorder=z + 0.1))

    def person(self, x, y, s=0.2, color=INK, z=5):
        """Simple patient icon (head + shoulders) centred at (x, y)."""
        ax = self.ax
        ax.add_patch(Circle((x, y + s * 0.28), s * 0.2, fc=color, ec="none", zorder=z))
        th = np.linspace(0, np.pi, 40)
        verts = np.column_stack([x + s * 0.42 * np.cos(th), y - s * 0.35 + s * 0.42 * np.sin(th)])
        ax.add_patch(Polygon(verts, closed=True, fc=color, ec="none", zorder=z))

    # ------------------------------------------------------------------ text
    def text(self, x, y, s, box=None, size=7.0, minsize=5.6, **kw):
        a = dict(ha="center", va="center", fontsize=size, color=INK, linespacing=1.22, zorder=8)
        a.update(kw)
        t = self.ax.text(x, y, s, **a)
        self.labels.append((t, box, minsize))
        return t

    def finish(self, name, report=True):
        """Shrink any label that overflows its box; report what still does not fit."""
        fig, ax = self.fig, self.ax
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        bad = []
        for t, box, mn in self.labels:
            lim = box or (0.02, self.W - 0.02, 0.01, self.H - 0.01)
            for _ in range(40):
                bb = t.get_window_extent(r).transformed(inv)
                ok = bb.x0 >= lim[0] + 0.015 and bb.x1 <= lim[1] - 0.015 and bb.y0 >= lim[2] + 0.008 and bb.y1 <= lim[3] - 0.008
                if ok or t.get_fontsize() <= mn:
                    break
                t.set_fontsize(round(t.get_fontsize() - 0.2, 2))
            if not ok:
                bad.append(t.get_text()[:28].replace("\n", " "))
        if report:
            sizes = [t.get_fontsize() for t, _, _ in self.labels]
            small = sorted({(round(t.get_fontsize(), 1), t.get_text()[:22].replace("\n", " ")) for t, _, _ in self.labels
                            if t.get_fontsize() < 6.0})
            if small:
                print(f"    {name}: labels below 6 pt: {small}")
            print(f"    {name}: {len(self.labels)} labels, smallest {min(sizes):.1f} pt, font {FONT}"
                  + (f" | STILL OUTSIDE BOX: {bad}" if bad else " | all labels fit"))
        return bad


def _lighten(c, f):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


lighten = _lighten


def mix(c1, c2, f):
    import matplotlib.colors as mc
    a, b = np.array(mc.to_rgb(c1)), np.array(mc.to_rgb(c2))
    return tuple(a * (1 - f) + b * f)
