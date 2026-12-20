"""
Figures 7 and 8 at journal print size (7.2 in wide, 7 pt type), from the same model and the same pre-specified
choices as models/paper2/slide_maps.py (nothing is re-selected): Phikon features, H&E-predicted proliferation
regression fitted on all TCGA-LUAD patients and applied to CPTAC-LUAD with CPTAC's own standardisation; examples =
CPTAC patients whose measured RNA risk score is nearest the 90th and 10th percentile (slide with most tiles);
gallery = 8 highest and 8 lowest slide-predicted proliferation, best / worst tile each.
Differences from slide_maps.py are only visual: larger overview images (max side 3,200 px instead of 1,600),
tiles read at the scanner's native resolution (no resizing to 224 px), and print-size layout.
Also writes the images used in Figure 2 (outputs/figures_hd/assets/: slide_thumb.png, tile_01..16.png).

Usage (from HCAF_Project, CPU, about 10-20 min):  python models/figures/fig_slides.py [7 8]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hdstyle as S                                                    # noqa: E402

MAX_SIDE = 3200            # overview resolution for Figure 7 (slide_maps.py used 1,600)
PX_PER_IN = 600            # images are resampled to 600 pixels per printed inch


def _setup():
    sys.argv = [sys.argv[0], "develop", "phikon"]
    sys.path.insert(0, str(S.models_dir() / "rank1"))
    sys.path.insert(0, str(S.models_dir() / "paper2"))
    import partb_models as p                                         # noqa: E402
    import tile_slides as ts                                         # noqa: E402
    return p, ts


def compute():
    """Everything slide_maps.py computes, returned as a dict (no figures)."""
    p, ts = _setup()
    p.ENC = "phikon"
    FEAT = Path("data/features") / p.ENC
    fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    names = fin["P3"]["features"][4:]
    PRO = [i for i, n in enumerate(names) if any(k in n.upper() for k in ("E2F", "G2M", "PROLIF"))]
    assert len(PRO) == 1, names
    PRO = PRO[0]

    def measured(rna):
        common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
        base = rna[common].mean(axis=1)
        M = np.column_stack([rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base for m in names])
        return np.column_stack([p.zs(M)[0], p.rna_score(rna)[0]])

    ct, Ft, rt, _ = p.cohort("TCGA-LUAD", "tcga_luad")
    cc, Fc, rc, _ = p.cohort("CPTAC-LUAD", "cptac_luad")
    Yt, Yc = measured(rt), measured(rc)
    RISK = Yt.shape[1] - 1
    m_pro = p.reg_fit(Ft, Yt[:, PRO], 999)
    pat_pro = p.reg_apply(m_pro, Fc, within=True)
    mu_c, sd_c = np.nanmean(Fc, axis=0), np.nanstd(Fc, axis=0)
    sd_c = np.where(sd_c > 0, sd_c, 1.0)

    def tile_score(T):
        Z = np.nan_to_num((T - mu_c) / sd_c)
        return ((Z @ m_pro["V"].T - m_pro["pm"]) / m_pro["psd"]) @ m_pro["w"] + m_pro["ym"]

    man = pd.read_csv("data/slides/manifest.csv")
    man = man[man["collection_id"] == "cptac_luad"]
    per_pat, all_tiles, slides = {}, [], {}
    for i, pid in enumerate(cc["patient"]):
        sums, n = 0.0, 0
        best, worst = (-np.inf, None), (np.inf, None)
        for uid in man.loc[man["PatientID"] == pid, "SeriesInstanceUID"]:
            f = FEAT / f"{uid}.npy"
            if not f.exists():
                continue
            T = np.load(f).astype(np.float32)
            if not len(T):
                continue
            s = tile_score(T)
            slides[uid] = {"patient": pid, "scores": s, "n": len(s)}
            sums, n = sums + s.sum(), n + len(s)
            all_tiles.append(s)
            j, k = int(np.argmax(s)), int(np.argmin(s))
            if s[j] > best[0]:
                best = (float(s[j]), (uid, j))
            if s[k] < worst[0]:
                worst = (float(s[k]), (uid, k))
        per_pat[pid] = {"idx": i, "tile_mean": sums / max(n, 1), "n_tiles": n, "best": best, "worst": worst}
    tm = np.array([per_pat[q]["tile_mean"] for q in cc["patient"]])
    check = float(np.max(np.abs(tm - pat_pro)))
    allv = np.concatenate(all_tiles)
    lo, hi = np.percentile(allv, [2, 98])
    print(f"    CPTAC: {len(cc)} patients, {len(allv)} tiles | max |mean tile score - patient score| = {check:.2e}",
          flush=True)
    return dict(p=p, ts=ts, cc=cc, Yc=Yc, PRO=PRO, RISK=RISK, pat_pro=pat_pro, per_pat=per_pat, slides=slides,
                lo=float(lo), hi=float(hi), check=check)


def _open(ts, pid, uid):
    return ts.open_series(Path("data/slides") / "cptac_luad" / pid / uid)


def _resample(img, w_in, h_in=None):
    """Resample an RGB uint8 array to PX_PER_IN for its printed size (keeps the PDF small and the PNG sharp)."""
    from PIL import Image
    im = Image.fromarray(img)
    w = max(8, int(round(w_in * PX_PER_IN)))
    h = max(8, int(round((h_in if h_in else w_in * im.height / im.width) * PX_PER_IN)))
    return np.asarray(im.resize((w, h), Image.LANCZOS))


def read_tile(ts, slides, uid, row):
    from PIL import Image
    pid = slides[uid]["patient"]
    tf = pd.read_csv(Path("data/tiles") / f"{uid}.csv")
    x, y, z = (int(v) for v in tf.loc[row, ["x0", "y0", "size0"]])
    s = _open(ts, pid, uid)
    im = s.read_region((x, y), 0, (z, z)).convert("RGB")
    if int(tf.loc[row, "ycc"]):
        im = Image.fromarray(np.asarray(im), mode="YCbCr").convert("RGB")
    return np.asarray(im)                                           # native resolution (no resizing to 224 px)


# =================================================================== Figure 7
def fig7(R):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from PIL import Image
    from scipy import ndimage as ndi
    ts, cc, Yc, slides = R["ts"], R["cc"], R["Yc"], R["slides"]
    CMAP = plt.get_cmap("RdYlBu_r")
    norm = Normalize(R["lo"], R["hi"])

    def pick(q):
        r = Yc[:, R["RISK"]]
        i = int(np.argmin(np.abs(r - np.percentile(r, q))))
        pid = cc["patient"].iloc[i]
        uid = max((u for u in slides if slides[u]["patient"] == pid), key=lambda u: slides[u]["n"])
        return i, pid, uid

    Wd = S.W
    left, gap, pw, cbw = 0.50, 0.07, 2.0, 0.085
    ph = 2.0
    top_pad, row_gap = 0.30, 0.34
    Hd = top_pad + 2 * ph + row_gap + 0.08
    fig = plt.figure(figsize=(Wd, Hd))
    info = {}
    for row, (q, lab) in enumerate(((90, "High RNA risk (90th percentile)"),
                                    (10, "Low RNA risk (10th percentile)"))):
        i, pid, uid = pick(q)
        s = _open(ts, pid, uid)
        mask, thumb, ds, ycc = ts.tissue_mask(s, max_side=MAX_SIDE)
        th = np.asarray(thumb)
        tf = pd.read_csv(Path("data/tiles") / f"{uid}.csv")
        sc = slides[uid]["scores"]
        H, W = th.shape[:2]
        heat = np.full((H, W), np.nan)
        tiles = np.zeros((H, W), bool)
        for (x, y, z), v in zip(tf[["x0", "y0", "size0"]].to_numpy(), sc):
            r0, r1 = int(y / ds), max(int((y + z) / ds), int(y / ds) + 1)
            c0, c1 = int(x / ds), max(int((x + z) / ds), int(x / ds) + 1)
            heat[r0:r1, c0:c1] = v
            tiles[r0:r1, c0:c1] = True
        rows, cols = np.where(tiles | (mask if mask.shape[:2] == (H, W) else tiles))
        pad = int(20 * MAX_SIDE / 1600)
        r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad, H)
        c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad, W)

        def crop(a):
            return a[r0:r1, c0:c1]

        gray = np.repeat(np.asarray(Image.fromarray(th).convert("L"))[..., None], 3, axis=2)
        a1 = crop(th)
        a2 = crop(th).astype(float) / 255
        a2[crop(tiles)] = 0.55 * a2[crop(tiles)] + 0.45 * np.array([0.35, 0.80, 0.35])
        a3 = crop(gray).astype(float) / 255 * 0.55 + 0.45
        hv = crop(heat)
        col = CMAP(norm(np.nan_to_num(hv, nan=R["lo"])))[..., :3]
        ok = ~np.isnan(hv)
        a3[ok] = 0.25 * a3[ok] + 0.75 * col[ok]
        imgs = [a1, (a2 * 255).astype(np.uint8), (a3 * 255).astype(np.uint8)]
        hh, ww = a1.shape[:2]
        scale = min(pw / ww, ph / hh)                                    # inches per pixel, same for the three
        w_in, h_in = ww * scale, hh * scale
        y0 = Hd - top_pad - (row + 1) * ph - row * row_gap
        titles = ("H&E whole-slide image", f"Tiles analysed (n = {len(sc):,})", "Slide-predicted proliferation")
        for k, (img, ttl) in enumerate(zip(imgs, titles)):
            x0 = left + k * (pw + gap) + (pw - w_in) / 2
            ax = fig.add_axes([x0 / Wd, (y0 + ph - h_in) / Hd, w_in / Wd, h_in / Hd])
            ax.imshow(_resample(img, w_in, h_in), interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            fig.text((left + k * (pw + gap) + 0.02) / Wd, (y0 + ph + 0.04) / Hd, "ABCDEF"[row * 3 + k], fontsize=9,
                     fontweight="bold", va="bottom", ha="left", color=S.INK)
            fig.text((left + k * (pw + gap) + 0.2) / Wd, (y0 + ph + 0.05) / Hd, ttl, fontsize=7.0, va="bottom",
                     ha="left", color=S.INK)
        meas, pred = float(Yc[i, R["PRO"]]), float(R["pat_pro"][i])
        fig.text(0.10 / Wd, (y0 + ph / 2) / Hd, lab, rotation=90, ha="center", va="center", fontsize=6.6,
                 color=S.INK, fontweight="bold")
        fig.text(0.30 / Wd, (y0 + ph / 2) / Hd, f"proliferation: measured {S.minus(meas, '{:+.2f}')} SD,\n"
                 f"slide-predicted {S.minus(pred, '{:+.2f}')} SD", rotation=90, ha="center", va="center", fontsize=6.3,
                 color=S.INK2, linespacing=1.25)
        info[f"p{q}"] = {"patient": pid, "slide": uid, "n_tiles": int(len(sc)), "measured_proliferation": meas,
                         "slide_predicted_proliferation": pred}
        if q == 10:                                                      # tissue cut-out for Figure 2
            m = crop(mask) if mask.shape[:2] == (H, W) else crop(tiles)
            lab_, n_ = ndi.label(m)
            if n_:
                big = np.argmax(ndi.sum(m, lab_, range(1, n_ + 1))) + 1
                m = ndi.binary_fill_holes(lab_ == big)
            cut = a1.copy()
            cut[~m] = 255
            rr, cc_ = np.where(m)
            cut = cut[rr.min():rr.max() + 1, cc_.min():cc_.max() + 1]
            im = Image.fromarray(cut)
            im.thumbnail((900, 900), Image.LANCZOS)
            (S.OUT / "assets").mkdir(parents=True, exist_ok=True)
            im.save(S.OUT / "assets" / "slide_thumb.png")
    cx = left + 3 * pw + 2 * gap + 0.10
    cax = fig.add_axes([cx / Wd, (Hd / 2 - 0.9) / Hd, cbw / Wd, 1.8 / Hd])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.2, length=2, width=0.5)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: S.minus(v, "{:g}")))
    cb.set_label("Tile-level slide-predicted proliferation (SD)", fontsize=6.6, labelpad=3)
    S.save(fig, "Figure7", photo=True)
    return info


# =================================================================== Figure 8
def fig8(R):
    import matplotlib.pyplot as plt
    from PIL import Image
    cc, per_pat, ts, slides = R["cc"], R["per_pat"], R["ts"], R["slides"]
    order = np.argsort(R["pat_pro"])
    hi_p = [cc["patient"].iloc[i] for i in order[::-1][:8]]
    lo_p = [cc["patient"].iloc[i] for i in order[:8]]
    Wd = S.W
    left, gap = 0.06, 0.055
    tw = (Wd - 2 * left - 7 * gap) / 8
    head, ttl = 0.2, 0.17
    Hd = 2 * (head + ttl + tw) + 0.12
    fig = plt.figure(figsize=(Wd, Hd))
    gal = {"high": [], "low": []}
    (S.OUT / "assets").mkdir(parents=True, exist_ok=True)
    n_asset = 0
    for row, (group, key, lab) in enumerate(((hi_p, "best", "Highest slide-predicted proliferation (best tile of each patient)"),
                                             (lo_p, "worst", "Lowest slide-predicted proliferation (lowest tile of each patient)"))):
        ytop = Hd - row * (head + ttl + tw + 0.06)
        fig.text(left / Wd, (ytop - 0.03) / Hd, "AB"[row], fontsize=9, fontweight="bold", va="top", ha="left")
        fig.text((left + 0.2) / Wd, (ytop - 0.045) / Hd, lab, fontsize=7.0, va="top", ha="left", color=S.INK)
        for k, pid in enumerate(group):
            v, (uid, j) = per_pat[pid][key]
            img = read_tile(ts, slides, uid, j)
            x0 = left + k * (tw + gap)
            y0 = ytop - head - ttl - tw
            ax = fig.add_axes([x0 / Wd, y0 / Hd, tw / Wd, tw / Hd])
            ax.imshow(_resample(img, tw, tw), interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
                sp.set_color("#c9cdd2")
            fig.text((x0 + tw / 2) / Wd, (y0 + tw + 0.035) / Hd, f"tile score {S.minus(v, '{:+.1f}')}", fontsize=6.4,
                     ha="center", va="bottom", color=S.INK2)
            gal["high" if row == 0 else "low"].append({"patient": pid, "tile_score": v})
            n_asset += 1
            im = Image.fromarray(img)
            im.thumbnail((480, 480), Image.LANCZOS)
            im.save(S.OUT / "assets" / f"tile_{n_asset:02d}.png")
    S.save(fig, "Figure8", photo=True)
    return gal


def run(which=("7", "8")):
    R = compute()
    res = {"n_patients": int(len(R["cc"])), "colour_range_p2_p98": [R["lo"], R["hi"]],
           "max_abs_diff_tile_mean_vs_patient_score": R["check"]}
    if "7" in which:
        res["examples"] = fig7(R)
    if "8" in which:
        res["gallery"] = fig8(R)
    (S.OUT / "data").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(S.OUT / "data" / "slide_figures.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    run([a.upper().replace("FIGURE", "") for a in sys.argv[1:]] or ("7", "8"))
