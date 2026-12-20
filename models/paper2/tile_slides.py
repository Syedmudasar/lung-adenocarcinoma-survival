"""
Paper 2, step A: tissue detection and tile coordinates (CPU; no images are written except QC thumbnails).

Pre-specified settings (fixed before any outcome is looked at):
  target resolution 0.5 um/pixel (20x); tile 224 x 224 pixels at that resolution, non-overlapping grid;
  tissue = colour distance from the slide's own background (median colour of its most common colour bin) above the
    Otsu threshold (floor 20); black (missing) areas excluded; small holes/specks removed.
    [Changed 28 Oct 2026, before any outcome use: the first rule (HSV saturation > Otsu, value < 235) failed on
    TCGA DICOM slides, whose background is tinted, giving 0-5% tissue; all slides were re-tiled with this rule.]
  colour: slides whose glass decodes as YCbCr values (about 235/128/128, salmon instead of white) are converted from
    YCbCr to RGB, for the tissue mask and for every tile (flag 'ycc' in the tile file) [added 28 Oct 2026, before any
    feature or outcome use, after QC images of TCGA slides showed salmon glass and blue tissue];
  a tile is kept if >= 50% of its footprint is tissue;
  at most 2,000 tiles per slide, sampled at random with a seed fixed by the slide's SeriesInstanceUID.
Output: data/tiles/<SeriesInstanceUID>.csv (x0, y0 = top-left at level 0; size0 = tile side at level 0; ycc = colour fix)
        data/tiles/summary.csv ; QC thumbnails for 1 in 25 slides in data/tiles/qc/
Resumable: slides with an existing tile file are skipped. Only slides whose patient download is finished are processed.

Usage (from HCAF_Project):  python models/paper2/tile_slides.py [n_processes]
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import openslide
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

SLIDES, OUT = Path("data/slides"), Path("data/tiles")
QC = OUT / "qc"
OUT.mkdir(parents=True, exist_ok=True)
QC.mkdir(parents=True, exist_ok=True)
TARGET_MPP, TILE, MIN_TISSUE, MAX_TILES = 0.5, 224, 0.5, 2000


def otsu(x):
    h, edges = np.histogram(x, bins=256, range=(0, 256))
    w = np.cumsum(h).astype(float)
    m = np.cumsum(h * np.arange(256)).astype(float)
    wb, wf = w[:-1], w[-1] - w[:-1]
    between = (m[-1] * wb - m[:-1] * w[-1]) ** 2 / np.maximum(wb * wf, 1) / max(w[-1], 1)
    return int(np.argmax(between))


def open_series(series_dir):
    dcm = sorted(series_dir.glob("*.dcm"), key=lambda p: p.stat().st_size)
    if not dcm:
        raise FileNotFoundError("no .dcm files")
    return openslide.OpenSlide(str(dcm[-1]))


def background(rgb):
    """Most common colour of the image (glass is one uniform colour); black (missing) areas ignored."""
    gray = rgb.mean(axis=2)
    valid = gray > 25
    q = (rgb // 16).astype(np.int32)
    code = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    if not valid.any():
        return np.array([240.0, 240.0, 240.0]), valid
    mode = np.bincount(code[valid].ravel(), minlength=4096).argmax()
    return np.median(rgb[valid & (code == mode)], axis=0), valid


def looks_ycbcr(bg):
    """Glass decoded without YCbCr->RGB conversion appears as about (Y=235-245, Cb=128, Cr=128): salmon, not white."""
    r, g, b = bg
    return bool(r > 180 and 100 < g < 160 and 100 < b < 160 and abs(g - b) < 20)


def ycc_to_rgb(img):
    return Image.fromarray(np.asarray(img.convert("RGB")), mode="YCbCr").convert("RGB")


def tissue_mask(s, max_side=2048):
    """Returns (mask, overview image in true RGB, level-0 pixels per mask pixel, ycc flag)."""
    lvl = s.get_best_level_for_downsample(max(s.dimensions) / max_side)
    w, h = s.level_dimensions[lvl]
    img = s.read_region((0, 0), lvl, (w, h)).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    bg, valid = background(np.asarray(img).astype(np.float32))
    ycc = looks_ycbcr(bg)
    if ycc:                                                  # colour fix: slide decoded as YCbCr, convert to RGB
        img = ycc_to_rgb(img)
    rgb = np.asarray(img).astype(np.float32)
    bg, valid = background(rgb)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))           # colour distance from this slide's own background
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    m = valid & (d8 > max(otsu(d8[valid]), 20))
    m = ndi.binary_opening(m, iterations=2)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.where(sizes >= 0.0005 * m.size)[0])
    return m, img, s.dimensions[0] / m.shape[1], ycc


def tile_one(args):
    series_uid, series_dir, patient, coll = args
    out = OUT / f"{series_uid}.csv"
    if out.exists():
        return None
    try:
        s = open_series(Path(series_dir))
        mpp = float(s.properties.get("openslide.mpp-x") or 0)
        if not mpp:
            raise ValueError("no microns-per-pixel in slide metadata")
        size0 = int(round(TILE * TARGET_MPP / mpp))                    # tile side at level 0
        mask, thumb, ds, ycc = tissue_mask(s)
        W, H = s.dimensions
        xs, ys = np.arange(0, W - size0 + 1, size0), np.arange(0, H - size0 + 1, size0)
        ii = np.cumsum(np.cumsum(np.pad(mask.astype(np.int32), ((1, 0), (1, 0))), 0), 1)   # integral image
        keep = []
        for y in ys:
            r0, r1 = int(y / ds), max(int((y + size0) / ds), int(y / ds) + 1)
            r0, r1 = min(r0, mask.shape[0] - 1), min(r1, mask.shape[0])
            for x in xs:
                c0, c1 = int(x / ds), max(int((x + size0) / ds), int(x / ds) + 1)
                c0, c1 = min(c0, mask.shape[1] - 1), min(c1, mask.shape[1])
                area = (r1 - r0) * (c1 - c0)
                tissue = ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]
                if area and tissue / area >= MIN_TISSUE:
                    keep.append((x, y))
        n_all = len(keep)
        seed = int(hashlib.md5(series_uid.encode()).hexdigest()[:8], 16)
        if n_all > MAX_TILES:
            idx = np.random.default_rng(seed).choice(n_all, MAX_TILES, replace=False)
            keep = [keep[i] for i in sorted(idx)]
        pd.DataFrame(keep, columns=["x0", "y0"]).assign(size0=size0, ycc=int(ycc)).to_csv(out, index=False)
        if seed % 25 == 0:
            th = thumb.copy()
            d = ImageDraw.Draw(th)
            for x, y in keep:
                d.rectangle([x / ds, y / ds, (x + size0) / ds, (y + size0) / ds], outline=(0, 160, 0))
            th.save(QC / f"{coll}_{patient}_{series_uid[-12:]}.jpg", quality=80)
        return {"series_uid": series_uid, "patient": patient, "collection": coll, "mpp": mpp, "size0": size0,
                "width": W, "height": H, "tissue_fraction": float(mask.mean()), "tiles_available": n_all,
                "tiles_kept": len(keep), "ycc_fixed": int(ycc), "error": ""}
    except Exception as ex:
        return {"series_uid": series_uid, "patient": patient, "collection": coll, "error": repr(ex)}


if __name__ == "__main__":
    man = pd.read_csv(SLIDES / "manifest.csv")
    done = {p.name for p in (SLIDES / "_done").iterdir()} if (SLIDES / "_done").exists() else set()
    man = man[[f"{c}__{p}" in done for c, p in zip(man["collection_id"], man["PatientID"])]]
    jobs = [(r.SeriesInstanceUID, SLIDES / r.collection_id / r.PatientID / r.SeriesInstanceUID, r.PatientID, r.collection_id)
            for r in man.itertuples()]
    todo = [j for j in jobs if not (OUT / f"{j[0]}.csv").exists()]
    print(f"{len(jobs)} downloaded slides; {len(jobs) - len(todo)} already tiled; tiling {len(todo)}", flush=True)
    n_proc = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rows = []
    with ProcessPoolExecutor(n_proc) as ex:
        for k, r in enumerate(ex.map(tile_one, todo, chunksize=1), 1):
            if r:
                rows.append(r)
                msg = r["error"] or f"{r['tiles_kept']} tiles (of {r['tiles_available']}), tissue {r['tissue_fraction']:.0%}, mpp {r['mpp']:.3f}" + (" | colour fixed (YCbCr)" if r.get("ycc_fixed") else "")
                print(f"  [{k}/{len(todo)}] {r['collection']} {r['patient']}: {msg}", flush=True)
    summ = OUT / "summary.csv"
    allr = pd.concat([pd.read_csv(summ), pd.DataFrame(rows)]) if summ.exists() else pd.DataFrame(rows)
    allr = allr.drop_duplicates("series_uid", keep="last")
    allr.to_csv(summ, index=False)
    ok = allr[allr["error"].fillna("") == ""]
    print(f"\nTiled slides {len(ok)} (errors {len(allr) - len(ok)}); patients {ok['patient'].nunique()}; "
          f"median tiles per slide {ok['tiles_kept'].median():.0f}; slides with < 100 tiles: {(ok['tiles_kept'] < 100).sum()}")
    for c, g in ok.groupby("collection"):
        print(f"  {c}: {len(g)} slides, {g['tiles_kept'].sum():,} tiles, colour-fixed (YCbCr) slides {int(g['ycc_fixed'].sum())}")
