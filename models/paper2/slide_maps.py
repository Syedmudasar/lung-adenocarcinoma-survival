"""
Slide-level visualisation of the H&E-predicted proliferation score (descriptive only: nothing is refitted for
evaluation, no model is re-selected, and no example is chosen by how good its map looks).

Model. The Part B H&E-predicted module regression (tile features averaged per patient -> standardised -> PCA 64 ->
ridge; the model behind Figure 5 / Part C of final_checks.py) is fitted on all TCGA-LUAD patients (Phikon, all tiles)
for the measured proliferation module and for the measured RNA risk score, and applied to CPTAC-LUAD with CPTAC's own
standardisation, exactly as in the frozen external test. Because every step is linear, the same model applied to a
single tile gives a tile score, and the mean tile score over all of a patient's tiles equals that patient's
slide-predicted score exactly (checked and reported).
Examples (rule fixed here, before any image is made): the CPTAC-LUAD patients whose measured RNA risk score is nearest
the 90th and the 10th percentile; for each, the slide with the most tiles. One colour scale for both (2nd-98th
percentile of all CPTAC tile scores).
Tile gallery: the 8 CPTAC patients with the highest and the 8 with the lowest slide-predicted proliferation; for each,
the single tile with the highest (respectively lowest) tile score, shown at 224 px (0.5 um/px).
Outputs: outputs/slide_maps/fig_slide_maps.{png,pdf}, fig_tile_gallery.{png,pdf}, slide_maps.json
Usage (from HCAF_Project, CPU):  python models/paper2/slide_maps.py
"""
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
OUT = Path("outputs/slide_maps")
OUT.mkdir(parents=True, exist_ok=True)
PLAN = OUT / "analysis_plan_slide_maps.json"
if not PLAN.exists():
    txt = __doc__.split("Outputs:")[0].strip()
    PLAN.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": txt,
                                "sha256": hashlib.sha256(txt.encode()).hexdigest()}, indent=2))
print(f"plan sha256 {json.load(open(PLAN))['sha256'][:16]}...", flush=True)

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "rank1"))
sys.path.insert(0, str(HERE.parent))
sys.argv = [sys.argv[0], "develop", "phikon"]
import partb_models as p                                   # noqa: E402
import tile_slides as ts                                   # noqa: E402

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
from matplotlib.colors import Normalize                    # noqa: E402
from PIL import Image                                      # noqa: E402

p.ENC = "phikon"
FEAT = Path("data/features") / p.ENC
TILES, SLIDES = Path("data/tiles"), Path("data/slides")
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
pat_pro = p.reg_apply(m_pro, Fc, within=True)               # patient-level slide-predicted proliferation (CPTAC)
mu_c, sd_c = np.nanmean(Fc, axis=0), np.nanstd(Fc, axis=0)
sd_c = np.where(sd_c > 0, sd_c, 1.0)


def tile_score(m, T):
    Z = np.nan_to_num((T - mu_c) / sd_c)
    return ((Z @ m["V"].T - m["pm"]) / m["psd"]) @ m["w"] + m["ym"]


man = pd.read_csv(SLIDES / "manifest.csv")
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
        s = tile_score(m_pro, T)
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
print(f"CPTAC: {len(cc)} patients, {len(allv)} tiles | max |mean tile score - patient score| = {check:.2e} | "
      f"r(slide-predicted, measured proliferation) = {np.corrcoef(pat_pro, Yc[:, PRO])[0, 1]:.2f}", flush=True)


def pick(q):
    r = Yc[:, RISK]
    i = int(np.argmin(np.abs(r - np.percentile(r, q))))
    pid = cc["patient"].iloc[i]
    uid = max((u for u in slides if slides[u]["patient"] == pid), key=lambda u: slides[u]["n"])
    return i, pid, uid


def read_tile(uid, row):
    pid = slides[uid]["patient"]
    tf = pd.read_csv(TILES / f"{uid}.csv")
    x, y, z = (int(v) for v in tf.loc[row, ["x0", "y0", "size0"]])
    s = ts.open_series(SLIDES / "cptac_luad" / pid / uid)
    im = s.read_region((x, y), 0, (z, z)).convert("RGB")
    if int(tf.loc[row, "ycc"]):
        im = Image.fromarray(np.asarray(im), mode="YCbCr").convert("RGB")
    return im.resize((224, 224), Image.BILINEAR)


CMAP = plt.get_cmap("RdYlBu_r")
norm = Normalize(lo, hi)
fig = plt.figure(figsize=(13.5, 8.4))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.045], wspace=0.08, hspace=0.25)
axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])
cax = fig.add_subplot(gs[:, 3])
info = {}
for row, (q, lab) in enumerate(((90, "High measured RNA risk (90th percentile)"), (10, "Low measured RNA risk (10th percentile)"))):
    i, pid, uid = pick(q)
    s = ts.open_series(SLIDES / "cptac_luad" / pid / uid)
    mask, thumb, ds, ycc = ts.tissue_mask(s, max_side=1600)
    th = np.asarray(thumb)
    tf = pd.read_csv(TILES / f"{uid}.csv")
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
    pad = 20
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad, H)
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad, W)
    crop = lambda a: a[r0:r1, c0:c1]                     # noqa: E731
    gray = np.repeat(np.asarray(Image.fromarray(th).convert("L"))[..., None], 3, axis=2)
    a1 = crop(th)
    a2 = crop(th).astype(float) / 255
    a2[crop(tiles)] = 0.55 * a2[crop(tiles)] + 0.45 * np.array([0.35, 0.80, 0.35])
    a3 = crop(gray).astype(float) / 255 * 0.55 + 0.45
    hv = crop(heat)
    col = CMAP(norm(np.nan_to_num(hv, nan=lo)))[..., :3]
    ok = ~np.isnan(hv)
    a3[ok] = 0.25 * a3[ok] + 0.75 * col[ok]
    for k, (img, ttl) in enumerate(((a1, "H&E whole-slide image"), (a2, f"Tiles analysed (n = {len(sc):,})"),
                                    (a3, "Tile-level slide-predicted proliferation"))):
        ax = axes[row, k]
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(ttl, fontsize=10)
        ax.set_anchor("N")
        ax.text(0.0, 1.09, "ABCDEF"[row * 3 + k], transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="right")
    meas, pred = float(Yc[i, PRO]), float(pat_pro[i])
    axes[row, 0].set_ylabel(f"{lab}\nmeasured proliferation {meas:+.2f} SD\nslide-predicted {pred:+.2f} SD", fontsize=9.5)
    info[f"p{q}"] = {"patient": pid, "slide": uid, "n_tiles": int(len(sc)), "measured_risk": float(Yc[i, RISK]),
                     "measured_proliferation": meas, "slide_predicted_proliferation": pred}
pos = cax.get_position()
cax.set_position([pos.x0, pos.y0 + pos.height * 0.2, pos.width, pos.height * 0.6])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
cb.set_label("Tile-level slide-predicted proliferation")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_slide_maps.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

order = np.argsort(pat_pro)
hi_p, lo_p = [cc["patient"].iloc[i] for i in order[::-1][:8]], [cc["patient"].iloc[i] for i in order[:8]]
fig, axes = plt.subplots(2, 8, figsize=(16, 5.2), gridspec_kw={"hspace": 0.45, "wspace": 0.06})
gal = {"high": [], "low": []}
for row, (group, key, lab) in enumerate(((hi_p, "best", "Highest slide-predicted proliferation"),
                                         (lo_p, "worst", "Lowest slide-predicted proliferation"))):
    for k, pid in enumerate(group):
        v, (uid, j) = per_pat[pid][key]
        ax = axes[row, k]
        ax.imshow(read_tile(uid, j))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"tile score {v:+.1f}", fontsize=8.5)
        gal["high" if row == 0 else "low"].append({"patient": pid, "tile_score": v})
    axes[row, 0].text(-0.30, 1.12, "AB"[row], transform=axes[row, 0].transAxes, fontsize=17, fontweight="bold")
    axes[row, 0].set_ylabel(lab.replace(" slide", "\nslide"), fontsize=9)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_tile_gallery.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

res = {"n_patients": int(len(cc)), "n_tiles": int(len(allv)), "colour_range_p2_p98": [float(lo), float(hi)],
       "max_abs_diff_tile_mean_vs_patient_score": check,
       "r_slide_predicted_vs_measured_proliferation_cptac": float(np.corrcoef(pat_pro, Yc[:, PRO])[0, 1]),
       "examples": info, "gallery": gal}
json.dump(res, open(OUT / "slide_maps.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "gallery"}, indent=2))
print(f"saved {OUT}/fig_slide_maps.png and fig_tile_gallery.png")
