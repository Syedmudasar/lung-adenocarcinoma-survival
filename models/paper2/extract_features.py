"""
Paper 2, step B: tile features with a pathology foundation model (GPU).

Models (pre-specified; UNI2-h is the primary model, Phikon the open fallback used to test the pipeline):
  uni2h   MahmoodLab/UNI2-h  (timm ViT-H/14, 1,536 features; gated: needs approved Hugging Face access + token)
  phikon  owkin/phikon       (transformers ViT-B/16, CLS token, 768 features; no access request)
  hoptimus0 bioptimus/H-optimus-0 (timm ViT-g/14, 1,536 features; accept terms on Hugging Face; own normalisation)
  virchow2  paige-ai/Virchow2     (timm ViT-H/14, class + mean patch token = 2,560 features; gated)
  midnight  kaiko-ai/midnight     (Midnight-12k, DINOv2 ViT-g/14, class + mean patch token = 3,072 features; MIT, open;
                                   normalisation mean 0.5 / std 0.5 as in the model card)
Optional tile budget: MAXT=500 uses a fixed random subset of at most 500 tiles per slide (output folder <model>_t500).
Each tile: read at level 0 from the slide at the coordinates of data/tiles/<series>.csv (224 px at 0.5 um/px),
converted from YCbCr to RGB when the tile file's 'ycc' flag is set,
resized to 224 x 224, ImageNet normalisation; inference in bfloat16.
Output: data/features/<model>/<SeriesInstanceUID>.npy  (n_tiles x d, float16, same row order as the tile file)

Two modes:
  1) on the LOGIN node (internet), once per model:   python extract_features.py download <model>
     (uni2h needs:  export HF_TOKEN=<your token>  first)
  2) in the GPU job (no internet):                   python extract_features.py run <model> [shard] [n_shards]
     Slides are split into n_shards groups so several GPU jobs can run side by side; finished slides are skipped.
"""
import os
import sys
import time
from pathlib import Path

HF_HOME = Path("models/hf_cache").resolve()
os.environ.setdefault("HF_HOME", str(HF_HOME))
REPO = {"uni2h": "MahmoodLab/UNI2-h", "phikon": "owkin/phikon", "hoptimus0": "bioptimus/H-optimus-0",
        "virchow2": "paige-ai/Virchow2", "midnight": "kaiko-ai/midnight"}

if len(sys.argv) >= 3 and sys.argv[1] == "download":
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO[sys.argv[2]], token=os.environ.get("HF_TOKEN") or None)
    print(f"downloaded {REPO[sys.argv[2]]} to {p}")
    sys.exit(0)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import openslide
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MODEL = sys.argv[2] if len(sys.argv) > 2 else "phikon"
SHARD = int(sys.argv[3]) if len(sys.argv) > 3 else 0
NSHARD = int(sys.argv[4]) if len(sys.argv) > 4 else 1
TILES, SLIDES = Path("data/tiles"), Path("data/slides")
MAXT = int(os.environ.get("MAXT", "0"))                     # optional tile budget per slide (random, fixed seed)
OUT = Path("data/features") / (MODEL if not MAXT else f"{MODEL}_t{MAXT}")
OUT.mkdir(parents=True, exist_ok=True)
NORM = {"hoptimus0": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)),   # from the model cards
        "midnight": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}
_m, _s = NORM.get(MODEL, ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))               # ImageNet otherwise
MEAN, STD = torch.tensor(_m).view(3, 1, 1), torch.tensor(_s).view(3, 1, 1)
BATCH = 64 if MODEL in ("hoptimus0", "uni2h", "virchow2", "midnight") else 128
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name):
    if name == "uni2h":
        import timm
        kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                  mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                  act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
        return m, (lambda x: m(x)), 1536
    if name == "hoptimus0":
        import timm
        m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
        return m, (lambda x: m(x)), 1536
    if name == "midnight":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("kaiko-ai/midnight")

        def emb(x):
            tok = m(pixel_values=x).last_hidden_state                      # B x (1 + 256) x 1536
            return torch.cat([tok[:, 0], tok[:, 1:].mean(1)], dim=-1)     # class token + mean patch token = 3,072
        return m, emb, 3072
    if name == "virchow2":
        import timm
        m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU)

        def emb(x):
            tok = m.forward_features(x)                                   # B x 261 x 1280; tokens 1-4 are registers
            return torch.cat([tok[:, 0], tok[:, 5:].mean(1)], dim=-1)     # class token + mean patch token = 2,560
        return m, emb, 2560
    if name == "phikon":
        from transformers import ViTModel
        m = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False)
        return m, (lambda x: m(pixel_values=x).last_hidden_state[:, 0, :]), 768
    if name == "test":                       # tiny random network: checks the data path only, never for analysis
        m = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(8), torch.nn.Flatten(), torch.nn.Linear(192, 16))
        return m, (lambda x: m(x)), 16
    raise KeyError(name)


class Tiles(Dataset):
    def __init__(self, slide_file, coords, ycc=False):
        self.f, self.c, self.s, self.ycc = str(slide_file), coords, None, ycc

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        if self.s is None:                   # one slide handle per worker process
            self.s = openslide.OpenSlide(self.f)
        x, y, z = (int(v) for v in self.c[i])
        im = self.s.read_region((x, y), 0, (z, z)).convert("RGB")
        if self.ycc:                         # slide decoded as YCbCr (flag from tiling): convert to true RGB
            im = Image.fromarray(np.asarray(im), mode="YCbCr").convert("RGB")
        if z != 224:
            im = im.resize((224, 224), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
        return (t - MEAN) / STD


def slide_file(series_dir):
    dcm = sorted(Path(series_dir).glob("*.dcm"), key=lambda p: p.stat().st_size)
    return dcm[-1]


if __name__ == "__main__":
    man = pd.read_csv(SLIDES / "manifest.csv").sort_values("SeriesInstanceUID").reset_index(drop=True)
    man = man.iloc[SHARD::NSHARD]
    todo = [r for r in man.itertuples() if (TILES / f"{r.SeriesInstanceUID}.csv").exists()
            and not (OUT / f"{r.SeriesInstanceUID}.npy").exists()]
    print(f"output {OUT} | tile budget {MAXT or 'all'} | normalisation mean {_m}")
    print(f"model {MODEL} on {DEV} | shard {SHARD}/{NSHARD}: {len(man)} slides, {len(todo)} tiled and not yet done", flush=True)
    model, embed, d = load_model(MODEL)
    model = model.to(DEV).eval()
    nw = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    t0, n_tiles = time.time(), 0
    for k, r in enumerate(todo, 1):
        tf = pd.read_csv(TILES / f"{r.SeriesInstanceUID}.csv")
        coords = tf[["x0", "y0", "size0"]].to_numpy()
        ycc = bool(tf["ycc"].iloc[0]) if "ycc" in tf and len(tf) else False
        if MAXT and len(coords) > MAXT:                               # fixed random subset, seeded by the slide id
            import hashlib
            seed = int(hashlib.md5(r.SeriesInstanceUID.encode()).hexdigest()[:8], 16) + 1
            idx = np.sort(np.random.default_rng(seed).choice(len(coords), MAXT, replace=False))
            np.save(OUT / f"{r.SeriesInstanceUID}.idx.npy", idx)
            coords = coords[idx]
        if len(coords) == 0:
            np.save(OUT / f"{r.SeriesInstanceUID}.npy", np.zeros((0, d), np.float16))
            continue
        dl = DataLoader(Tiles(slide_file(SLIDES / r.collection_id / r.PatientID / r.SeriesInstanceUID), coords, ycc),
                        batch_size=BATCH, num_workers=nw, pin_memory=(DEV == "cuda"), persistent_workers=False)
        feats = []
        with torch.inference_mode(), torch.autocast(device_type="cuda" if DEV == "cuda" else "cpu", dtype=torch.bfloat16,
                                                    enabled=(DEV == "cuda")):
            for xb in dl:
                feats.append(embed(xb.to(DEV, non_blocking=True)).float().cpu().numpy())
        F = np.concatenate(feats).astype(np.float16)
        tmp = OUT / f"{r.SeriesInstanceUID}.tmp.npy"
        np.save(tmp, F)
        tmp.rename(OUT / f"{r.SeriesInstanceUID}.npy")          # written atomically: a killed job leaves no half file
        n_tiles += len(F)
        el = time.time() - t0
        print(f"  [{k}/{len(todo)}] {r.collection_id} {r.PatientID}: {F.shape} | {n_tiles / el:.0f} tiles/s | "
              f"{el / 60:.1f} min", flush=True)
    print(f"done: {n_tiles} tiles in {(time.time() - t0) / 60:.1f} min")
