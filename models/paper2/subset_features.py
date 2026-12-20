"""Make <encoder>_t<N> features from existing full features, using exactly the same fixed random tile subset that
extract_features.py uses with MAXT=N (seed = md5(SeriesInstanceUID) + 1). No GPU needed.
Usage: python models/paper2/subset_features.py phikon 500"""
import hashlib
import sys
from pathlib import Path

import numpy as np

enc, n = sys.argv[1], int(sys.argv[2])
src, dst = Path("data/features") / enc, Path("data/features") / f"{enc}_t{n}"
dst.mkdir(parents=True, exist_ok=True)
k = 0
for f in sorted(src.glob("*.npy")):
    if f.name.endswith(".idx.npy") or f.name.endswith(".tmp.npy"):
        continue
    uid = f.stem
    F = np.load(f)
    if len(F) > n:
        seed = int(hashlib.md5(uid.encode()).hexdigest()[:8], 16) + 1
        idx = np.sort(np.random.default_rng(seed).choice(len(F), n, replace=False))
        np.save(dst / f"{uid}.idx.npy", idx)
        F = F[idx]
    np.save(dst / f"{uid}.npy", F)
    k += 1
print(f"{k} slides written to {dst} (at most {n} tiles each)")
