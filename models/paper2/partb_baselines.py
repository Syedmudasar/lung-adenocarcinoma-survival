"""
Part B, comparison with established deep survival models (plan written 4 Nov 2026, saved with its SHA-256 before any
training; added after the earlier Part B analyses were known and therefore reported as a separate benchmark).

Question: do established slide-only and slide + genomics survival models, trained and TUNED in the development cohort,
add to stage and to the validated RNA score in the external cohort?

Methods (re-implemented in PyTorch on the same frozen tile features, same patients, same folds):
  abmil     gated-attention MIL (Ilse et al. 2018)                                       slides only
  transmil  transformer MIL with a class token, 2 self-attention layers (Shao et al. 2021); the PPEG
            positional module is omitted because tile coordinates were not kept                         slides only
  snn       self-normalising network on Hallmark genes (Klambauer et al. 2017), the genomic arm of the
            multimodal models                                                                           genes only
  porpoise  gated ABMIL slide embedding + SNN gene embedding, gated Kronecker fusion (Pathomic Fusion /
            PORPOISE, Chen et al. 2022)                                                         slides + genes
  mcat      genomic-guided co-attention: 50 Hallmark pathway tokens query the tiles, transformer and
            attention pooling per modality, concatenation (MCAT, Chen et al. 2021)              slides + genes
  survpath  pathway tokens + tile tokens in one attention layer; pathways attend to pathways and tiles,
            tiles attend to pathways only (SurvPath, Jaume et al. 2024)                         slides + genes
Genomic input: the 50 MSigDB Hallmark gene sets (genes measured in both TCGA and CPTAC), log2 TPM standardised with
  training-patient statistics (development) or within the cohort (external test), as everywhere in Part B.
Loss: discrete-time negative log-likelihood with 4 time bins at quartiles of training event times, as in the original
  implementations; risk = -sum of predicted survival over the bins. At most 512 random tiles per patient per training
  step; at inference at most 4096 tiles per patient (fixed random subset, needed for the self-attention models).
Tuning (inside the development cohort only): for every outer training set, a 3-fold inner cross-validation over
  4 configurations (learning rate 5e-5 or 2e-4 x weight decay 1e-5 or 1e-3; AdamW, dropout 0.25, batch 16) and
  up to 30 epochs; the configuration and epoch with the best mean inner-validation Harrell's C are chosen (early
  stopping), and the inner-validation predictions at that choice are the cross-fitted scores of the training
  patients. The final model is retrained on the whole outer training set with that choice.
Design: development cohort TCGA-LUAD, outer 5 folds x 3 seeds (100-102; the first three fold splits of the other
  Part B analyses). Then the tuning is repeated once on the whole development cohort, a 5-seed ensemble is trained, Cox
  coefficients are fitted on cross-fitted scores, everything is frozen with SHA-256, and CPTAC-LUAD is opened once.
Cox models (clinical = age, sex, stage II/III/IV): A clinical | B + RNA score | X + baseline score |
  Y + RNA score + baseline score.
Comparisons: X - A (does the method add to stage), X - B (does it match the validated RNA model), Y - B (does it add
  to the RNA model; primary). Decision rule as in Part B: supported if the development 95% CI of Y - B is above 0 and
  the test difference is above 0.
Usage (from HCAF_Project, GPU job):  python models/paper2/partb_baselines.py develop phikon transmil
                                     python models/paper2/partb_baselines.py test phikon transmil
"""
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "develop"
ENC = sys.argv[2] if len(sys.argv) > 2 else "phikon"
METHOD = (sys.argv[3] if len(sys.argv) > 3 else "abmil").lower()
METHODS = ("abmil", "transmil", "snn", "porpoise", "mcat", "survpath")
assert METHOD in METHODS, f"method must be one of {METHODS}"
USES_SLIDES = METHOD != "snn"
USES_GENES = METHOD in ("snn", "porpoise", "mcat", "survpath")
sys.argv = [sys.argv[0], "develop", ENC]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402  (shared Cox code; reads DIRECTION)
import torch                                                          # noqa: E402
import torch.nn as nn                                                 # noqa: E402
import torch.nn.functional as Fn                                      # noqa: E402

SMOKE = os.environ.get("BASE_SMOKE") == "1"                           # local code test only
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUTB = p.OUT / "baselines"
OUTB.mkdir(parents=True, exist_ok=True)
TAG = f"{METHOD}_{ENC}" + ("_rev" if p.REV else "")
FZ_PT, FZ_JS, SHA = OUTB / f"frozen_{TAG}.pt", OUTB / f"frozen_{TAG}.json", OUTB / f"frozen_{TAG}.sha256"
DEVJ, TESTJ = OUTB / f"development_{TAG}.json", OUTB / f"test_{TAG}.json"
SEEDS = [100] if SMOKE else [100, 101, 102]
ENS = [100] if SMOKE else [100, 101, 102, 103, 104]
GRID = [dict(lr=5e-5, wd=1e-5), dict(lr=5e-5, wd=1e-3), dict(lr=2e-4, wd=1e-5), dict(lr=2e-4, wd=1e-3)]
if SMOKE:
    GRID = GRID[:2]
FIX = dict(hidden=256, dropout=0.25, batch=16, max_epochs=3 if SMOKE else 30, train_tiles=512, infer_tiles=4096, bins=4)
if SMOKE:
    FIX.update(train_tiles=128, infer_tiles=256)
MODELS = ("A", "B", "X", "Y")
COMPARE = (("A", "X", "X-A"), ("B", "X", "X-B"), ("B", "Y", "Y-B (primary)"), ("A", "B", "B-A"))
T0 = time.time()

PLAN = OUTB / "analysis_plan_baselines.json"
if not PLAN.exists():
    txt = __doc__.split("Usage")[0].strip()
    PLAN.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": txt,
                                "sha256": hashlib.sha256(txt.encode()).hexdigest()}, indent=2))


# ------------------------------------------------------------------ data
def hallmarks():
    gmts = sorted(glob.glob("data/genesets/h.all*.gmt"))
    if not gmts:
        sys.exit("STOP: no MSigDB Hallmark file found in data/genesets/ (h.all*.gmt).")
    sets = {}
    for line in open(gmts[-1]):
        f = line.rstrip("\n").split("\t")
        sets[f[0].replace("HALLMARK_", "")] = f[2:]
    cols = [set(pd.read_csv(f"data/rna_gdc/{n}_log2tpm.csv.gz", index_col=0, nrows=0).columns) for n in ("TCGA-LUAD", "CPTAC-LUAD")]
    both = cols[0] & cols[1]
    sets = {k: [g for g in v if g in both] for k, v in sets.items()}
    return {k: v for k, v in sets.items() if len(v) >= 5}


PATHWAYS = hallmarks()
PNAMES = list(PATHWAYS)
ALLGENES = sorted({g for v in PATHWAYS.values() for g in v})
PIDX = [np.array([ALLGENES.index(g) for g in PATHWAYS[k]]) for k in PNAMES]


def load(name, coll):
    c, _, rna, flow = p.cohort(name, coll)                           # same patients and order as every Part B analysis
    if SMOKE:                                                         # local code test only: a small subset
        c, rna = c.iloc[:120].reset_index(drop=True), rna.iloc[:120]
    B = []
    if USES_SLIDES:
        man = pd.read_csv("data/slides/manifest.csv")
        man = man[man["collection_id"] == coll]
        rng = np.random.default_rng(0)
        for pid in c["patient"]:
            arrs = []
            for u in man.loc[man["PatientID"] == pid, "SeriesInstanceUID"]:
                f = Path("data/features") / ENC / f"{u}.npy"
                if f.exists():
                    a = np.load(f)
                    if len(a):
                        arrs.append(a)
            a = np.concatenate(arrs)
            if len(a) > FIX["infer_tiles"]:
                a = a[np.sort(rng.choice(len(a), FIX["infer_tiles"], replace=False))]
            B.append(torch.from_numpy(a.astype(np.float16)))
    G = rna[ALLGENES].to_numpy(float) if USES_GENES else None
    return c, B, G, rna, flow


def gstd(G, tr, te):
    mu, sd = np.nanmean(G[tr], 0), np.nanstd(G[tr], 0)
    sd = np.where(sd > 0, sd, 1.0)
    return [np.nan_to_num((G[i] - mu) / sd).astype(np.float32) for i in (tr, te)]


# ------------------------------------------------------------------ networks
class Gated(nn.Module):
    def __init__(self, H, A=128, drop=0.25):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(H, A), nn.Tanh(), nn.Dropout(drop))
        self.b = nn.Sequential(nn.Linear(H, A), nn.Sigmoid(), nn.Dropout(drop))
        self.c = nn.Linear(A, 1)

    def forward(self, h, mask=None):                                  # h: (B, N, H)
        s = self.c(self.a(h) * self.b(h)).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask, -1e4)
        return (torch.softmax(s, 1).unsqueeze(-1) * h).sum(1)


def snn_block(i, o, drop):
    return nn.Sequential(nn.Linear(i, o), nn.SELU(), nn.AlphaDropout(drop))


class Net(nn.Module):
    def __init__(self, d, mu, sd, n_genes):
        super().__init__()
        H, dr, K = FIX["hidden"], FIX["dropout"], FIX["bins"]
        if USES_SLIDES:
            self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
            self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
            Hs = 512 if METHOD == "transmil" else H
            self.fc = nn.Sequential(nn.Linear(d, Hs), nn.ReLU(), nn.Dropout(dr))
        if METHOD == "abmil":
            self.pool, self.out = Gated(H, drop=dr), nn.Linear(H, K)
        elif METHOD == "transmil":
            self.cls = nn.Parameter(torch.zeros(1, 1, 512))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 512, dr, batch_first=True, norm_first=True), 2)
            self.norm, self.out = nn.LayerNorm(512), nn.Linear(512, K)
        elif METHOD == "snn":
            self.g = nn.Sequential(snn_block(n_genes, H, dr), snn_block(H, H, dr))
            self.out = nn.Linear(H, K)
        elif METHOD == "porpoise":
            self.pool = Gated(H, drop=dr)
            self.g = nn.Sequential(snn_block(n_genes, H, dr), snn_block(H, H, dr))
            self.gate_p, self.gate_g = nn.Linear(2 * H, 32), nn.Linear(2 * H, 32)
            self.red_p, self.red_g = nn.Linear(H, 32), nn.Linear(H, 32)
            self.post = nn.Sequential(nn.Dropout(dr), nn.Linear(33 * 33, H), nn.ReLU(), nn.Dropout(dr), nn.Linear(H, H), nn.ReLU())
            self.out = nn.Linear(H, K)
        elif METHOD in ("mcat", "survpath"):
            self.ptok = nn.ModuleList([nn.Sequential(snn_block(len(ix), H, dr), snn_block(H, H, dr)) for ix in PIDX])
            if METHOD == "mcat":
                self.coattn = nn.MultiheadAttention(H, 1, batch_first=True)
                self.tp = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 8, 512, dr, batch_first=True), 2)
                self.tg = nn.TransformerEncoder(nn.TransformerEncoderLayer(H, 8, 512, dr, batch_first=True), 2)
                self.pp, self.pg = Gated(H, drop=dr), Gated(H, drop=dr)
            else:
                self.attn = nn.MultiheadAttention(H, 1, batch_first=True)
                self.ln = nn.LayerNorm(H)
                self.ff = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Dropout(dr), nn.Linear(H, H))
            self.out = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(dr), nn.Linear(H, K))

    def tiles(self, x):
        return self.fc((x - self.mu) / self.sd)

    def forward(self, x=None, mask=None, g=None):
        if METHOD == "abmil":
            return self.out(self.pool(self.tiles(x), mask))
        if METHOD == "transmil":
            h = torch.cat([self.cls.expand(x.shape[0], -1, -1), self.tiles(x)], 1)
            m = torch.cat([torch.ones(x.shape[0], 1, dtype=torch.bool, device=x.device), mask], 1)
            return self.out(self.norm(self.enc(h, src_key_padding_mask=~m)[:, 0]))
        if METHOD == "snn":
            return self.out(self.g(g))
        if METHOD == "porpoise":
            hp, hg = self.pool(self.tiles(x), mask), self.g(g)
            cat = torch.cat([hp, hg], 1)
            zp = torch.sigmoid(self.gate_p(cat)) * torch.relu(self.red_p(hp))
            zg = torch.sigmoid(self.gate_g(cat)) * torch.relu(self.red_g(hg))
            one = torch.ones(zp.shape[0], 1, device=zp.device)
            k = torch.bmm(torch.cat([zp, one], 1).unsqueeze(2), torch.cat([zg, one], 1).unsqueeze(1)).flatten(1)
            return self.out(self.post(k))
        P = torch.stack([tok(g[:, torch.as_tensor(ix, device=g.device)]) for tok, ix in zip(self.ptok, PIDX)], 1)   # (B, 50, H)
        h = self.tiles(x)
        if METHOD == "mcat":
            hc, _ = self.coattn(P, h, h, key_padding_mask=~mask)       # pathway tokens query the tiles
            zp, zg = self.pp(self.tp(hc)), self.pg(self.tg(P))
            return self.out(torch.cat([zp, zg], 1))
        nP, nT = P.shape[1], h.shape[1]
        z = torch.cat([P, h], 1)
        am = torch.zeros(nP + nT, nP + nT, dtype=torch.bool, device=z.device)
        am[nP:, nP:] = True                                          # tiles do not attend to tiles
        am[nP:, nP:].fill_diagonal_(False)                           # (each tile keeps itself, avoiding empty rows)
        kpm = torch.cat([torch.zeros(z.shape[0], nP, dtype=torch.bool, device=z.device), ~mask], 1)
        a, _ = self.attn(z, z, z, attn_mask=am, key_padding_mask=kpm)
        z = self.ln(z + a)
        z = z + self.ff(z)
        tmask = mask.unsqueeze(-1).float()
        zt = (z[:, nP:] * tmask).sum(1) / tmask.sum(1).clamp_min(1)
        return self.out(torch.cat([z[:, :nP].mean(1), zt], 1))


# ------------------------------------------------------------------ survival loss and risk
def bin_edges(t, e):
    q = np.quantile(t[e == 1], [0.25, 0.5, 0.75]) if e.sum() >= 4 else np.quantile(t, [0.25, 0.5, 0.75])
    return np.concatenate([[-np.inf], q, [np.inf]])


def nll(logits, y, c):
    h = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
    S = torch.cumprod(1 - h, 1)
    Sp = torch.cat([torch.ones_like(S[:, :1]), S], 1)
    y = y.unsqueeze(1)
    unc = -(1 - c) * (torch.log(Sp.gather(1, y)).squeeze(1) + torch.log(h.gather(1, y)).squeeze(1))
    cen = -c * torch.log(Sp.gather(1, y + 1)).squeeze(1)
    return (unc + cen).mean()


def risk_from(logits):
    return -torch.cumprod(1 - torch.sigmoid(logits), 1).sum(1)


def batch(B, idx, rng):
    n = [min(len(B[i]), FIX["train_tiles"]) if rng is not None else len(B[i]) for i in idx]
    X = torch.zeros(len(idx), max(n), B[idx[0]].shape[1], dtype=torch.float16)
    M = torch.zeros(len(idx), max(n), dtype=torch.bool)
    for k, i in enumerate(idx):
        b = B[i]
        if rng is not None and len(b) > n[k]:
            b = b[torch.from_numpy(rng.choice(len(b), n[k], replace=False))]
        X[k, :n[k]], M[k, :n[k]] = b, True
    return X.to(DEV).float(), M.to(DEV)


@torch.no_grad()
def predict(m, B, Gz, idx):
    m.eval()
    out = []
    for k, i in enumerate(idx):                                       # one patient at a time, all kept tiles
        x, mk = batch(B, [i], None) if USES_SLIDES else (None, None)
        g = torch.as_tensor(Gz[k:k + 1], device=DEV) if USES_GENES else None
        out.append(float(risk_from(m(x, mk, g))[0]))
    return np.array(out)


def train(B, Gz, t, e, idx, cfg, seed, epochs, val=None):
    """Train on patients idx (Gz rows aligned with idx). If val=(vidx, Gz_val), return the validation C and
    predictions after every epoch; otherwise return the trained model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if USES_SLIDES:
        samp = torch.cat([B[i][torch.from_numpy(rng.choice(len(B[i]), min(len(B[i]), 64), replace=False))] for i in idx]).float()
        mu, sd = samp.mean(0), samp.std(0).clamp_min(1e-3)
        d = B[idx[0]].shape[1]
    else:
        mu = sd = None
        d = 0
    m = Net(d, mu, sd, len(ALLGENES)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    edges = bin_edges(t[idx], e[idx])
    Y = torch.as_tensor(np.digitize(t[idx], edges[1:-1]), dtype=torch.long)
    Cc = torch.as_tensor(1 - e[idx], dtype=torch.float32)
    GG = torch.as_tensor(Gz) if USES_GENES else None
    curve, preds = [], []
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(idx))
        for k in range(0, len(perm), FIX["batch"]):
            j = perm[k:k + FIX["batch"]]
            if len(j) < 2:
                continue
            x, mk = batch(B, [idx[q] for q in j], rng) if USES_SLIDES else (None, None)
            g = GG[j].to(DEV) if USES_GENES else None
            loss = nll(m(x, mk, g), Y[j].to(DEV), Cc[j].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            vidx, Gv = val
            r = predict(m, B, Gv, vidx)
            preds.append(r)
            curve.append(p.harrell(t[vidx], e[vidx], r))
    return (np.array(curve), np.array(preds)) if val is not None else m.eval()


def strat_folds(e, k, seed):
    rng = np.random.default_rng(seed)
    f = np.zeros(len(e), int)
    for v in (0, 1):
        j = np.where(e == v)[0]
        f[rng.permutation(j)] = np.arange(len(j)) % k
    return f


def tune(B, G, t, e, idx, seed):
    """3-fold inner CV over GRID x epochs within idx. Returns chosen (config index, epochs), the cross-fitted
    (inner-validation) scores of idx at that choice, and the mean inner C."""
    f = strat_folds(e[idx], 3, seed + 17)
    C = np.zeros((len(GRID), 3, FIX["max_epochs"]))
    P = np.zeros((len(GRID), FIX["max_epochs"], len(idx)))
    for gi, cfg in enumerate(GRID):
        for k in range(3):
            tr, va = idx[f != k], idx[f == k]
            Gtr, Gva = gstd(G, tr, va) if USES_GENES else (None, None)
            curve, preds = train(B, Gtr, t, e, tr, cfg, seed * 7 + gi * 3 + k, FIX["max_epochs"], val=(va, Gva))
            C[gi, k] = curve
            P[gi][:, f == k] = preds
    mean = C.mean(1)
    gi, ep = np.unravel_index(np.argmax(mean), mean.shape)
    return int(gi), int(ep) + 1, p.zs(P[gi, ep])[0], float(mean[gi, ep])


def design(C, R, S, mod):
    return {"A": C, "B": np.column_stack([C, R]), "X": np.column_stack([C, S]), "Y": np.column_stack([C, R, S])}[mod]


# ------------------------------------------------------------------ develop
def develop():
    name, coll = p.DEVC
    c, B, G, rna, flow = load(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _ = p.rna_score(rna)
    C, age_mu, age_sd = p.clin(c)
    plan = json.load(open(PLAN))
    print(f"Baseline {METHOD} ({ENC}) on {DEV} | development {name}: {len(t)} patients, {int(e.sum())} deaths | "
          f"{len(PNAMES)} Hallmark pathways, {len(ALLGENES)} genes | grid {GRID} | fixed {FIX}\n"
          f"plan sha256 {plan['sha256'][:16]}... written {plan['written']}", flush=True)
    oof = {m: np.zeros((len(SEEDS), len(t))) for m in MODELS}
    chosen = []
    for si, seed in enumerate(SEEDS):
        folds = strat_folds(e, 5, seed)
        for f in range(5):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            sd = seed * 10 + f
            gi, ep, S_tr, cin = tune(B, G, t, e, tr, sd)
            Gtr, Gte = gstd(G, tr, te) if USES_GENES else (None, None)
            m = train(B, Gtr, t, e, tr, GRID[gi], sd, ep)
            raw_tr, raw_te = predict(m, B, Gtr, tr), predict(m, B, Gte, te)
            S_te = p.zs(raw_te, raw_tr.mean(), raw_tr.std())[0]
            chosen.append({"seed": seed, "fold": f, "config": GRID[gi], "epochs": ep, "inner_C": cin})
            for mod in MODELS:
                Xtr = design(C[tr], R[tr], S_tr, mod)
                b = p.fit_cox(Xtr, t[tr], e[tr], p.pen(Xtr))
                oof[mod][si, te] = design(C[te], R[te], S_te, mod) @ b
        cs = {mod: p.harrell(t, e, oof[mod][si]) for mod in MODELS}
        print(f"  seed {seed}: C  A {cs['A']:.3f}  B {cs['B']:.3f}  X {cs['X']:.3f}  Y {cs['Y']:.3f} | X-A {cs['X'] - cs['A']:+.3f}  "
              f"Y-B {cs['Y'] - cs['B']:+.3f} | chosen {[(c_['config']['lr'], c_['config']['wd'], c_['epochs']) for c_ in chosen[-5:]]}"
              f"  ({time.time() - T0:.0f}s)", flush=True)
    per_seed = {mod: [p.harrell(t, e, oof[mod][i]) for i in range(len(SEEDS))] for mod in MODELS}
    avg = {mod: np.mean([p.zs(oof[mod][i])[0] for i in range(len(SEEDS))], axis=0) for mod in MODELS}
    res = {"method": METHOD, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "development": name, "fixed": FIX,
           "grid": GRID, "n": int(len(t)), "deaths": int(e.sum()), "plan_sha256": plan["sha256"], "flow": flow, "chosen": chosen,
           "C_mean": {m: float(np.mean(v)) for m, v in per_seed.items()}, "C_seed_avg": {m: p.harrell(t, e, avg[m]) for m in MODELS}}
    print(f"\n=== {name}, {METHOD} ({ENC}), tuned in nested cross-validation (5 folds x {len(SEEDS)} seeds) ===")
    for m in MODELS:
        print(f"  Model {m}: Harrell C {res['C_mean'][m]:.4f} | seed-averaged {res['C_seed_avg'][m]:.4f}")
    for a, b, lab in COMPARE:
        d = [per_seed[b][i] - per_seed[a][i] for i in range(len(SEEDS))]
        res[lab] = {"mean": float(np.mean(d)), "seeds_positive": int(np.sum(np.array(d) > 0)),
                    "seed_avg": res["C_seed_avg"][b] - res["C_seed_avg"][a], "ci95": p.boot_diff(t, e, avg[a], avg[b])}
        v = res[lab]
        print(f"  {lab:14s} mean {v['mean']:+.4f}, positive in {v['seeds_positive']}/{len(SEEDS)} seeds | seed-averaged "
              f"{v['seed_avg']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)

    # ----- tune on the whole development cohort, train the ensemble, freeze
    allidx = np.arange(len(t))
    gi, ep, S_cf, cin = tune(B, G, t, e, allidx, 3000)
    finals = [{"seed": s, "config": GRID[gi], "epochs": ep, "inner_C": cin} for s in ENS]
    Gall = gstd(G, allidx, allidx)[0] if USES_GENES else None
    nets = [train(B, Gall, t, e, allidx, f_["config"], 4000 + f_["seed"], f_["epochs"]) for f_ in finals]
    raw = np.mean([p.zs(predict(m, B, Gall, allidx))[0] for m in nets], axis=0)
    coefs = {m: p.fit_cox(design(C, R, S_cf, m), t, e, p.pen(design(C, R, S_cf, m))).tolist() for m in MODELS}
    meta = {"d": B[0].shape[1] if USES_SLIDES else 0, "n_genes": len(ALLGENES)}
    torch.save({"nets": [m.state_dict() for m in nets], **meta}, FZ_PT)
    FZ_JS.write_text(json.dumps({"method": METHOD, "encoder": ENC, "fixed": FIX, "final_choices": finals, "age_mu": float(age_mu),
                                 "age_sd": float(age_sd), "cox_coef": coefs, "plan_sha256": plan["sha256"], "genes": ALLGENES,
                                 "pathways": PATHWAYS, "r_ensemble_vs_crossfit": float(np.corrcoef(raw, S_cf)[0, 1]),
                                 "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
    digest = hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest()
    SHA.write_text(digest + "\n")
    res["final_choices"] = finals
    json.dump(res, open(DEVJ, "w"), indent=2, default=float)
    print(f"  final choices on all of {name}: {[(f_['config']['lr'], f_['config']['wd'], f_['epochs']) for f_ in finals]}")
    print(f"\nFROZEN: {FZ_PT.name} + {FZ_JS.name} | sha256 {digest[:16]}...  ({time.time() - T0:.0f}s)")
    print("Test-cohort outcomes were not read. Run the test mode next.")


# ------------------------------------------------------------------ test (once)
def test():
    if not (FZ_PT.exists() and FZ_JS.exists() and SHA.exists()):
        sys.exit("Frozen baseline not found: run 'develop' first.")
    if hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest() != SHA.read_text().strip():
        sys.exit("Checksum mismatch: the frozen model was changed after freezing. Stop.")
    if TESTJ.exists():
        sys.exit(f"{TESTJ.name} already exists: the test cohort is opened only once. Stop.")
    fz, pt = json.load(open(FZ_JS)), torch.load(FZ_PT, map_location=DEV)
    name, coll = p.TESTC
    c, B, G, rna, flow = load(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _ = p.rna_score(rna)
    C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
    allidx = np.arange(len(t))
    Gt = gstd(G, allidx, allidx)[0] if USES_GENES else None          # genes standardised within the test cohort
    scores = []
    for sd_ in pt["nets"]:
        d = pt["d"]
        m = Net(d, np.zeros(d) if d else None, np.ones(d) if d else None, pt["n_genes"]).to(DEV)
        m.load_state_dict(sd_)
        scores.append(p.zs(predict(m, B, Gt, allidx))[0])
    S = p.zs(np.mean(scores, axis=0))[0]
    lp = {mod: design(C, R, S, mod) @ np.array(fz["cox_coef"][mod]) for mod in MODELS}
    res = {"method": METHOD, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "test": name, "flow": flow,
           "n": int(len(t)), "deaths": int(e.sum()), "C": {mod: p.harrell(t, e, lp[mod]) for mod in MODELS},
           "C_score_alone": p.harrell(t, e, S), "r_score_RNA": float(np.corrcoef(S, R)[0, 1])}
    print(f"Baseline {METHOD} ({ENC}) | {name} {len(t)} patients, {int(e.sum())} deaths\n\n=== {name}, frozen model applied once ===")
    for mod in MODELS:
        print(f"  Model {mod}: Harrell C {res['C'][mod]:.4f}")
    print(f"  score alone: C {res['C_score_alone']:.4f} | r(score, RNA score) {res['r_score_RNA']:.3f}")
    for a, b, lab in COMPARE:
        res[lab] = {"diff": res["C"][b] - res["C"][a], "ci95": p.boot_diff(t, e, lp[a], lp[b])}
        print(f"  {lab:14s} {res[lab]['diff']:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    from lifelines import CoxPHFitter
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "lp": lp["B"], "s": S}), "T", "E")
    res["HR_per_SD_clinical_RNA_adjusted"] = {"HR": float(np.exp(cph.params_["s"])),
                                              "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["s"])]}
    v = res["HR_per_SD_clinical_RNA_adjusted"]
    print(f"  score HR per SD adjusted for clinical + RNA: {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    dev = json.load(open(DEVJ))
    lo, tp = dev["Y-B (primary)"]["ci95"][0], res["Y-B (primary)"]["diff"]
    res["decision"] = (f"SUPPORTED: {METHOD} adds to the RNA-based model" if lo > 0 and tp > 0 else
                       "SUGGESTED, NOT CONFIRMED: development positive, test not" if lo > 0 else
                       "NOT SUPPORTED: development interval includes zero")
    print(f"\n=== DECISION (Y vs B, Part B rule) ===\n  {res['decision']}")
    json.dump(res, open(TESTJ, "w"), indent=2, default=float)
    print(f"saved {TESTJ}")


if __name__ == "__main__":
    {"develop": develop, "test": test}[MODE]()
