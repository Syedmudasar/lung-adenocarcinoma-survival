"""
Part B, pre-specified analysis (plan agreed 1 Nov 2026, saved with its SHA-256 before any training):
deep fusion of the DISTILLED slide representation with measured gene expression, inside one network.

Question: does combining the distilled slide representation with clinical information and RNA improve on the existing
RNA-based model (B = clinical + RNA score)?

Distilled slide representation: the outputs of the RNA-guided slide-only student of the distillation analysis
  (same network, same fixed settings, same teacher targets): its slide-predicted RNA score and four slide-predicted
  module scores, plus its risk output for S1. Head outputs are used rather than the internal embedding because they
  mean the same thing in every trained student (embeddings of separately trained networks are not aligned), which
  cross-fitting requires. Students are cross-fitted: every development patient's representation comes from a student
  that never saw that patient. RNA is never a student input.
Measured RNA: the expression of the member genes of the four Hallmark modules (genes present in both TCGA and CPTAC),
  standardised with training-patient statistics in development and within the cohort at the external test.
Network F (fusion): one token for the slide representation (Linear(k,256)+ELU) and one token per module built from
  its member genes (Linear(n_genes,256), ELU, dropout 0.25, Linear(256,256)); one transformer encoder layer
  (self-attention over the 5 tokens, 4 heads, feed-forward 256, dropout 0.25); mean of tokens -> Linear(256,256)+ReLU
  +dropout -> risk. Network G (ablation): the same without the slide token.
Fixed in advance (no tuning): AdamW lr 1e-4, weight decay 1e-4, 20 epochs, 32 patients per batch (Cox partial
  likelihood within the batch); student settings exactly as in the distillation analysis (loss weight 1.0).
Design: development cohort only, outer 5 folds x 5 seeds (100-104). In each outer fold, students give 3-fold
  out-of-fold representations for the training patients and a student trained on all training patients represents
  the held-out patients; fusion networks are trained on the training patients and give 3-fold out-of-fold scores for
  them, so the Cox models never see an in-sample score. Then everything is refitted on the whole development cohort
  with cross-fitted inputs, frozen with SHA-256, and the test cohort is opened once.
Models (Cox; clinical = age, sex, stage II/III/IV): A clinical | B + RNA score (existing RNA-based model) |
  F + fusion score | G + RNA-only network score | H + RNA score + fusion score.
Primary: F - B. SUPPORTED if the development 95% CI is above 0 and the test difference is above 0.
Secondary: H - B (fusion score on top of the RNA model); F - G (what the distilled slide representation adds inside
  the same network); F - A; G - B.
Runs: forward (TCGA -> CPTAC) with the S1 student (primary) and the S2 student, Phikon (primary) and Midnight;
  reverse (CPTAC -> TCGA) with S1, exploratory.
Usage (from HCAF_Project):  python models/paper2/partb_fusion.py develop phikon s1
                            python models/paper2/partb_fusion.py test phikon s1
"""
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
VAR = (sys.argv[3] if len(sys.argv) > 3 else "s1").lower()
assert VAR in ("s1", "s2"), "student variant must be s1 or s2"
sys.argv = [sys.argv[0], "develop", ENC]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402  (shared Cox code; reads DIRECTION)
import torch                                                          # noqa: E402
import torch.nn as nn                                                 # noqa: E402

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
OUTF = p.OUT / "fusion"
OUTF.mkdir(parents=True, exist_ok=True)
TAG = f"{ENC}_{VAR}" + ("_rev" if p.REV else "")
FZ_PT, FZ_JS, SHA = OUTF / f"frozen_fusion_{TAG}.pt", OUTF / f"frozen_fusion_{TAG}.json", OUTF / f"frozen_fusion_{TAG}.sha256"
DEVJ, TESTJ = OUTF / f"fusion_development_{TAG}.json", OUTF / f"fusion_test_{TAG}.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [100, 101, 102, 103, 104]
HPS = dict(hidden=256, att=128, dropout=0.25, lr=1e-4, wd=1e-4, epochs=20, batch=32, max_tiles=512, lam=1.0)   # student
HPF = dict(hidden=256, heads=4, ff=256, dropout=0.25, lr=1e-4, wd=1e-4, epochs=20, batch=32)                  # fusion
MODELS = ("A", "B", "F", "G", "H")
T0 = time.time()

PLAN = OUTF / "analysis_plan_fusion.json"
if not PLAN.exists():
    txt = __doc__.split("Usage")[0].strip()
    PLAN.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": txt,
                                "sha256": hashlib.sha256(txt.encode()).hexdigest()}, indent=2))


# ------------------------------------------------------------------ data
def module_genes():
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    cols = [set(pd.read_csv(f"data/rna_gdc/{n}_log2tpm.csv.gz", index_col=0, nrows=0).columns) for n in ("TCGA-LUAD", "CPTAC-LUAD")]
    both = cols[0] & cols[1]
    return {m: [g for g in gs if g in both] for m, gs in mods.items()}


GENES = module_genes()
ORDER = list(GENES)


def teacher(rna):
    """RNA score and four module scores, exactly as in the distillation analysis (frozen Part A pooled model)."""
    fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    names = fin["P3"]["features"][4:]
    coef = np.array(fin["P3"]["coef"][4:])
    common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
    base = rna[common].mean(axis=1)
    M = np.column_stack([rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base for m in names])
    Mz = p.zs(M)[0]
    R = p.zs(Mz @ coef)[0]
    assert np.allclose(R, p.rna_score(rna)[0]), "teacher score differs from the Part B RNA score"
    return R, Mz


def bags(name, coll):
    c, _, rna, flow = p.cohort(name, coll)                           # same patients and order as Part B
    man = pd.read_csv("data/slides/manifest.csv")
    man = man[man["collection_id"] == coll]
    B = []
    for pid in c["patient"]:
        arrs = []
        for u in man.loc[man["PatientID"] == pid, "SeriesInstanceUID"]:
            f = Path("data/features") / ENC / f"{u}.npy"
            if f.exists():
                a = np.load(f)
                if len(a):
                    arrs.append(a)
        B.append(torch.from_numpy(np.concatenate(arrs).astype(np.float16)))
    X = {m: rna[GENES[m]].to_numpy(float) for m in ORDER}
    return c, B, X, rna, flow


def gstats(X, idx):
    return {m: (np.nanmean(X[m][idx], 0), np.where(np.nanstd(X[m][idx], 0) > 0, np.nanstd(X[m][idx], 0), 1.0)) for m in ORDER}


def gz(X, idx, st):
    return {m: np.nan_to_num((X[m][idx] - st[m][0]) / st[m][1]).astype(np.float32) for m in ORDER}


def cox_loss(r, t, e):
    o = torch.argsort(t, descending=True)
    r, e = r[o], e[o]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum() / e.sum()


# ------------------------------------------------------------------ student (identical to the distillation analysis)
class Student(nn.Module):
    def __init__(self, d, mu, sd, k_mod):
        super().__init__()
        H = HPS["hidden"]
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.fc = nn.Sequential(nn.Linear(d, H), nn.ReLU(), nn.Dropout(HPS["dropout"]))
        self.a = nn.Sequential(nn.Linear(H, HPS["att"]), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(H, HPS["att"]), nn.Sigmoid())
        self.c = nn.Linear(HPS["att"], 1)
        self.risk, self.rna, self.mod = nn.Linear(H, 1), nn.Linear(H, 1), nn.Linear(H, k_mod)

    def forward(self, x, mask):
        h = self.fc((x - self.mu) / self.sd)
        s = self.c(self.a(h) * self.b(h)).squeeze(-1).masked_fill(~mask, -1e4)
        z = (torch.softmax(s, dim=1).unsqueeze(-1) * h).sum(1)
        return self.risk(z).squeeze(-1), self.rna(z).squeeze(-1), self.mod(z)


def pad(bl, rng=None):
    n = [min(len(b), HPS["max_tiles"]) if rng is not None else len(b) for b in bl]
    X = torch.zeros(len(bl), max(n), bl[0].shape[1], dtype=torch.float16)
    M = torch.zeros(len(bl), max(n), dtype=torch.bool)
    for i, b in enumerate(bl):
        if rng is not None and len(b) > n[i]:
            b = b[torch.from_numpy(rng.choice(len(b), n[i], replace=False))]
        X[i, :n[i]], M[i, :n[i]] = b, True
    return X, M


def train_student(B, t, e, R, Mz, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R, Mz = p.zs(R)[0], p.zs(Mz)[0]
    samp = torch.cat([b[torch.from_numpy(rng.choice(len(b), min(len(b), 64), replace=False))] for b in B]).float()
    m = Student(B[0].shape[1], samp.mean(0), samp.std(0).clamp_min(1e-3), Mz.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=HPS["lr"], weight_decay=HPS["wd"])
    tt, ee = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(e, dtype=torch.float32)
    RR, MM = torch.as_tensor(R, dtype=torch.float32), torch.as_tensor(Mz, dtype=torch.float32)
    m.train()
    for _ in range(HPS["epochs"]):
        perm = rng.permutation(len(B))
        for k in range(0, len(perm), HPS["batch"]):
            idx = perm[k:k + HPS["batch"]]
            if len(idx) < 4 or (VAR == "s1" and ee[idx].sum() == 0):
                continue
            X, M = pad([B[i] for i in idx], rng)
            r, pr, pm = m(X.to(DEV).float(), M.to(DEV))
            mimic = ((pr - RR[idx].to(DEV)) ** 2).mean() + ((pm - MM[idx].to(DEV)) ** 2).mean()
            loss = cox_loss(r, tt[idx].to(DEV), ee[idx].to(DEV)) + HPS["lam"] * mimic if VAR == "s1" else mimic
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def represent(m, B):
    """Distilled slide representation: [risk (S1 only), predicted RNA score, 4 predicted module scores]."""
    out = []
    for b in B:
        r, q, pm = m(b.to(DEV).float().unsqueeze(0), torch.ones(1, len(b), dtype=torch.bool, device=DEV))
        v = [float(q)] + pm[0].cpu().tolist()
        out.append(([float(r)] if VAR == "s1" else []) + v)
    return np.array(out)


def student_rep(B, t, e, R, Mz, tr, te, seed):
    """Student trained on tr; representation of te standardised with the student's own training-patient outputs."""
    m = train_student([B[i] for i in tr], t[tr], e[tr], R[tr], Mz[tr], seed)
    U_tr = represent(m, [B[i] for i in tr])
    return p.zs(represent(m, [B[i] for i in te]), U_tr.mean(0), U_tr.std(0))[0]


def student_oof(B, t, e, R, Mz, idx, seed):
    """Out-of-fold representations for the patients idx (3-fold within idx), standardised over idx."""
    rng = np.random.default_rng(seed + 7)
    folds = np.zeros(len(idx), int)
    ev = e[idx]
    for v in (0, 1):
        j = np.where(ev == v)[0]
        folds[rng.permutation(j)] = np.arange(len(j)) % 3
    U = None
    for f in range(3):
        u = student_rep(B, t, e, R, Mz, idx[folds != f], idx[folds == f], seed * 3 + f)
        U = np.zeros((len(idx), u.shape[1])) if U is None else U
        U[folds == f] = u
    return p.zs(U)[0]


# ------------------------------------------------------------------ fusion networks
class Fusion(nn.Module):
    def __init__(self, k_slide, sizes, slides=True):
        super().__init__()
        H = HPF["hidden"]
        self.slides = slides
        self.tok = nn.ModuleList([nn.Sequential(nn.Linear(n, H), nn.ELU(), nn.Dropout(HPF["dropout"]), nn.Linear(H, H)) for n in sizes])
        if slides:
            self.stok = nn.Sequential(nn.Linear(k_slide, H), nn.ELU())
        self.enc = nn.TransformerEncoderLayer(H, HPF["heads"], dim_feedforward=HPF["ff"], dropout=HPF["dropout"], batch_first=True)
        self.head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Dropout(HPF["dropout"]), nn.Linear(H, 1))

    def forward(self, G, U=None):
        toks = [t(g) for t, g in zip(self.tok, G)]
        if self.slides:
            toks = [self.stok(U)] + toks
        return self.head(self.enc(torch.stack(toks, 1)).mean(1)).squeeze(-1)


def train_fusion(Gz, U, t, e, seed, slides):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Fusion(U.shape[1] if U is not None else 1, [Gz[k].shape[1] for k in ORDER], slides).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=HPF["lr"], weight_decay=HPF["wd"])
    tt, ee = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(e, dtype=torch.float32)
    GG = [torch.as_tensor(Gz[k]) for k in ORDER]
    UU = torch.as_tensor(U, dtype=torch.float32) if slides else None
    m.train()
    for _ in range(HPF["epochs"]):
        perm = rng.permutation(len(t))
        for k in range(0, len(perm), HPF["batch"]):
            idx = perm[k:k + HPF["batch"]]
            if len(idx) < 4 or ee[idx].sum() == 0:
                continue
            r = m([g[idx].to(DEV) for g in GG], UU[idx].to(DEV) if slides else None)
            loss = cox_loss(r, tt[idx].to(DEV), ee[idx].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def fscore(m, Gz, U):
    return m([torch.as_tensor(Gz[k]).to(DEV) for k in ORDER],
             torch.as_tensor(U, dtype=torch.float32).to(DEV) if m.slides else None).cpu().numpy()


def fusion_fit(X, U, t, e, tr, te, U_te, seed, slides):
    """Fusion net on tr (genes standardised with tr statistics); returns (raw scores of tr, raw scores of te)."""
    st = gstats(X, tr)
    m = train_fusion(gz(X, tr, st), U, t[tr], e[tr], seed, slides)
    return fscore(m, gz(X, tr, st), U), fscore(m, gz(X, te, st), U_te)


def fusion_oof(X, U, t, e, idx, seed, slides):
    """3-fold out-of-fold fusion scores for the patients idx; U holds their (already cross-fitted) representations."""
    rng = np.random.default_rng(seed + 11)
    folds = np.zeros(len(idx), int)
    ev = e[idx]
    for v in (0, 1):
        j = np.where(ev == v)[0]
        folds[rng.permutation(j)] = np.arange(len(j)) % 3
    s = np.zeros(len(idx))
    for f in range(3):
        a, b = folds != f, folds == f
        s[b] = fusion_fit(X, U[a] if U is not None else None, t, e, idx[a], idx[b], U[b] if U is not None else None,
                          seed * 3 + f, slides)[1]
    return s


def design(C, R, SF, SG, mod):
    return {"A": C, "B": np.column_stack([C, R]), "F": np.column_stack([C, SF]), "G": np.column_stack([C, SG]),
            "H": np.column_stack([C, R, SF])}[mod]


COMPARE = (("B", "F", "F-B (primary)"), ("B", "H", "H-B"), ("G", "F", "F-G"), ("A", "F", "F-A"), ("B", "G", "G-B"), ("A", "B", "B-A"))


# ------------------------------------------------------------------ develop
def develop():
    name, coll = p.DEVC
    c, B, X, rna, flow = bags(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, Mz = teacher(rna)
    C, age_mu, age_sd = p.clin(c)
    plan = json.load(open(PLAN))
    print(f"Deep fusion of the distilled slide representation ({VAR.upper()} student, {ENC}) on {DEV}, "
          f"{torch.get_num_threads()} threads | development {name}: {len(t)} patients, {int(e.sum())} deaths | "
          f"genes per module {[len(GENES[m]) for m in ORDER]}\n  student {HPS}\n  fusion {HPF}\n"
          f"plan sha256 {plan['sha256'][:16]}... written {plan['written']}", flush=True)
    oof = {m: np.zeros((len(SEEDS), len(t))) for m in MODELS}
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(t), int)
        for ev in (0, 1):
            idx = np.where(e == ev)[0]
            folds[rng.permutation(idx)] = np.arange(len(idx)) % 5
        for f in range(5):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            sd = seed * 10 + f
            U_tr = student_oof(B, t, e, R, Mz, tr, sd)                 # cross-fitted representations of tr
            U_te = student_rep(B, t, e, R, Mz, tr, te, sd)             # student on all of tr represents te
            S_tr, S_te = {}, {}
            for net, sl in (("F", True), ("G", False)):
                S_tr[net] = p.zs(fusion_oof(X, U_tr if sl else None, t, e, tr, sd, sl))[0]
                raw_tr, raw_te = fusion_fit(X, U_tr if sl else None, t, e, tr, te, U_te if sl else None, sd, sl)
                S_te[net] = p.zs(raw_te, raw_tr.mean(), raw_tr.std())[0]
            for mod in MODELS:
                Xtr = design(C[tr], R[tr], S_tr["F"], S_tr["G"], mod)
                b = p.fit_cox(Xtr, t[tr], e[tr], p.pen(Xtr))
                oof[mod][si, te] = design(C[te], R[te], S_te["F"], S_te["G"], mod) @ b
        cs = {mod: p.harrell(t, e, oof[mod][si]) for mod in MODELS}
        print(f"  seed {seed}: C  A {cs['A']:.3f}  B {cs['B']:.3f}  F {cs['F']:.3f}  G {cs['G']:.3f}  H {cs['H']:.3f} | "
              f"F-B {cs['F'] - cs['B']:+.3f}  H-B {cs['H'] - cs['B']:+.3f}  F-G {cs['F'] - cs['G']:+.3f}  ({time.time() - T0:.0f}s)", flush=True)
    per_seed = {mod: [p.harrell(t, e, oof[mod][i]) for i in range(len(SEEDS))] for mod in MODELS}
    avg = {mod: np.mean([p.zs(oof[mod][i])[0] for i in range(len(SEEDS))], axis=0) for mod in MODELS}
    res = {"variant": VAR, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "development": name,
           "student_hp": HPS, "fusion_hp": HPF, "genes_per_module": {m: len(GENES[m]) for m in ORDER}, "flow": flow,
           "n": int(len(t)), "deaths": int(e.sum()), "plan_sha256": plan["sha256"],
           "C_mean": {m: float(np.mean(v)) for m, v in per_seed.items()}, "C_seed_avg": {m: p.harrell(t, e, avg[m]) for m in MODELS}}
    print(f"\n=== {name}, deep fusion ({VAR.upper()} student), nested cross-validation (5 folds x {len(SEEDS)} seeds) ===")
    for m in MODELS:
        print(f"  Model {m}: Harrell C {res['C_mean'][m]:.4f} | seed-averaged {res['C_seed_avg'][m]:.4f}")
    for a, b, lab in COMPARE:
        d = [per_seed[b][i] - per_seed[a][i] for i in range(len(SEEDS))]
        res[lab] = {"mean": float(np.mean(d)), "seeds_positive": int(np.sum(np.array(d) > 0)),
                    "seed_avg": res["C_seed_avg"][b] - res["C_seed_avg"][a], "ci95": p.boot_diff(t, e, avg[a], avg[b])}
        v = res[lab]
        print(f"  {lab:14s} mean {v['mean']:+.4f}, positive in {v['seeds_positive']}/{len(SEEDS)} seeds | seed-averaged "
              f"{v['seed_avg']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)

    # ----- refit on the whole development cohort with cross-fitted inputs, freeze
    allidx = np.arange(len(t))
    U_cf = p.zs(np.mean([student_oof(B, t, e, R, Mz, allidx, s) for s in SEEDS], axis=0))[0]
    students = [train_student(B, t, e, R, Mz, 1000 + s) for s in SEEDS]
    S_cf = {net: p.zs(np.mean([p.zs(fusion_oof(X, U_cf if sl else None, t, e, allidx, s, sl))[0] for s in SEEDS], axis=0))[0]
            for net, sl in (("F", True), ("G", False))}
    Gall = gz(X, allidx, gstats(X, allidx))
    nets = {net: [train_fusion(Gall, U_cf if sl else None, t, e, 2000 + s, sl) for s in SEEDS] for net, sl in (("F", True), ("G", False))}
    coefs = {m: p.fit_cox(design(C, R, S_cf["F"], S_cf["G"], m), t, e, p.pen(design(C, R, S_cf["F"], S_cf["G"], m))).tolist()
             for m in MODELS}
    torch.save({"students": [m.state_dict() for m in students], "F": [m.state_dict() for m in nets["F"]],
                "G": [m.state_dict() for m in nets["G"]], "d": B[0].shape[1], "k_mod": Mz.shape[1], "k_slide": U_cf.shape[1],
                "sizes": [len(GENES[m]) for m in ORDER]}, FZ_PT)
    FZ_JS.write_text(json.dumps({"variant": VAR, "encoder": ENC, "student_hp": HPS, "fusion_hp": HPF, "age_mu": float(age_mu),
                                 "age_sd": float(age_sd), "genes": GENES, "cox_coef": coefs, "plan_sha256": plan["sha256"],
                                 "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
    digest = hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest()
    SHA.write_text(digest + "\n")
    json.dump(res, open(DEVJ, "w"), indent=2, default=float)
    print(f"\nFROZEN: {FZ_PT.name} + {FZ_JS.name} | sha256 {digest[:16]}...  ({time.time() - T0:.0f}s)")
    print("Test-cohort outcomes were not read. Run the test mode next.")


# ------------------------------------------------------------------ test (once)
def test():
    if not (FZ_PT.exists() and FZ_JS.exists() and SHA.exists()):
        sys.exit("Frozen fusion models not found: run 'develop' first.")
    if hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest() != SHA.read_text().strip():
        sys.exit("Checksum mismatch: the frozen models were changed after freezing. Stop.")
    fz, pt = json.load(open(FZ_JS)), torch.load(FZ_PT, map_location=DEV)
    students = []
    for sd in pt["students"]:
        m = Student(pt["d"], np.zeros(pt["d"]), np.ones(pt["d"]), pt["k_mod"]).to(DEV)
        m.load_state_dict(sd)
        students.append(m.eval())
    nets = {}
    for net, sl in (("F", True), ("G", False)):
        nets[net] = []
        for sd in pt[net]:
            m = Fusion(pt["k_slide"] if sl else 1, pt["sizes"], sl).to(DEV)
            m.load_state_dict(sd)
            nets[net].append(m.eval())
    name, coll = p.TESTC
    c, B, X, rna, flow = bags(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _ = teacher(rna)                                               # only for models B and H, never a student input
    C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
    U = p.zs(np.mean([p.zs(represent(m, B))[0] for m in students], axis=0))[0]   # slides only, standardised within cohort
    allidx = np.arange(len(t))
    Gt = gz(X, allidx, gstats(X, allidx))                            # genes standardised within the test cohort
    S = {net: p.zs(np.mean([p.zs(fscore(m, Gt, U))[0] for m in nets[net]], axis=0))[0] for net in ("F", "G")}
    lp = {mod: design(C, R, S["F"], S["G"], mod) @ np.array(fz["cox_coef"][mod]) for mod in MODELS}
    res = {"variant": VAR, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "test": name, "flow": flow,
           "n": int(len(t)), "deaths": int(e.sum()), "C": {mod: p.harrell(t, e, lp[mod]) for mod in MODELS},
           "r_slideRNA_RNA": float(np.corrcoef(U[:, 1 if VAR == "s1" else 0], R)[0, 1]),
           "r_F_RNA": float(np.corrcoef(S["F"], R)[0, 1])}
    print(f"Deep fusion ({VAR.upper()} student, {ENC}) | {name} {len(t)} patients, {int(e.sum())} deaths\n\n"
          f"=== {name}, frozen models applied once ===")
    for mod in MODELS:
        print(f"  Model {mod}: Harrell C {res['C'][mod]:.4f}")
    for a, b, lab in COMPARE:
        res[lab] = {"diff": res["C"][b] - res["C"][a], "ci95": p.boot_diff(t, e, lp[a], lp[b])}
        print(f"  {lab:14s} {res[lab]['diff']:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    print(f"  r(slide-predicted RNA score, RNA score) {res['r_slideRNA_RNA']:.3f} | r(fusion score, RNA score) {res['r_F_RNA']:.3f}")
    from lifelines import CoxPHFitter
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "lp": lp["B"], "fusion": S["F"]}), "T", "E")
    res["fusion_HR_per_SD_clinical_RNA_adjusted"] = {"HR": float(np.exp(cph.params_["fusion"])),
                                                     "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["fusion"])]}
    v = res["fusion_HR_per_SD_clinical_RNA_adjusted"]
    print(f"  fusion score, HR per SD adjusted for clinical + RNA: {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    dev = json.load(open(DEVJ))
    lo, tp = dev["F-B (primary)"]["ci95"][0], res["F-B (primary)"]["diff"]
    res["decision"] = ("SUPPORTED: deep fusion improves on the RNA-based model" if lo > 0 and tp > 0 else
                       "SUGGESTED, NOT CONFIRMED: development positive, test not" if lo > 0 else
                       "NOT SUPPORTED: development interval includes zero")
    print(f"\n=== PRE-SPECIFIED DECISION (F vs B) ===\n  {res['decision']}")
    json.dump(res, open(TESTJ, "w"), indent=2, default=float)
    print(f"saved {TESTJ}")


if __name__ == "__main__":
    {"develop": develop, "test": test}[MODE]()
