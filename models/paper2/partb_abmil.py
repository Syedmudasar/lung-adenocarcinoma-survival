"""
Part B, pre-specified secondary analysis: attention-based multiple-instance learning (ABMIL) slide score.
Question: did averaging tile features hide prognostic information? Same design as the primary slide score, with the
mean-pooled ridge Cox replaced by a gated-attention MIL network (Ilse et al. 2018) trained with the Cox loss.

Fixed a priori (no tuning, to avoid optimistic selection): tile features standardised with training-tile statistics;
Linear(d,256)+ReLU+dropout 0.25 -> gated attention (128) -> attention-weighted mean -> Linear(256,1) = risk.
AdamW lr 1e-4, weight decay 1e-4, 20 epochs, 32 patients per batch (Cox partial likelihood within the batch),
at most 512 randomly drawn tiles per patient per step during training; all tiles at inference.

  develop  TCGA only. Outer 5-fold x 5 seeds (100-104). For each outer fold: ABMIL trained on the training part
           scores the held-out part; training patients get 3-fold out-of-fold scores (so the Cox models never see
           an in-sample slide score). Models A-D as in the primary analysis (A clinical, B + RNA, C + slide, D + both).
           Then a 5-model ensemble is trained on all TCGA, Cox coefficients are fitted on cross-fitted scores, and
           everything is frozen with a SHA-256 checksum. CPTAC outcomes are not read.
  test     Refuses to run unless the frozen files match their checksum. Applies the ensemble once to CPTAC
           (scores standardised within cohort, as in the primary analysis), reports C and the pre-specified
           comparisons, and saves per-tile attention for every CPTAC slide (for heatmaps).
Decision rule as for the primary analysis: supported if the TCGA interval for D-B is above 0 and CPTAC D-B > 0.

Usage (from HCAF_Project, GPU job):  python models/paper2/partb_abmil.py develop midnight_t500
                                     python models/paper2/partb_abmil.py test midnight_t500
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "develop"
ENC = sys.argv[2] if len(sys.argv) > 2 else "midnight_t500"
sys.argv = [sys.argv[0], "develop", ENC]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402  (shared Cox code, forward direction)
import torch                                                          # noqa: E402
import torch.nn as nn                                                 # noqa: E402

OUTA = p.OUT / "abmil"
OUTA.mkdir(parents=True, exist_ok=True)
FZ_PT, FZ_JS = OUTA / f"frozen_abmil_{ENC}.pt", OUTA / f"frozen_abmil_{ENC}.json"
SHA = OUTA / f"frozen_abmil_{ENC}.sha256"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [100, 101, 102, 103, 104]
HP = dict(hidden=256, att=128, dropout=0.25, lr=1e-4, wd=1e-4, epochs=20, batch=32, max_tiles=512)
MODELS = "ABCD"
T0 = time.time()


# ------------------------------------------------------------------ data: one bag of tiles per patient
def bags(name, coll):
    c, _, rna, flow = p.cohort(name, coll)                           # same patients and order as the primary analysis
    man = pd.read_csv("data/slides/manifest.csv")
    man = man[man["collection_id"] == coll]
    B, SL = [], []
    for pid in c["patient"]:
        arrs, parts = [], []
        for u in man.loc[man["PatientID"] == pid, "SeriesInstanceUID"]:
            f = Path("data/features") / ENC / f"{u}.npy"
            if f.exists():
                a = np.load(f)
                if len(a):
                    arrs.append(a)
                    parts.append((u, len(a)))
        B.append(torch.from_numpy(np.concatenate(arrs).astype(np.float16)))
        SL.append(parts)
    return c, B, SL, rna, flow


# ------------------------------------------------------------------ model
class ABMIL(nn.Module):
    def __init__(self, d, mu, sd):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.fc = nn.Sequential(nn.Linear(d, HP["hidden"]), nn.ReLU(), nn.Dropout(HP["dropout"]))
        self.a = nn.Sequential(nn.Linear(HP["hidden"], HP["att"]), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(HP["hidden"], HP["att"]), nn.Sigmoid())
        self.c = nn.Linear(HP["att"], 1)
        self.out = nn.Linear(HP["hidden"], 1)

    def forward(self, x, mask):                                      # x: B x T x d, mask: B x T (True = real tile)
        h = self.fc((x - self.mu) / self.sd)
        s = self.c(self.a(h) * self.b(h)).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(s, dim=1)
        return self.out((w.unsqueeze(-1) * h).sum(1)).squeeze(-1), w


def cox_loss(r, t, e):
    if e.sum() == 0:
        return None
    o = torch.argsort(t, descending=True)
    r, e = r[o], e[o]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum() / e.sum()


def pad(bl, rng=None):
    n = [min(len(b), HP["max_tiles"]) if rng is not None else len(b) for b in bl]
    X = torch.zeros(len(bl), max(n), bl[0].shape[1], dtype=torch.float16)
    M = torch.zeros(len(bl), max(n), dtype=torch.bool)
    for i, b in enumerate(bl):
        if rng is not None and len(b) > n[i]:
            b = b[torch.from_numpy(rng.choice(len(b), n[i], replace=False))]
        X[i, :n[i]], M[i, :n[i]] = b, True
    return X, M


def train(B, t, e, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    samp = torch.cat([b[torch.from_numpy(rng.choice(len(b), min(len(b), 64), replace=False))] for b in B]).float()
    m = ABMIL(B[0].shape[1], samp.mean(0), samp.std(0).clamp_min(1e-3)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    tt, ee = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(e, dtype=torch.float32)
    m.train()
    for _ in range(HP["epochs"]):
        perm = rng.permutation(len(B))
        for k in range(0, len(perm), HP["batch"]):
            idx = perm[k:k + HP["batch"]]
            if len(idx) < 4 or ee[idx].sum() == 0:
                continue
            X, M = pad([B[i] for i in idx], rng)
            r, _ = m(X.to(DEV).float(), M.to(DEV))
            loss = cox_loss(r, tt[idx].to(DEV), ee[idx].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def score(m, B, keep_att=False):
    r, att = np.zeros(len(B)), []
    for i, b in enumerate(B):
        x = b.to(DEV).float().unsqueeze(0)
        ri, w = m(x, torch.ones(1, len(b), dtype=torch.bool, device=DEV))
        r[i] = float(ri)
        if keep_att:
            att.append(w[0].cpu().numpy())
    return (r, att) if keep_att else r


def inner_oof(B, t, e, seed):
    """Scores for training patients from ABMIL models that did not see them (3-fold, stratified by event)."""
    rng = np.random.default_rng(seed + 7)
    folds = np.zeros(len(t), int)
    for ev in (0, 1):
        idx = np.where(e == ev)[0]
        folds[rng.permutation(idx)] = np.arange(len(idx)) % 3
    s = np.zeros(len(t))
    for f in range(3):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        s[te] = score(train([B[i] for i in tr], t[tr], e[tr], seed * 3 + f), [B[i] for i in te])
    return s


def design(C, R, S, mod):
    return {"A": C, "B": np.column_stack([C, R]), "C": np.column_stack([C, S]), "D": np.column_stack([C, R, S])}[mod]


# ------------------------------------------------------------------ develop (TCGA only)
def develop():
    c, B, _, rna, flow = bags("TCGA-LUAD", "tcga_luad")
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _ = p.rna_score(rna)
    C, age_mu, age_sd = p.clin(c)
    print(f"ABMIL ({ENC}) on {DEV} | TCGA-LUAD {len(t)} patients, {int(e.sum())} deaths | "
          f"tiles per patient median {int(np.median([len(b) for b in B]))} | hyperparameters fixed: {HP}", flush=True)
    oof = {m: np.zeros((len(SEEDS), len(t))) for m in MODELS}
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(t), int)
        for ev in (0, 1):
            idx = np.where(e == ev)[0]
            folds[rng.permutation(idx)] = np.arange(len(idx)) % 5
        for f in range(5):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            Btr = [B[i] for i in tr]
            S_tr = p.zs(inner_oof(Btr, t[tr], e[tr], seed * 10 + f))[0]
            m = train(Btr, t[tr], e[tr], seed * 10 + f)
            raw_tr = score(m, Btr)
            S_te = p.zs(score(m, [B[i] for i in te]), raw_tr.mean(), raw_tr.std())[0]
            for mod in MODELS:
                Xtr = design(C[tr], R[tr], S_tr, mod)
                b = p.fit_cox(Xtr, t[tr], e[tr], p.pen(Xtr))
                oof[mod][si, te] = design(C[te], R[te], S_te, mod) @ b
        cs = {mod: p.harrell(t, e, oof[mod][si]) for mod in MODELS}
        print(f"  seed {seed}: C  A {cs['A']:.3f}  B {cs['B']:.3f}  C {cs['C']:.3f}  D {cs['D']:.3f} | "
              f"D-B {cs['D'] - cs['B']:+.3f}  C-A {cs['C'] - cs['A']:+.3f}  ({time.time() - T0:.0f}s)", flush=True)
    per_seed = {mod: [p.harrell(t, e, oof[mod][i]) for i in range(len(SEEDS))] for mod in MODELS}
    avg = {mod: np.mean([p.zs(oof[mod][i])[0] for i in range(len(SEEDS))], axis=0) for mod in MODELS}
    res = {"encoder": ENC, "hyperparameters": HP, "flow": flow, "n": int(len(t)), "deaths": int(e.sum()),
           "C_mean": {m: float(np.mean(v)) for m, v in per_seed.items()},
           "C_seed_avg": {m: p.harrell(t, e, avg[m]) for m in MODELS}}
    print(f"\n=== TCGA-LUAD, ABMIL slide score, nested cross-validation (5 folds x {len(SEEDS)} seeds) ===")
    for m in MODELS:
        print(f"  Model {m}: Harrell C {res['C_mean'][m]:.4f} | seed-averaged {res['C_seed_avg'][m]:.4f}")
    for a, b, lab in (("B", "D", "D-B (primary)"), ("A", "C", "C-A"), ("A", "B", "B-A")):
        d = [per_seed[b][i] - per_seed[a][i] for i in range(len(SEEDS))]
        res[lab] = {"mean": float(np.mean(d)), "seeds_positive": int(np.sum(np.array(d) > 0)),
                    "seed_avg": res["C_seed_avg"][b] - res["C_seed_avg"][a], "ci95": p.boot_diff(t, e, avg[a], avg[b])}
        v = res[lab]
        print(f"  {lab:14s} mean {v['mean']:+.4f}, positive in {v['seeds_positive']}/{len(SEEDS)} seeds | seed-averaged "
              f"{v['seed_avg']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)

    # ----- final ensemble on all TCGA, Cox coefficients on cross-fitted scores, freeze
    S_cf = p.zs(np.mean([p.zs(inner_oof(B, t, e, s))[0] for s in SEEDS], axis=0))[0]
    ens = [train(B, t, e, 1000 + s) for s in SEEDS]
    coefs = {m: p.fit_cox(design(C, R, S_cf, m), t, e, p.pen(design(C, R, S_cf, m))).tolist() for m in MODELS}
    torch.save({"state_dicts": [m.state_dict() for m in ens], "d": B[0].shape[1], "hp": HP}, FZ_PT)
    FZ_JS.write_text(json.dumps({"encoder": ENC, "hp": HP, "age_mu": float(age_mu), "age_sd": float(age_sd),
                                 "cox_coef": coefs, "covariates": ["age_z", "female", "stage_II", "stage_III", "stage_IV",
                                                                   "rna_score_z", "abmil_score_z"],
                                 "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
    digest = hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest()
    SHA.write_text(digest + "\n")
    json.dump(res, open(OUTA / f"abmil_tcga_development_{ENC}.json", "w"), indent=2, default=float)
    print(f"\nFROZEN: {FZ_PT.name} + {FZ_JS.name} | sha256 {digest[:16]}...  ({time.time() - T0:.0f}s)")
    print("CPTAC outcomes were not read. Run the test mode next.")


# ------------------------------------------------------------------ test (CPTAC once)
def test():
    if not (FZ_PT.exists() and FZ_JS.exists() and SHA.exists()):
        sys.exit("Frozen ABMIL files not found: run 'develop' first.")
    if hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest() != SHA.read_text().strip():
        sys.exit("Checksum mismatch: the frozen ABMIL files were changed after freezing. Stop.")
    fz, pt = json.load(open(FZ_JS)), torch.load(FZ_PT, map_location=DEV)
    ens = []
    for sd in pt["state_dicts"]:
        m = ABMIL(pt["d"], np.zeros(pt["d"]), np.ones(pt["d"])).to(DEV)
        m.load_state_dict(sd)
        ens.append(m.eval())
    c, B, SL, rna, flow = bags("CPTAC-LUAD", "cptac_luad")
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _ = p.rna_score(rna)
    C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
    outs = [score(m, B, keep_att=True) for m in ens]
    S = p.zs(np.mean([p.zs(r)[0] for r, _ in outs], axis=0))[0]
    lp = {mod: design(C, R, S, mod) @ np.array(fz["cox_coef"][mod]) for mod in MODELS}
    res = {"encoder": ENC, "flow": flow, "n": int(len(t)), "deaths": int(e.sum()),
           "C": {mod: p.harrell(t, e, lp[mod]) for mod in MODELS}}
    print(f"ABMIL ({ENC}) | CPTAC-LUAD {len(t)} patients, {int(e.sum())} deaths\n\n=== CPTAC-LUAD, frozen ABMIL applied once ===")
    for mod in MODELS:
        print(f"  Model {mod}: Harrell C {res['C'][mod]:.4f}")
    for a, b, lab in (("B", "D", "D-B (primary)"), ("A", "C", "C-A"), ("A", "B", "B-A")):
        res[lab] = {"diff": res["C"][b] - res["C"][a], "ci95": p.boot_diff(t, e, lp[a], lp[b])}
        print(f"  {lab:14s} {res[lab]['diff']:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    from lifelines import CoxPHFitter
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "B_lp": lp["B"], "abmil": S}), "T", "E")
    res["abmil_HR_per_SD_adjusted"] = {"HR": float(np.exp(cph.params_["abmil"])),
                                       "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["abmil"])]}
    v = res["abmil_HR_per_SD_adjusted"]
    print(f"  ABMIL score adjusted for clinical + RNA: HR per SD {v['HR']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")
    dev = json.load(open(OUTA / f"abmil_tcga_development_{ENC}.json"))
    lo, cp = dev["D-B (primary)"]["ci95"][0], res["D-B (primary)"]["diff"]
    res["decision"] = ("SUPPORTED: ABMIL slides add beyond stage and RNA" if lo > 0 and cp > 0 else
                       "SUGGESTED, NOT CONFIRMED: TCGA positive, CPTAC not" if lo > 0 else
                       "NOT SUPPORTED: TCGA interval includes zero")
    print(f"\n=== PRE-SPECIFIED DECISION (ABMIL, D vs B) ===\n  {res['decision']}")
    # per-tile attention (ensemble mean), split back into slides; row order = feature file rows
    adir = OUTA / f"attention_{ENC}"
    adir.mkdir(exist_ok=True)
    for i, parts in enumerate(SL):
        w = np.mean([att[i] for _, att in outs], axis=0)
        k = 0
        for uid, n in parts:
            np.save(adir / f"{uid}.npy", w[k:k + n].astype(np.float32))
            k += n
    json.dump(res, open(OUTA / f"abmil_cptac_test_{ENC}.json", "w"), indent=2, default=float)
    print(f"Saved results and per-tile attention for {sum(len(s) for s in SL)} CPTAC slides to {OUTA.resolve()}")


if __name__ == "__main__":
    {"develop": develop, "test": test}[MODE]()
