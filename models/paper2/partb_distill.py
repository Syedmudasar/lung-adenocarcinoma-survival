"""
Part B, pre-specified analysis (plan agreed 31 Oct 2026, saved with its SHA-256 before any training):
RNA-guided distillation of a slide-only model ("student"), a simplified adaptation of teacher-student distillation
(Xu et al., Comput Biomed 2026); not a re-implementation of AMKD.

Question: if a slide-only model is explicitly taught what the RNA knows, can its score do the job of the RNA test?

Teacher (fixed, never trained here): the frozen Part A RNA score of Part B (module part of the pooled four-module
  model, never trained on TCGA or CPTAC) and its four Hallmark module scores, computed exactly as in Part B. The
  teacher contains no clinical variables. Targets are re-standardised with training-patient statistics only.
Student: the Part B ABMIL network with the same fixed settings (Linear(d,256)+ReLU+dropout 0.25, gated attention 128,
  AdamW lr 1e-4, weight decay 1e-4, 20 epochs, 32 patients per batch, at most 512 tiles per patient in training) and
  three heads on the attention-pooled embedding: risk (1), RNA score (1), module scores (4).
  S1 (primary, distilled student): loss = Cox + 1.0 x (MSE RNA score + mean MSE of the 4 modules); score = risk head.
  S2 (secondary, mimic-only student): loss = MSE RNA score + mean MSE modules; score = RNA head.
  The loss weight (1.0) is fixed in advance and not tuned. RNA is never an input; test patients are seen through
  their slides only.
Design as for ABMIL: development cohort only, outer 5 folds x 5 seeds (100-104); training patients get 3-fold
  out-of-fold student scores so the Cox models never see an in-sample score; then a 5-model ensemble on the whole
  development cohort, Cox coefficients fitted on cross-fitted scores, everything frozen with SHA-256; the test
  cohort is opened once. Forward: TCGA -> CPTAC. Reverse (DIRECTION=reverse, S1 only, exploratory): CPTAC -> TCGA.
Models (Cox; clinical = age, sex, stage II/III/IV): A clinical | B + RNA | K + student | D2 + RNA + student.
Primary: K - A. SUPPORTED if the development 95% CI is above 0 and the test difference is above 0.
Secondary: B - K (shortfall against RNA; "slides can replace RNA" only if K >= B in the test cohort); D2 - B;
  K versus plain ABMIL (model C of the ABMIL analysis, descriptive); correlation of the student's RNA head with the
  true RNA score (compared with model E). Primary encoder: phikon; midnight_t500 reported alongside.
Usage (from HCAF_Project):  python models/paper2/partb_distill.py develop phikon s1
                            python models/paper2/partb_distill.py test phikon s1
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
assert VAR in ("s1", "s2"), "variant must be s1 or s2"
sys.argv = [sys.argv[0], "develop", ENC]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_models as p                                              # noqa: E402  (shared Cox code; reads DIRECTION)
import torch                                                          # noqa: E402
import torch.nn as nn                                                 # noqa: E402

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
OUTD = p.OUT / "distill"
OUTD.mkdir(parents=True, exist_ok=True)
TAG = f"{ENC}_{VAR}" + ("_rev" if p.REV else "")
FZ_PT, FZ_JS, SHA = OUTD / f"frozen_distill_{TAG}.pt", OUTD / f"frozen_distill_{TAG}.json", OUTD / f"frozen_distill_{TAG}.sha256"
DEVJ, TESTJ = OUTD / f"distill_development_{TAG}.json", OUTD / f"distill_test_{TAG}.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [100, 101, 102, 103, 104]
HP = dict(hidden=256, att=128, dropout=0.25, lr=1e-4, wd=1e-4, epochs=20, batch=32, max_tiles=512, lam=1.0)
MODELS = ("A", "B", "K", "D2")
T0 = time.time()

# ------------------------------------------------------------------ plan, saved once with its checksum
PLAN = OUTD / "analysis_plan_distill.json"
if not PLAN.exists():
    txt = __doc__.split("Usage")[0].strip()
    PLAN.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": txt,
                                "sha256": hashlib.sha256(txt.encode()).hexdigest()}, indent=2))


# ------------------------------------------------------------------ data
def teacher(rna):
    """RNA score and four module scores, computed exactly as p.rna_score (frozen Part A pooled model)."""
    fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
    mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
    names = fin["P3"]["features"][4:]
    coef = np.array(fin["P3"]["coef"][4:])
    common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
    base = rna[common].mean(axis=1)
    M = np.column_stack([rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base for m in names])
    Mz = p.zs(M)[0]
    R = p.zs(Mz @ coef)[0]
    R0, _ = p.rna_score(rna)
    assert np.allclose(R, R0), "teacher score differs from the Part B RNA score"
    return R, Mz, names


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
    return c, B, rna, flow


# ------------------------------------------------------------------ student
class Student(nn.Module):
    def __init__(self, d, mu, sd, k_mod):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.fc = nn.Sequential(nn.Linear(d, HP["hidden"]), nn.ReLU(), nn.Dropout(HP["dropout"]))
        self.a = nn.Sequential(nn.Linear(HP["hidden"], HP["att"]), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(HP["hidden"], HP["att"]), nn.Sigmoid())
        self.c = nn.Linear(HP["att"], 1)
        self.risk = nn.Linear(HP["hidden"], 1)
        self.rna = nn.Linear(HP["hidden"], 1)
        self.mod = nn.Linear(HP["hidden"], k_mod)

    def forward(self, x, mask):
        h = self.fc((x - self.mu) / self.sd)
        s = self.c(self.a(h) * self.b(h)).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(s, dim=1)
        z = (w.unsqueeze(-1) * h).sum(1)
        return self.risk(z).squeeze(-1), self.rna(z).squeeze(-1), self.mod(z), w


def cox_loss(r, t, e):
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


def train(B, t, e, R, Mz, seed):
    """R, Mz: teacher targets of the TRAINING patients only; re-standardised here with their own statistics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R = p.zs(R)[0]
    Mz = p.zs(Mz)[0]
    samp = torch.cat([b[torch.from_numpy(rng.choice(len(b), min(len(b), 64), replace=False))] for b in B]).float()
    m = Student(B[0].shape[1], samp.mean(0), samp.std(0).clamp_min(1e-3), Mz.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    tt, ee = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(e, dtype=torch.float32)
    RR, MM = torch.as_tensor(R, dtype=torch.float32), torch.as_tensor(Mz, dtype=torch.float32)
    m.train()
    for _ in range(HP["epochs"]):
        perm = rng.permutation(len(B))
        for k in range(0, len(perm), HP["batch"]):
            idx = perm[k:k + HP["batch"]]
            if len(idx) < 4 or (VAR == "s1" and ee[idx].sum() == 0):
                continue
            X, M = pad([B[i] for i in idx], rng)
            r, pr, pm, _ = m(X.to(DEV).float(), M.to(DEV))
            mimic = ((pr - RR[idx].to(DEV)) ** 2).mean() + ((pm - MM[idx].to(DEV)) ** 2).mean()
            loss = cox_loss(r, tt[idx].to(DEV), ee[idx].to(DEV)) + HP["lam"] * mimic if VAR == "s1" else mimic
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def score(m, B):
    """Returns (student score, RNA-head prediction) per patient; slides only."""
    s, pr = np.zeros(len(B)), np.zeros(len(B))
    for i, b in enumerate(B):
        r, q, _, _ = m(b.to(DEV).float().unsqueeze(0), torch.ones(1, len(b), dtype=torch.bool, device=DEV))
        s[i], pr[i] = float(r if VAR == "s1" else q), float(q)
    return s, pr


def inner_oof(B, t, e, R, Mz, seed):
    rng = np.random.default_rng(seed + 7)
    folds = np.zeros(len(t), int)
    for ev in (0, 1):
        idx = np.where(e == ev)[0]
        folds[rng.permutation(idx)] = np.arange(len(idx)) % 3
    s = np.zeros(len(t))
    for f in range(3):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        m = train([B[i] for i in tr], t[tr], e[tr], R[tr], Mz[tr], seed * 3 + f)
        s[te] = score(m, [B[i] for i in te])[0]
    return s


def design(C, R, S, mod):
    return {"A": C, "B": np.column_stack([C, R]), "K": np.column_stack([C, S]), "D2": np.column_stack([C, R, S])}[mod]


COMPARE = (("A", "K", "K-A (primary)"), ("K", "B", "B-K"), ("B", "D2", "D2-B"), ("A", "B", "B-A"))


def abmil_C(json_name):
    f = p.OUT / "abmil" / json_name
    if f.exists():
        d = json.load(open(f))
        return (d.get("C_mean") or d.get("C") or {}).get("C")
    return None


# ------------------------------------------------------------------ develop
def develop():
    name, coll = p.DEVC
    c, B, rna, flow = bags(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, Mz, names = teacher(rna)
    C, age_mu, age_sd = p.clin(c)
    plan = json.load(open(PLAN))
    print(f"Distilled student {VAR.upper()} ({ENC}) on {DEV}, {torch.get_num_threads()} threads | development {name}: "
          f"{len(t)} patients, {int(e.sum())} deaths | modules {names} | fixed settings {HP}\n"
          f"plan sha256 {plan['sha256'][:16]}... written {plan['written']}", flush=True)
    oof = {m: np.zeros((len(SEEDS), len(t))) for m in MODELS}
    rna_hat = np.zeros((len(SEEDS), len(t)))
    for si, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        folds = np.zeros(len(t), int)
        for ev in (0, 1):
            idx = np.where(e == ev)[0]
            folds[rng.permutation(idx)] = np.arange(len(idx)) % 5
        for f in range(5):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            Btr = [B[i] for i in tr]
            S_tr = p.zs(inner_oof(Btr, t[tr], e[tr], R[tr], Mz[tr], seed * 10 + f))[0]
            m = train(Btr, t[tr], e[tr], R[tr], Mz[tr], seed * 10 + f)
            raw_tr = score(m, Btr)[0]
            s_te, q_te = score(m, [B[i] for i in te])
            S_te = p.zs(s_te, raw_tr.mean(), raw_tr.std())[0]
            rna_hat[si, te] = q_te
            for mod in MODELS:
                Xtr = design(C[tr], R[tr], S_tr, mod)
                b = p.fit_cox(Xtr, t[tr], e[tr], p.pen(Xtr))
                oof[mod][si, te] = design(C[te], R[te], S_te, mod) @ b
        cs = {mod: p.harrell(t, e, oof[mod][si]) for mod in MODELS}
        print(f"  seed {seed}: C  A {cs['A']:.3f}  B {cs['B']:.3f}  K {cs['K']:.3f}  D2 {cs['D2']:.3f} | K-A {cs['K'] - cs['A']:+.3f}  "
              f"B-K {cs['B'] - cs['K']:+.3f}  D2-B {cs['D2'] - cs['B']:+.3f} | r(RNA head, RNA) "
              f"{np.corrcoef(rna_hat[si], R)[0, 1]:.3f}  ({time.time() - T0:.0f}s)", flush=True)
    per_seed = {mod: [p.harrell(t, e, oof[mod][i]) for i in range(len(SEEDS))] for mod in MODELS}
    avg = {mod: np.mean([p.zs(oof[mod][i])[0] for i in range(len(SEEDS))], axis=0) for mod in MODELS}
    res = {"variant": VAR, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "development": name,
           "hyperparameters": HP, "flow": flow, "n": int(len(t)), "deaths": int(e.sum()),
           "plan_sha256": plan["sha256"], "C_mean": {m: float(np.mean(v)) for m, v in per_seed.items()},
           "C_seed_avg": {m: p.harrell(t, e, avg[m]) for m in MODELS},
           "r_RNAhead_RNA_crossfitted": float(np.corrcoef(rna_hat.mean(0), R)[0, 1])}
    print(f"\n=== {name}, distilled student {VAR.upper()}, nested cross-validation (5 folds x {len(SEEDS)} seeds) ===")
    for m in MODELS:
        print(f"  Model {m:2s}: Harrell C {res['C_mean'][m]:.4f} | seed-averaged {res['C_seed_avg'][m]:.4f}")
    for a, b, lab in COMPARE:
        d = [per_seed[b][i] - per_seed[a][i] for i in range(len(SEEDS))]
        res[lab] = {"mean": float(np.mean(d)), "seeds_positive": int(np.sum(np.array(d) > 0)),
                    "seed_avg": res["C_seed_avg"][b] - res["C_seed_avg"][a], "ci95": p.boot_diff(t, e, avg[a], avg[b])}
        v = res[lab]
        print(f"  {lab:14s} mean {v['mean']:+.4f}, positive in {v['seeds_positive']}/{len(SEEDS)} seeds | seed-averaged "
              f"{v['seed_avg']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print(f"  r(student RNA head, true RNA score), cross-fitted: {res['r_RNAhead_RNA_crossfitted']:.3f}")
    if not p.REV:
        cab = abmil_C(f"abmil_tcga_development_{ENC}.json")
        if cab is not None:
            res["plain_ABMIL_C"] = cab
            print(f"  plain ABMIL (model C, same folds design): C {cab:.4f} | student K {res['C_mean']['K']:.4f} "
                  f"(K - C {res['C_mean']['K'] - cab:+.4f}, descriptive)")

    # ----- final ensemble on the whole development cohort, Cox on cross-fitted scores, freeze
    S_cf = p.zs(np.mean([p.zs(inner_oof(B, t, e, R, Mz, s))[0] for s in SEEDS], axis=0))[0]
    ens = [train(B, t, e, R, Mz, 1000 + s) for s in SEEDS]
    coefs = {m: p.fit_cox(design(C, R, S_cf, m), t, e, p.pen(design(C, R, S_cf, m))).tolist() for m in MODELS}
    torch.save({"state_dicts": [m.state_dict() for m in ens], "d": B[0].shape[1], "k_mod": Mz.shape[1], "hp": HP}, FZ_PT)
    FZ_JS.write_text(json.dumps({"variant": VAR, "encoder": ENC, "hp": HP, "age_mu": float(age_mu), "age_sd": float(age_sd),
                                 "cox_coef": coefs, "plan_sha256": plan["sha256"],
                                 "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}))
    digest = hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest()
    SHA.write_text(digest + "\n")
    json.dump(res, open(DEVJ, "w"), indent=2, default=float)
    print(f"\nFROZEN: {FZ_PT.name} + {FZ_JS.name} | sha256 {digest[:16]}...  ({time.time() - T0:.0f}s)")
    print(f"Test-cohort outcomes were not read. Run the test mode next.")


# ------------------------------------------------------------------ test (once)
def test():
    if not (FZ_PT.exists() and FZ_JS.exists() and SHA.exists()):
        sys.exit("Frozen student not found: run 'develop' first.")
    if hashlib.sha256(FZ_PT.read_bytes() + FZ_JS.read_bytes()).hexdigest() != SHA.read_text().strip():
        sys.exit("Checksum mismatch: the frozen student was changed after freezing. Stop.")
    fz, pt = json.load(open(FZ_JS)), torch.load(FZ_PT, map_location=DEV)
    ens = []
    for sd in pt["state_dicts"]:
        m = Student(pt["d"], np.zeros(pt["d"]), np.ones(pt["d"]), pt["k_mod"]).to(DEV)
        m.load_state_dict(sd)
        ens.append(m.eval())
    name, coll = p.TESTC
    c, B, rna, flow = bags(name, coll)
    t, e = c["time"].to_numpy(), c["event"].to_numpy()
    R, _, _ = teacher(rna)                                            # used only for models B and D2, never by the student
    C, _, _ = p.clin(c, fz["age_mu"], fz["age_sd"])
    outs = [score(m, B) for m in ens]
    S = p.zs(np.mean([p.zs(s)[0] for s, _ in outs], axis=0))[0]
    Q = np.mean([p.zs(q)[0] for _, q in outs], axis=0)
    lp = {mod: design(C, R, S, mod) @ np.array(fz["cox_coef"][mod]) for mod in MODELS}
    res = {"variant": VAR, "encoder": ENC, "direction": "reverse" if p.REV else "forward", "test": name, "flow": flow,
           "n": int(len(t)), "deaths": int(e.sum()), "C": {mod: p.harrell(t, e, lp[mod]) for mod in MODELS},
           "r_RNAhead_RNA": float(np.corrcoef(Q, R)[0, 1])}
    print(f"Distilled student {VAR.upper()} ({ENC}) | {name} {len(t)} patients, {int(e.sum())} deaths\n\n"
          f"=== {name}, frozen student applied once ===")
    for mod in MODELS:
        print(f"  Model {mod:2s}: Harrell C {res['C'][mod]:.4f}")
    for a, b, lab in COMPARE:
        res[lab] = {"diff": res["C"][b] - res["C"][a], "ci95": p.boot_diff(t, e, lp[a], lp[b])}
        print(f"  {lab:14s} {res[lab]['diff']:+.4f} [{res[lab]['ci95'][0]:+.4f}, {res[lab]['ci95'][1]:+.4f}]")
    print(f"  r(student RNA head, true RNA score): {res['r_RNAhead_RNA']:.3f}")
    from lifelines import CoxPHFitter
    for lab, ref in (("student_HR_per_SD_clinical_adjusted", "A"), ("student_HR_per_SD_clinical_RNA_adjusted", "B")):
        cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "lp": lp[ref], "student": S}), "T", "E")
        res[lab] = {"HR": float(np.exp(cph.params_["student"])),
                    "ci95": [float(x) for x in np.exp(cph.confidence_intervals_.loc["student"])]}
        print(f"  student score, HR per SD adjusted for {'clinical' if ref == 'A' else 'clinical + RNA'}: "
              f"{res[lab]['HR']:.2f} [{res[lab]['ci95'][0]:.2f}, {res[lab]['ci95'][1]:.2f}]")
    if not p.REV:
        cab = abmil_C(f"abmil_cptac_test_{ENC}.json")
        if cab is not None:
            res["plain_ABMIL_C"] = cab
            print(f"  plain ABMIL (model C): C {cab:.4f} | student K {res['C']['K']:.4f} (K - C {res['C']['K'] - cab:+.4f}, descriptive)")
    dev = json.load(open(DEVJ))
    lo, tp = dev["K-A (primary)"]["ci95"][0], res["K-A (primary)"]["diff"]
    res["decision"] = ("SUPPORTED: the distilled slide-only score adds to clinical" if lo > 0 and tp > 0 else
                       "SUGGESTED, NOT CONFIRMED: development positive, test not" if lo > 0 else
                       "NOT SUPPORTED: development interval includes zero")
    res["replaces_RNA"] = bool(res["C"]["K"] >= res["C"]["B"])
    print(f"\n=== PRE-SPECIFIED DECISION (K vs A) ===\n  {res['decision']}\n"
          f"  slide-only student matches RNA in the test cohort (K >= B): {'yes' if res['replaces_RNA'] else 'no'}")
    json.dump(res, open(TESTJ, "w"), indent=2, default=float)
    print(f"saved {TESTJ}")


if __name__ == "__main__":
    {"develop": develop, "test": test}[MODE]()
