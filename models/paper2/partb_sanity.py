"""
Part B sanity check (TCGA only, no survival outcome used): do the slide features carry biology?
  If H&E tile features (patient means) predict the RNA module scores and pathological stage under cross-validation,
  the slide pipeline is working and a null survival result reflects overlap with stage and RNA, not a broken input.
  - ridge regression from slide features (standardised, PCA 64) to each RNA module score: 5-fold CV correlation
  - logistic regression to stage II-IV vs I: 5-fold CV AUC
  - the same with features shuffled across patients (should give ~0 / 0.5)
Usage: python models/paper2/partb_sanity.py phikon
"""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0], "develop", sys.argv[1] if len(sys.argv) > 1 else "phikon"]
import partb_models as p
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

c, F, rna, flow = p.cohort("TCGA-LUAD", "tcga_luad")
fin = json.load(open("outputs/loco_pooled/final_pooled_models.json"))
mods = json.load(open("outputs/multicohort/frozen_models.json"))["modules"]
names = fin["P3"]["features"][4:]
common = [g for g in fin["P6"]["features"][4:] if g in rna.columns]
base = rna[common].mean(axis=1)
M = {m: (rna[[g for g in mods[m] if g in rna.columns]].mean(axis=1) - base).to_numpy() for m in names}
R, _ = p.rna_score(rna)
M["RNA risk score (Part A)"] = R
stage_late = (c["stage"].to_numpy() >= 2).astype(int)
rng = np.random.default_rng(0)
Fshuf = F[rng.permutation(len(F))]
kf = KFold(5, shuffle=True, random_state=0)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
reg = lambda: make_pipeline(StandardScaler(), PCA(64, random_state=0), RidgeCV(alphas=np.logspace(-2, 4, 13)))
clf = lambda: make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=0.05, max_iter=2000))
print(f"TCGA-LUAD: {len(c)} patients, slide features {F.shape[1]} ({p.ENC})\n")
print("Cross-validated prediction from slide features      real features   shuffled (null)")
for m, y in M.items():
    r_real = np.corrcoef(cross_val_predict(reg(), F, y, cv=kf), y)[0, 1]
    r_null = np.corrcoef(cross_val_predict(reg(), Fshuf, y, cv=kf), y)[0, 1]
    print(f"  {m:30s} correlation      {r_real:6.3f}          {r_null:6.3f}")
for lab, X in (("real", F), ("shuffled", Fshuf)):
    pr = cross_val_predict(clf(), X, stage_late, cv=skf, method="predict_proba")[:, 1]
    print(f"  stage II-IV vs I, AUC ({lab:8s})     {roc_auc_score(stage_late, pr):.3f}")
