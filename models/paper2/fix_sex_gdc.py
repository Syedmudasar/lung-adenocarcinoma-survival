"""
Data-retrieval correction (31 Oct 2026): GDC renamed demographic.gender to demographic.sex_at_birth, so the 'sex' column
of outputs/feasibility_multimodal/{TCGA-LUAD,CPTAC-LUAD}_cases.csv was empty and every Part B model ran without sex.
This script fills 'sex' from demographic.sex_at_birth (falling back to demographic.gender if present), keeps a backup of
the original files, and changes nothing else. Run on the LOGIN node:  python models/paper2/fix_sex_gdc.py
"""
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (research)"}
for name, project in (("TCGA-LUAD", "TCGA-LUAD"), ("CPTAC-LUAD", "CPTAC-3")):
    f = Path(f"outputs/feasibility_multimodal/{name}_cases.csv")
    bak = f.with_name(f"{name}_cases_before_sexfix.csv")
    if not bak.exists():
        shutil.copy2(f, bak)
    c = pd.read_csv(f)
    flt = {"op": "in", "content": {"field": "project.project_id", "value": [project]}}
    url = ("https://api.gdc.cancer.gov/cases?size=10000&format=json&fields=submitter_id,demographic.sex_at_birth,"
           "demographic.gender&filters=" + urllib.parse.quote(json.dumps(flt)))
    hits = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read())["data"]["hits"]
    sex = {}
    for h in hits:
        d = h.get("demographic") or {}
        v = str(d.get("sex_at_birth") or d.get("gender") or "").strip().lower()
        if v in ("female", "male"):
            sex[h["submitter_id"]] = v
    before = c["sex"].astype(str).str.lower().isin(["female", "male"]).sum()
    c["sex"] = c["patient"].map(sex)
    c.to_csv(f, index=False)
    print(f"{name}: GDC returned sex for {len(sex)} cases | file now: {c['sex'].value_counts(dropna=False).to_dict()} "
          f"(valid before: {before}) | backup: {bak}")
print("Done. Re-run the Part B chain next.")
