"""
Paper 2 feasibility: how many lung adenocarcinoma patients have H&E slides + RNA-seq + survival (+ stage)?

Sources (public, no login):
  GDC API (api.gdc.cancer.gov)   -> TCGA-LUAD and CPTAC-3 lung adenocarcinoma: clinical, RNA-seq files, TCGA slides
  IDC index (pip install idc-index) -> slide availability in TCGA-LUAD and CPTAC-LUAD (Imaging Data Commons)
Output: printed table + outputs/feasibility_multimodal/<cohort>_cases.csv (one row per patient)

Needs internet. Usage:  python feasibility_multimodal.py
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/feasibility_multimodal")
OUT.mkdir(parents=True, exist_ok=True)
GDC = "https://api.gdc.cancer.gov"


def gdc(endpoint, filters, fields, size=20000):
    body = json.dumps({"filters": filters, "fields": ",".join(fields), "format": "JSON", "size": str(size)}).encode()
    req = urllib.request.Request(f"{GDC}/{endpoint}", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["data"]["hits"]


def f_in(field, values):
    return {"op": "in", "content": {"field": field, "value": values}}


def f_and(*parts):
    return {"op": "and", "content": list(parts)}


COHORTS = {
    "TCGA-LUAD": [f_in("project.project_id", ["TCGA-LUAD"])],
    "CPTAC-LUAD": [f_in("project.project_id", ["CPTAC-3"]), f_in("primary_site", ["Bronchus and lung"]),
                   f_in("disease_type", ["Adenomas and Adenocarcinomas"])],
}
CASE_FIELDS = ["submitter_id", "demographic.vital_status", "demographic.days_to_death",
               "diagnoses.days_to_last_follow_up", "diagnoses.ajcc_pathologic_stage", "diagnoses.primary_diagnosis",
               "diagnoses.age_at_diagnosis", "follow_ups.days_to_follow_up", "demographic.gender"]


def first(lst, key):
    for d in lst or []:
        v = d.get(key)
        if v not in (None, "", "Not Reported", "not reported", "Unknown"):
            return v
    return None


def stage_group(s):
    s = str(s or "").upper().replace("STAGE", "").strip()
    for g, p in ((4, "IV"), (3, "III"), (2, "II"), (1, "I")):
        if s.startswith(p):
            return g
    return np.nan


def clinical(name, filt):
    rows = []
    for h in gdc("cases", f_and(*filt), CASE_FIELDS):
        dem, dx, fu = h.get("demographic") or {}, h.get("diagnoses") or [], h.get("follow_ups") or []
        last = [x for x in [first(dx, "days_to_last_follow_up")] + [f.get("days_to_follow_up") for f in fu] if x is not None]
        dead = str(dem.get("vital_status", "")).lower() == "dead"
        t = dem.get("days_to_death") if dead else (max(last) if last else None)
        if dead and t is None and last:
            t = max(last)
        rows.append({"patient": h["submitter_id"], "dead": int(dead) if dem.get("vital_status") else np.nan,
                     "time_days": t, "stage": stage_group(first(dx, "ajcc_pathologic_stage")),
                     "primary_dx": first(dx, "primary_diagnosis"), "age_days": first(dx, "age_at_diagnosis"),
                     "sex": dem.get("gender")})
    d = pd.DataFrame(rows)
    d["survival_ok"] = d["time_days"].notna() & (pd.to_numeric(d["time_days"], errors="coerce") > 0) & d["dead"].notna()
    return d


def patients_with_files(filt, extra):
    hits = gdc("files", f_and(*[{"op": f["op"], "content": {"field": "cases." + f["content"]["field"], "value": f["content"]["value"]}}
                                for f in filt], *extra), ["cases.submitter_id"])
    return {c["submitter_id"] for h in hits for c in h.get("cases", [])}


RNA = [f_in("data_type", ["Gene Expression Quantification"]), f_in("analysis.workflow_type", ["STAR - Counts"])]
SLIDE_GDC = [f_in("data_type", ["Slide Image"]), f_in("experimental_strategy", ["Diagnostic Slide"])]


def idc_slides():
    try:
        from idc_index import IDCClient
        c = IDCClient()
        c.fetch_index("sm_index")
        q = """SELECT i.collection_id, i.PatientID, COUNT(*) AS n_slides,
                      MAX(CASE WHEN array_to_string(s.embeddingMedium_CodeMeaning, ',') LIKE '%Paraffin%' THEN 1 ELSE 0 END) AS ffpe
               FROM index i JOIN sm_index s USING (SeriesInstanceUID)
               WHERE i.collection_id IN ('tcga_luad','cptac_luad')
                 AND s.primaryAnatomicStructureModifier_CodeMeaning = 'Neoplasm, Primary'
               GROUP BY 1, 2"""
        return c.sql_query(q)
    except Exception as ex:
        print(f"  IDC index not available ({ex!r}); install with: pip install idc-index")
        return None


if __name__ == "__main__":
    idc = idc_slides()
    summary = []
    for name, filt in COHORTS.items():
        try:
            d = clinical(name, filt)
        except Exception as ex:
            sys.exit(f"Cannot reach the GDC API ({ex!r}). Run this on a computer with internet access.")
        if name == "CPTAC-LUAD":
            d = d[d["primary_dx"].fillna("").str.contains("denocarcinoma")]
        rna = patients_with_files(filt, RNA)
        d["rna"] = d["patient"].isin(rna)
        if name == "TCGA-LUAD":
            d["slide_gdc_ffpe"] = d["patient"].isin(patients_with_files(filt, SLIDE_GDC))
        if idc is not None:
            coll = "tcga_luad" if name == "TCGA-LUAD" else "cptac_luad"
            s = idc[idc["collection_id"] == coll]
            d["slide_idc"] = d["patient"].isin(set(s["PatientID"]))
            d["slide_idc_ffpe"] = d["patient"].isin(set(s.loc[s["ffpe"] == 1, "PatientID"]))
        slide_col = "slide_gdc_ffpe" if name == "TCGA-LUAD" else ("slide_idc" if "slide_idc" in d else None)
        d.to_csv(OUT / f"{name}_cases.csv", index=False)
        full = d["survival_ok"] & d["rna"] & (d[slide_col] if slide_col else False)
        t_mo = pd.to_numeric(d["time_days"], errors="coerce") / 30.4375
        alive = d["survival_ok"] & (d["dead"] == 0)
        r = {"cohort": name, "patients": len(d), "with_survival": int(d["survival_ok"].sum()),
             "deaths": int((d["survival_ok"] & (d["dead"] == 1)).sum()), "with_RNA": int(d["rna"].sum()),
             "with_slide": int(d[slide_col].sum()) if slide_col else None,
             "slide+RNA+survival": int(full.sum()), "deaths_in_that": int((full & (d["dead"] == 1)).sum()),
             "stage_I/II/III/IV_in_that": "/".join(str(int(((d["stage"] == g) & full).sum())) for g in (1, 2, 3, 4)),
             "median_FU_alive_months": round(float(t_mo[alive].median()), 1) if alive.any() else None}
        summary.append(r)
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== MULTIMODAL FEASIBILITY (lung adenocarcinoma) ===")
    print(S.to_string(index=False))
    print("\nRule of thumb: a usable external test cohort needs >= 100 events for a stable C-index difference;\n"
          ">= 50 events is a minimum for an exploratory test.")
    print(f"\nPer-patient tables saved in {OUT.resolve()}")
