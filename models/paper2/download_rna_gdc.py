"""
Part B: RNA-seq for the slide cohorts, from one pipeline for both (GDC STAR - Counts, GENCODE v36).
  TCGA-LUAD and CPTAC-3 lung adenocarcinoma, eligible patients only (outputs/feasibility_multimodal/<cohort>_cases.csv).
  Per file: protein-coding genes, tpm_unstranded -> log2(TPM + 1); duplicate gene names averaged;
  several primary-tumour aliquots of one patient averaged.
Output: data/rna_gdc/<cohort>_log2tpm.csv.gz  (rows = patients, columns = gene symbols)
        data/rna_gdc/<cohort>_files.csv       (which GDC file was used for which patient)
Raw files are kept in data/rna_gdc/raw/ ; finished downloads are skipped on a rerun.

Usage (login node, internet needed):  python models/paper2/download_rna_gdc.py
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

GDC = "https://api.gdc.cancer.gov"
FEAS = Path("outputs/feasibility_multimodal")
OUT = Path("data/rna_gdc")
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
COHORTS = {"TCGA-LUAD": ["TCGA-LUAD"], "CPTAC-LUAD": ["CPTAC-3"]}


def gdc_files(projects):
    flt = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
        {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
        {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
        {"op": "in", "content": {"field": "cases.samples.sample_type", "value": ["Primary Tumor"]}}]}
    body = json.dumps({"filters": flt, "fields": "file_id,file_name,cases.submitter_id,cases.samples.sample_type,"
                       "cases.samples.submitter_id", "format": "JSON", "size": "20000"}).encode()
    req = urllib.request.Request(f"{GDC}/files", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        hits = json.loads(r.read())["data"]["hits"]
    rows = []
    for h in hits:
        for c in h.get("cases", []):
            types = {s.get("sample_type") for s in c.get("samples", [])}
            if "Primary Tumor" in types:
                rows.append({"patient": c["submitter_id"], "file_id": h["file_id"], "file_name": h["file_name"]})
    return pd.DataFrame(rows).drop_duplicates()


def fetch(file_id):
    dest = RAW / f"{file_id}.tsv"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return True
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{GDC}/data/{file_id}", timeout=300) as r:
                data = r.read()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return True
        except Exception:
            time.sleep(5 * (attempt + 1))
    return False


def read_star(path):
    d = pd.read_csv(path, sep="\t", comment="#")
    d = d[d["gene_type"] == "protein_coding"]
    s = d.groupby("gene_name")["tpm_unstranded"].mean()
    return np.log2(s + 1.0)


if __name__ == "__main__":
    for name, projects in COHORTS.items():
        feas = pd.read_csv(FEAS / f"{name}_cases.csv")
        slide_col = "slide_gdc_ffpe" if name == "TCGA-LUAD" else "slide_idc"
        ok = feas["survival_ok"].astype(bool) & feas["rna"].astype(bool) & feas[slide_col].astype(bool)
        eligible = set(feas.loc[ok, "patient"])
        F = gdc_files(projects)
        F = F[F["patient"].isin(eligible)].reset_index(drop=True)
        print(f"{name}: {len(eligible)} eligible patients | {F['patient'].nunique()} with a primary-tumour STAR file | "
              f"{len(F)} files to fetch", flush=True)
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(fetch, F["file_id"]))
        F["downloaded"] = got
        print(f"  downloaded {sum(got)}/{len(F)} files" + ("" if all(got) else " - rerun to retry the rest"), flush=True)
        F.to_csv(OUT / f"{name}_files.csv", index=False)
        per_file = {fid: read_star(RAW / f"{fid}.tsv") for fid in F.loc[F["downloaded"], "file_id"]}
        M = pd.DataFrame(per_file).T
        M["patient"] = F.set_index("file_id").loc[M.index, "patient"].to_numpy()
        M = M.groupby("patient").mean()
        M.index.name = "patient"
        M.to_csv(OUT / f"{name}_log2tpm.csv.gz")
        missing = sorted(eligible - set(M.index))
        print(f"  matrix {M.shape[0]} patients x {M.shape[1]} genes; median log2(TPM+1) {np.nanmedian(M.to_numpy()):.2f}; "
              f"eligible without RNA file: {len(missing)} {missing[:5]}", flush=True)
    print(f"Saved in {OUT.resolve()}")
