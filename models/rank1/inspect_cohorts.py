"""
Inspect candidate external lung adenocarcinoma cohorts from GEO series-matrix files.

For each cohort: platform, sample count, every clinical field with example values and counts,
overlap with the 2,000 GPL96 probes used by the GSE68465 model, and a saved clinical table.
Reads only the files; no modelling.

Usage (from HCAF_Project, after downloading the *_series_matrix.txt.gz files to data/external/):
    python models/rank1/inspect_cohorts.py GSE50081 GSE31210 GSE72094
"""
import gzip
import re
import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd

EXT = Path("data/external")
PROBES_FILE = Path("outputs/gse68465_survival_inputs/expression_2000_probes.csv")


def parse_matrix(path):
    meta, chars, gsm, probes = OrderedDict(), [], None, []
    in_table = header_seen = False
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                if not header_seen:
                    header_seen = True
                    continue
                probes.append(line.split("\t", 1)[0].strip('"'))
                continue
            parts = [p.strip('"') for p in line.split("\t")]
            key, vals = parts[0], parts[1:]
            if key == "!Sample_geo_accession":
                gsm = vals
            elif key == "!Sample_characteristics_ch1":
                chars.append(vals)
            elif key in ("!Series_title", "!Series_platform_id", "!Series_pubmed_id"):
                meta[key[8:]] = vals[0] if vals else ""
            elif key in ("!Sample_source_name_ch1", "!Sample_title"):
                chars.append([f"{key[8:]}: {v}" for v in vals])
    rows = [OrderedDict() for _ in gsm]
    for line_vals in chars:
        for i, v in enumerate(line_vals):
            if ":" in v:
                k, val = v.split(":", 1)
                rows[i][k.strip().lower()] = val.strip()
    clin = pd.DataFrame(rows)
    clin.insert(0, "sample_id", gsm)
    return meta, clin, probes


def describe(name, meta, clin, probes, model_probes):
    print(f"\n{'=' * 70}\n{name}: {meta.get('title', '')}")
    print(f"platform {meta.get('platform_id', '?')} | pubmed {meta.get('pubmed_id', '?')} | samples {len(clin)} | probes {len(probes)}")
    if model_probes:
        hit = len(set(model_probes) & set(probes))
        print(f"overlap with the 2,000 GSE68465 (GPL96) probes: {hit} / {len(model_probes)}")
    for col in clin.columns[1:]:
        s = clin[col].replace("", pd.NA).dropna()
        nun = s.nunique()
        if nun <= 12:
            print(f"  [{col}] n={len(s)}: {s.value_counts().to_dict()}")
        else:
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().mean() > 0.8:
                print(f"  [{col}] n={len(s)} numeric: min {num.min():.1f}, median {num.median():.1f}, max {num.max():.1f}")
            else:
                print(f"  [{col}] n={len(s)}, {nun} distinct, e.g. {list(s.unique()[:4])}")


if __name__ == "__main__":
    model_probes = []
    if PROBES_FILE.exists():
        model_probes = [c for c in pd.read_csv(PROBES_FILE, nrows=0).columns if c != "sample_id"]
    for gse in sys.argv[1:]:
        path = EXT / f"{gse}_series_matrix.txt.gz"
        if not path.exists():
            print(f"\n{gse}: file not found at {path}")
            continue
        meta, clin, probes = parse_matrix(path)
        clin.to_csv(EXT / f"{gse}_clinical_raw.csv", index=False)
        describe(gse, meta, clin, probes, model_probes)
    print("\nClinical tables saved to", EXT.resolve())
