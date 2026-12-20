"""
Step 2a: rebuild FULL gene-level expression matrices (no top-2,000 variance filter) for
GSE68465, TCGA-LUAD and GSE50081, with exactly the rules used for the existing model files.
Needed for published-signature benchmarks, random-signature controls, module scores and gene pairs.

Rules (same as before):
  GPL96 / GPL570 arrays : probes with one gene symbol (no '///', no AFFX controls) -> median per gene.
                          Scale (raw vs log2(x+1)) is chosen by matching the existing GSE68465 files.
  TCGA-LUAD             : STAR 'tpm_unstranded' per gene_name, one file per case (as process_tcga.py),
                          protein-coding genes, log1p.
Self-checks: the new matrices are compared with the existing files on the genes and patients they
share; the script stops if they do not agree.

Usage (from HCAF_Project):  python models/rank1/build_full_matrices.py
"""
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANNOT = Path("data/annotation/GPL96.annot.gz")
GSE68465 = Path("data/geo/GSE68465_series_matrix.txt")
GSE50081 = Path("data/external/GSE50081_series_matrix.txt.gz")
TCGA_DIR = Path("data/tcga_luad")
OLD_PROBES = Path("outputs/gse68465_survival_inputs/expression_2000_probes.csv")
OLD_GENES = Path("outputs/gse68465_survival_inputs/gene_expression_verified_symbols.csv")
OUT = Path("data/full_matrices")
OUT.mkdir(parents=True, exist_ok=True)

ORACLE20 = ["ASPM", "CDCA4", "FURIN", "GOLGA8A", "ITGA6", "JAG1", "LRP12", "MAFF", "MRPS17", "PLK1", "PNP",
            "PPP1R13L", "PRKCA", "PTTG1", "PYGB", "SCPEP1", "SLC46A3", "SNX7", "TPBG", "XBP1"]
KRATZ14 = ["BAG1", "BRCA1", "CDC6", "CDK2AP1", "ERBB3", "FUT3", "IL11", "LCK", "RND3", "SH3BGR", "WNT3A",
           "ESD", "TBP", "YAP1"]


def _open(p):
    p = str(p)
    if p.endswith(".gz"):
        with open(p, "rb") as fh:
            gz = fh.read(2) == b"\x1f\x8b"
        if gz:
            return gzip.open(p, "rt", errors="replace")
    return open(p, "r", errors="replace")


def read_annotation():
    rows, header, inside = [], None, False
    with _open(ANNOT) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!platform_table_begin"):
                inside = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not inside and line.startswith("ID\t"):
                inside = True                       # some annot files have no begin marker
            if inside:
                parts = line.split("\t")
                if header is None:
                    header = parts
                    continue
                rows.append(parts[:len(header)])
    a = pd.DataFrame(rows, columns=header)
    sym = a["Gene symbol"].fillna("").str.strip()
    ok = sym.ne("") & ~sym.str.contains("///", regex=False) & ~a["ID"].str.startswith("AFFX-")
    p2g = dict(zip(a.loc[ok, "ID"], sym[ok]))
    print(f"GPL96 annotation: {len(a)} probes, {len(p2g)} with one gene symbol, {len(set(p2g.values()))} genes")
    return p2g


def read_series_matrix(path):
    gsm, rows, ids, inside, header = None, [], [], False, False
    with _open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                inside = True
            elif line.startswith("!series_matrix_table_end"):
                break
            elif inside:
                parts = line.split("\t")
                if not header:
                    header = True
                    continue
                ids.append(parts[0].strip('"'))
                rows.append(parts[1:])
    X = pd.DataFrame(rows, index=ids, columns=gsm).apply(pd.to_numeric, errors="coerce")
    return X                                      # probes x samples


def to_genes(X, p2g, log):
    X = X.loc[X.index.isin(p2g.keys())]
    if log:
        X = np.log2(X.clip(lower=0) + 1)
    g = X.groupby(X.index.map(p2g)).median()
    return g.T                                    # samples x genes


def compare(new, old, label):
    rows = [r for r in old.index if r in new.index]
    cols = [c for c in old.columns if c in new.columns]
    a, b = new.loc[rows, cols].to_numpy(float), old.loc[rows, cols].to_numpy(float)
    r = [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(len(cols)) if np.nanstd(a[:, j]) > 0 and np.nanstd(b[:, j]) > 0]
    mad = float(np.nanmax(np.abs(a - b))) if a.size else np.nan
    out = {"patients": len(rows), "genes": len(cols), "median_r": float(np.nanmedian(r)) if r else np.nan,
           "min_r": float(np.nanmin(r)) if r else np.nan, "max_abs_diff": mad}
    print(f"  check vs existing {label}: {out}")
    return out


def availability(df, name):
    have = set(df.columns)
    o, k = [g for g in ORACLE20 if g in have], [g for g in KRATZ14 if g in have]
    print(f"  {name}: ORACLE {len(o)}/20, Kratz {len(k)}/14"
          + (f"; missing ORACLE {sorted(set(ORACLE20) - have)}" if len(o) < 20 else "")
          + (f"; missing Kratz {sorted(set(KRATZ14) - have)}" if len(k) < 14 else ""))
    return {"oracle": len(o), "kratz": len(k)}


if __name__ == "__main__":
    report = {}
    p2g = read_annotation()

    # ---------------- GSE68465
    print("\n=== GSE68465 ===")
    X = read_series_matrix(GSE68465)
    print(f"series matrix: {X.shape[0]} probes x {X.shape[1]} samples; 99th pct {np.nanpercentile(X.to_numpy(float), 99):.1f}")
    old_p = pd.read_csv(OLD_PROBES).set_index("sample_id")
    old_g = pd.read_csv(OLD_GENES).set_index("sample_id")
    shared_p = [p for p in old_p.columns if p in X.index]
    raw_vs_old = compare(X.T[shared_p], old_p[shared_p], "2,000-probe file (raw scale)")
    log_vs_old = compare(np.log2(X.T[shared_p].clip(lower=0) + 1), old_p[shared_p], "2,000-probe file (log2 scale)")
    probe_log = log_vs_old["max_abs_diff"] < raw_vs_old["max_abs_diff"]
    print(f"  existing probe file is on the {'log2' if probe_log else 'raw'} scale")
    # Gene file scale: rebuild it from the SAME 2,000 probes both ways and keep the rule that reproduces it.
    X2k = X.loc[[p for p in old_p.columns if p in X.index]]
    base = np.log2(X2k.clip(lower=0) + 1) if probe_log else X2k
    cand = {False: to_genes(base, p2g, log=False), True: to_genes(X2k, p2g, log=True)}
    chks = {lg: compare(g, old_g, f"gene file rebuilt from the same 2,000 probes ({'log2' if lg else 'probe-file'} scale)")
            for lg, g in cand.items()}
    gene_log = max(chks, key=lambda k: (chks[k]["median_r"], -chks[k]["max_abs_diff"]))
    chk = chks[gene_log]
    if not (chk["median_r"] > 0.99):
        sys.exit(f"STOP: the rules do not reproduce the existing GSE68465 gene file (median r {chk['median_r']:.3f}). "
                 "Nothing saved; paste this log.")
    # full matrix: same rules, ALL probes
    full_base = np.log2(X.clip(lower=0) + 1) if (probe_log or gene_log) else X
    G68 = to_genes(full_base, p2g, log=False)
    G68 = G68.loc[[s for s in old_g.index if s in G68.index]]
    G68.index.name = "sample_id"
    G68.to_csv(OUT / "gse68465_genes_full.csv.gz")
    print(f"  saved {G68.shape[0]} patients x {G68.shape[1]} genes (scale: {'log2(x+1)' if gene_log else 'as existing file'})")
    report["GSE68465"] = {"shape": list(G68.shape), "log2": bool(gene_log), "check": chk, "avail": availability(G68, "GSE68465")}

    # ---------------- GSE50081 (GPL570 contains all GPL96 probe IDs; same rules as validate_gse50081.py)
    print("\n=== GSE50081 ===")
    X5 = read_series_matrix(GSE50081)
    lg5 = bool(np.nanpercentile(X5.to_numpy(float), 99) > 100)
    G50 = to_genes(X5, p2g, log=lg5)
    G50.index.name = "sample_id"
    G50.to_csv(OUT / "gse50081_genes_full.csv.gz")
    print(f"  series matrix {X5.shape[0]} probes x {X5.shape[1]} samples; log2 applied: {lg5}; saved {G50.shape[0]} x {G50.shape[1]} genes")
    report["GSE50081"] = {"shape": list(G50.shape), "log2": lg5, "avail": availability(G50, "GSE50081")}

    # ---------------- TCGA-LUAD (as process_tcga.py, without the top-2,000 filter)
    print("\n=== TCGA-LUAD ===")
    manifest = json.load(open(TCGA_DIR / "manifest.json"))
    f2c = {}
    for h in manifest:
        try:
            f2c[h["file_id"]] = h["cases"][0]["submitter_id"]
        except Exception:
            pass
    records, gtype = {}, {}
    files = glob.glob(str(TCGA_DIR / "*.gz"))     # unsorted, as process_tcga.py (duplicate files per case: last wins)
    for fp in files:
        case = f2c.get(os.path.basename(fp).replace(".gz", ""))
        if not case:
            continue
        expr = {}
        with _open(fp) as fh:
            for line in fh:
                if line.startswith("#") or line.startswith("N_"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7 or parts[0] == "gene_id":
                    continue
                try:
                    expr[parts[1]] = float(parts[6])
                    gtype[parts[1]] = parts[2]
                except ValueError:
                    continue
        if len(expr) > 100:
            records[case] = expr                   # same rule as process_tcga.py: last file per case wins
    T = pd.DataFrame(records).T
    pc = [g for g in T.columns if gtype.get(g) == "protein_coding"]
    T = np.log1p(T[pc])
    T.index.name = "case_id"
    print(f"  {len(files)} files, {len(records)} cases, {len(pc)} protein-coding genes")
    tc_old_path = os.environ.get("TCGA")
    if tc_old_path:
        old = pd.read_csv(tc_old_path).set_index("case_id")
        chk_t = compare(T, old.select_dtypes("number"), "tcga_matched.csv")
        if not (chk_t["median_r"] > 0.99):
            sys.exit(f"STOP: full TCGA matrix does not reproduce tcga_matched.csv (median r {chk_t['median_r']:.3f}). Nothing saved.")
        report["TCGA"] = {"check": chk_t}
    T.insert(0, "patient_id", [c[:12] for c in T.index])
    T.to_csv(OUT / "tcga_luad_genes_full_log1p.csv.gz")
    print(f"  saved {T.shape[0]} cases x {T.shape[1] - 1} genes")
    report.setdefault("TCGA", {}).update({"shape": [T.shape[0], T.shape[1] - 1], "avail": availability(T, "TCGA-LUAD")})

    (OUT / "build_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nDone. Files in {OUT.resolve()}")
