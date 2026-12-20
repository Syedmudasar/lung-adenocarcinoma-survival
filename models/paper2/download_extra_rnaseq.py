"""
Download three additional RNA-seq cohorts for external validation of the frozen Part A module score, then INSPECT them
(file formats, gene identifiers, clinical coding) before any analysis is written. Run on the LOGIN node (internet).
  GSE81089  Uppsala NSCLC RNA-seq (GEO): series matrix + FPKM (cufflinks) + read counts
  luad_oncosg_2020  Lung adenocarcinoma, OncoSG, Singapore (cBioPortal datahub tarball)
  luad_cas_2020     Lung adenocarcinoma, CAS, China (cBioPortal datahub tarball)
Output: data/extra_rnaseq/<cohort>/... and a printed inspection report.
Usage:  python models/paper2/download_extra_rnaseq.py
"""
import gzip
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/extra_rnaseq")
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research download)"}


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"  downloading {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    print(f"  saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def head(path, n=3, ncol=7):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            print("    | " + "\t".join(line.rstrip("\n").split("\t")[:ncol])[:220])


# ------------------------------------------------------------------ GSE81089
print("=" * 100 + "\nGSE81089\n" + "=" * 100)
g = OUT / "GSE81089"
g.mkdir(exist_ok=True)
base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81089"
mat = fetch(f"{base}/matrix/GSE81089_series_matrix.txt.gz", g / "GSE81089_series_matrix.txt.gz")
fpkm = fetch(f"{base}/suppl/GSE81089_FPKM_cufflinks.tsv.gz", g / "GSE81089_FPKM_cufflinks.tsv.gz")
cnt = fetch(f"{base}/suppl/GSE81089_readcounts_featurecounts.tsv.gz", g / "GSE81089_readcounts_featurecounts.tsv.gz")
txt = gzip.open(mat, "rt", errors="replace").read().splitlines()
print("\n  series text that may define the codes:")
for line in txt:
    if line.startswith(("!Series_summary", "!Series_overall_design")):
        print("    " + line[:1500])
fields, titles = {}, []
for line in txt:
    if line.startswith("!Sample_title"):
        titles = [v.strip('"') for v in line.split("\t")[1:]]
    if line.startswith("!Sample_characteristics_ch1"):
        vals = [v.strip('"') for v in line.split("\t")[1:]]
        key = next((v.split(":", 1)[0].strip() for v in vals if ":" in v), None)
        if key:
            fields[key] = [v.split(":", 1)[1].strip() if ":" in v else "" for v in vals]
clin = pd.DataFrame(fields, index=titles)
clin.to_csv(g / "GSE81089_clinical_raw.csv")
print(f"\n  clinical table: {clin.shape} -> {g / 'GSE81089_clinical_raw.csv'}")
print("  FPKM file head:")
head(fpkm)
print("  read-count file head:")
head(cnt)
# Ensembl -> HGNC symbol (official HGNC table), tumour columns only, log2(FPKM + 1)
hg = None
for u in ("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
          "https://ftp.ebi.ac.uk/pub/databases/genenames/hgnc/tsv/hgnc_complete_set.txt"):
    try:
        hg = fetch(u, OUT / "hgnc_complete_set.txt")
        break
    except Exception as ex:
        print(f"  HGNC source failed ({ex!r}), trying next")
H = pd.read_csv(hg, sep="\t", usecols=["symbol", "ensembl_gene_id"], dtype=str).dropna()
ens2sym = dict(zip(H["ensembl_gene_id"], H["symbol"]))
E = pd.read_csv(fpkm, sep="\t", index_col=0)
E.columns = [re.sub(r"_.*$", "", c) for c in E.columns]           # L608T_2122 -> L608T, L771T_1 -> L771T
E.index = E.index.str.replace(r"\.\d+$", "", regex=True)
sym = E.index.map(ens2sym)
print(f"\n  FPKM {E.shape}: {sym.notna().sum()} of {len(sym)} Ensembl ids mapped to HGNC symbols")
L = np.log2(E[sym.notna()].astype(float) + 1)
L.index = sym[sym.notna()]
L = L.iloc[np.argsort(-L.mean(axis=1).to_numpy(), kind="stable")]   # duplicated symbols: keep the highest-expressed id
L = L[~L.index.duplicated()]
tum = [c for c in L.columns if c in clin.index and c.endswith("T")]
L[tum].to_csv(g / "GSE81089_log2fpkm_symbol.csv.gz")
print(f"  saved {g / 'GSE81089_log2fpkm_symbol.csv.gz'}: {L.shape[0]} genes x {len(tum)} tumours")
markers = ["NKX2-1", "NAPSA", "SFTPB", "KRT5", "TP63", "SOX2"]
tab = L.loc[[m for m in markers if m in L.index], tum].T.join(clin["histology"]).groupby("histology").mean().round(2)
print("\n  mean log2(FPKM+1) of marker genes by histology code (expect 2 = adenocarcinoma: high NKX2-1/NAPSA/SFTPB):")
print(tab.to_string())
ac = clin.loc[tum][clin.loc[tum, "histology"] == "2"]
print(f"\n  adenocarcinoma tumours: {len(ac)} | stage codes {ac['stage tnm'].value_counts().sort_index().to_dict()} | "
      f"deaths {int((ac['dead'] == '1').sum())}")

# ------------------------------------------------------------------ cBioPortal studies
for sid in ("luad_oncosg_2020", "luad_cas_2020"):
    print("\n" + "=" * 100 + f"\n{sid}\n" + "=" * 100)
    d = OUT / sid
    d.mkdir(exist_ok=True)
    tgz = None
    for u in (f"https://datahub.assets.cbioportal.org/{sid}.tar.gz", f"https://cbioportal-datahub.s3.amazonaws.com/{sid}.tar.gz"):
        try:
            tgz = fetch(u, d / f"{sid}.tar.gz")
            break
        except Exception as ex:
            print(f"  failed ({ex!r})")
            (d / f"{sid}.tar.gz").unlink(missing_ok=True)
    if tgz is not None:
        with tarfile.open(tgz) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and re.search(r"(clinical|mrna|rna_seq|meta_study)", m.name, re.I)]
            for m in members:
                target = d / Path(m.name).name
                if not target.exists():
                    with tf.extractfile(m) as src, open(target, "wb") as dst:
                        dst.write(src.read())
    else:                                                          # fallback: the datahub GitHub repository (LFS media)
        import json
        print("  falling back to the cBioPortal datahub GitHub repository")
        items = json.loads(urllib.request.urlopen(urllib.request.Request(
            f"https://api.github.com/repos/cBioPortal/datahub/contents/public/{sid}", headers=UA), timeout=120).read())
        for it in items:
            if it["type"] == "file" and re.search(r"(clinical|mrna|rna_seq|meta_study)", it["name"], re.I):
                fetch(f"https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{sid}/{it['name']}",
                      d / it["name"])
    for f in sorted(d.glob("*.txt")):
        print(f"\n  {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
        head(f, n=6 if "clinical" in f.name else 3, ncol=12 if "clinical" in f.name else 6)
    for f in d.glob("data_clinical_*.txt"):
        df = pd.read_csv(f, sep="\t", comment="#")
        for col in df.columns:
            if re.search(r"STAGE|OS_|DFS_|HISTOLOG|SMOK|SEX|AGE|ONCOTREE|SAMPLE_TYPE|TISSUE", col, re.I):
                vc = df[col].value_counts(dropna=False)
                print(f"    {f.name}:{col}: " + (str(vc.head(10).to_dict()) if len(vc) <= 25 else f"{len(vc)} values, e.g. {list(vc.index[:6])}"))
print("\nDone. Send the whole output (also saved in logs/download_extra_rnaseq.txt).")
