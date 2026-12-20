import os, glob, json
import numpy as np
import pandas as pd

TCGA_DIR = os.path.expanduser("~/Lungdiagnosis/HCAF_Project/data/tcga_luad")
OUT_CSV = os.path.expanduser(
    "~/Lungdiagnosis/HCAF_Project/features/genomics/tcga_features.csv")
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

with open(os.path.join(TCGA_DIR, "manifest.json")) as f:
    manifest = json.load(f)

file_id_to_case = {}
for h in manifest:
    fid = h["file_id"]
    try:
        case_id = h["cases"][0]["submitter_id"]
        file_id_to_case[fid] = case_id
    except:
        pass

print(f"Manifest: {len(file_id_to_case)} mappings")

records = {}
gz_files = glob.glob(os.path.join(TCGA_DIR, "*.gz"))
print(f"Found {len(gz_files)} files")

for fpath in gz_files:
    fid = os.path.basename(fpath).replace(".gz", "")
    case_id = file_id_to_case.get(fid)
    if not case_id:
        continue
    try:
        expr = {}
        with open(fpath, 'r') as f:
            for line in f:
                if line.startswith('#') or line.startswith('N_'):
                    continue
                parts = line.strip().split('\t')
                if len(parts) < 7: continue
                if parts[0] == 'gene_id': continue  # header
                gene = parts[1]  # gene_name
                try:
                    tpm = float(parts[6])  # tpm_unstranded
                    expr[gene] = tpm
                except:
                    continue
        if len(expr) > 100:
            records[case_id] = expr
    except Exception as e:
        continue

print(f"Parsed {len(records)} samples")

if records:
    df = pd.DataFrame(records).T
    df.index.name = "case_id"

    # Keep top 2000 most variable genes
    top_genes = df.var(axis=0).nlargest(2000).index
    df = df[top_genes]

    # Log1p transform
    df = np.log1p(df)

    df.to_csv(OUT_CSV)
    print(f"Saved: {OUT_CSV}")
    print(f"Shape: {df.shape}")
    print(f"Sample cases: {list(df.index[:3])}")
else:
    print("No records parsed")
