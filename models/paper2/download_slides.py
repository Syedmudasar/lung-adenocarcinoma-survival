"""
Paper 2: download the H&E tumour slides of the eligible patients (slide + RNA + survival) from the
Imaging Data Commons (public, no login; DICOM whole-slide images), using s5cmd directly (parallel, resumable).
  TCGA-LUAD : FFPE diagnostic tumour slides (frozen sections excluded)
  CPTAC-LUAD: primary-tumour slides (normal-tissue slides excluded)
Patients come from outputs/feasibility_multimodal/<cohort>_cases.csv.
Slides go to data/slides/<collection>/<PatientID>/<SeriesInstanceUID>/ ; a manifest is written first.
A patient is marked done (data/slides/_done/) only when every one of its slides is complete on disk (size check).
Resumable: run the same command again; complete files are skipped (--if-size-differ).

Usage (login node, internet needed):
  python models/paper2/download_slides.py                       # dry run: counts and size only
  python models/paper2/download_slides.py --go                  # download (Amazon copy)
  python models/paper2/download_slides.py --go --gcs            # download (Google copy, sometimes faster from Asia)
  options: --workers 64 (parallel file transfers), --chunk 25 (patients per round)
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from idc_index import IDCClient

FEAS = Path("outputs/feasibility_multimodal")
DEST = Path("data/slides")
DONE = DEST / "_done"
DEST.mkdir(parents=True, exist_ok=True)
DONE.mkdir(parents=True, exist_ok=True)
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d

c = IDCClient()
c.fetch_index("sm_index")
q = """SELECT i.collection_id, i.PatientID, i.SeriesInstanceUID, i.series_size_MB, i.instanceCount, i.series_aws_url,
              array_to_string(s.embeddingMedium_CodeMeaning, ',') AS embedding,
              s.ObjectiveLensPower AS magnification
       FROM index i JOIN sm_index s USING (SeriesInstanceUID)
       WHERE i.collection_id IN ('tcga_luad', 'cptac_luad')
         AND s.primaryAnatomicStructureModifier_CodeMeaning = 'Neoplasm, Primary'"""
S = c.sql_query(q)
S = S[(S["collection_id"] == "cptac_luad") | S["embedding"].str.contains("Paraffin", na=False)]
eligible = {}
for name, coll in (("TCGA-LUAD", "tcga_luad"), ("CPTAC-LUAD", "cptac_luad")):
    d = pd.read_csv(FEAS / f"{name}_cases.csv")
    slide_col = "slide_gdc_ffpe" if name == "TCGA-LUAD" else "slide_idc"
    ok = d["survival_ok"].astype(bool) & d["rna"].astype(bool) & d[slide_col].astype(bool)
    eligible[coll] = set(d.loc[ok, "patient"])
S = S[[pid in eligible[col] for col, pid in zip(S["collection_id"], S["PatientID"])]].reset_index(drop=True)
S["dir"] = [str(DEST / r.collection_id / r.PatientID / r.SeriesInstanceUID) for r in S.itertuples()]
S.drop(columns=["series_aws_url"]).to_csv(DEST / "manifest.csv", index=False)


def on_disk_mb(p):
    p = Path(p)
    return sum(f.stat().st_size for f in p.glob("*") if f.is_file()) / 2 ** 20 if p.exists() else 0.0


def complete(row):
    p = Path(row.dir)
    n = len(list(p.glob("*.dcm"))) if p.exists() else 0
    return n >= row.instanceCount and on_disk_mb(row.dir) >= 0.94 * row.series_size_MB


print("=== SLIDES (eligible patients only) ===")
for coll, g in S.groupby("collection_id"):
    print(f"  {coll:11s} patients {g['PatientID'].nunique():4d} | slides {len(g):4d} | {g['series_size_MB'].sum() / 1024:7.1f} GB")
print(f"  TOTAL {len(S)} slides, {S['series_size_MB'].sum() / 1024:.1f} GB")
if "--go" not in sys.argv:
    print("\nDry run only. Add --go to download.")
    sys.exit(0)

s5 = shutil.which("s5cmd")
if s5 is None:
    sys.exit("s5cmd not found: pip install s5cmd")
gcs = "--gcs" in sys.argv
endpoint = "https://storage.googleapis.com" if gcs else "https://s3.amazonaws.com"
remap = {"s3://idc-open-data-two/": "s3://idc-open-idc1/", "s3://idc-open-data-cr/": "s3://idc-open-cr/"} if gcs else {}
workers, chunk = arg("--workers", 64), arg("--chunk", 25)

patients = list(S.groupby(["collection_id", "PatientID"]))
todo = [(k, g) for k, g in patients if not (DONE / f"{k[0]}__{k[1]}").exists()]
print(f"\n{len(patients) - len(todo)}/{len(patients)} patients already complete; {len(todo)} to go | "
      f"{'Google' if gcs else 'Amazon'} copy | {workers} parallel transfers | {chunk} patients per round", flush=True)
t0, mb0 = time.time(), sum(on_disk_mb(p) for p in S["dir"])
for i in range(0, len(todo), chunk):
    part = todo[i:i + chunk]
    lines = []
    for _, g in part:
        for r in g.itertuples():
            if complete(r):
                continue
            url = r.series_aws_url
            for a, b in remap.items():
                url = url.replace(a, b)
            Path(r.dir).mkdir(parents=True, exist_ok=True)
            lines.append(f"cp --if-size-differ '{url}' '{r.dir}/'")
    man = DEST / "_s5cmd_round.txt"
    man.write_text("\n".join(lines) + "\n")
    if lines:
        res = subprocess.run([s5, "--no-sign-request", "--endpoint-url", endpoint, "--numworkers", str(workers), "--log", "error",
                              "run", str(man)], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  s5cmd reported errors (rerun to retry):\n{(res.stderr or res.stdout)[-800:]}", flush=True)
    n_ok = 0
    for (coll, pid), g in part:
        if all(complete(r) for r in g.itertuples()):
            (DONE / f"{coll}__{pid}").touch()
            n_ok += 1
    mb = sum(on_disk_mb(p) for p in S["dir"])
    el = (time.time() - t0) / 60
    print(f"  round {i // chunk + 1}: {n_ok}/{len(part)} patients complete | total done {len(list(DONE.iterdir()))}/{len(patients)} | "
          f"{mb / 1024:.1f} GB on disk | {(mb - mb0) / max(el, 1e-6):.0f} MB/min", flush=True)
print(f"\nFinished: {len(list(DONE.iterdir()))}/{len(patients)} patients complete. Rerun the same command if any are missing.")
