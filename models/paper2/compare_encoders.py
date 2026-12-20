"""Encoder comparison table for Part B (post hoc sensitivity analysis).
Reads outputs/partb/tcga_development_<ENC>.json and cptac_test_<ENC>.json for every encoder that has both,
prints one table and writes outputs/partb/encoder_comparison.csv.
Usage: python models/paper2/compare_encoders.py"""
import json
from pathlib import Path

import pandas as pd

OUT = Path("outputs/partb")
LABEL = {"phikon": "Phikon, all tiles (primary)", "phikon_t500": "Phikon, 500 tiles",
         "midnight_t500": "Midnight-12k, 500 tiles", "uni2h_t500": "UNI2-h, 500 tiles",
         "hoptimus0_t500": "H-optimus-0, 500 tiles", "virchow2_t500": "Virchow2, 500 tiles"}
DIM = {"phikon": 768, "midnight": 3072, "uni2h": 1536, "hoptimus0": 1536, "virchow2": 2560}


def ci(v, key):
    lo, hi = v["ci95"]
    return f"{v[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]"


rows = []
for f in sorted(OUT.glob("tcga_development_*.json")):
    enc = f.stem.replace("tcga_development_", "")
    g = OUT / f"cptac_test_{enc}.json"
    if not g.exists():
        print(f"  (skipping {enc}: no CPTAC test file yet)")
        continue
    d, t = json.load(open(f)), json.load(open(g))
    rows.append({
        "encoder": LABEL.get(enc, enc), "features": DIM.get(enc.split("_t")[0], ""),
        "TCGA C (A/B/C/D/E)": " / ".join(f"{d['C_mean'][m]:.3f}" for m in "ABCDE"),
        "TCGA D-B": ci(d["D-B (primary)"], "seed_avg"), "TCGA C-A": ci(d["C-A"], "seed_avg"),
        "TCGA E-A": ci(d["E-A"], "seed_avg"), "TCGA r(H&E-RNA)": f"{d['r_HE_RNA_crossfitted']:.3f}",
        "CPTAC C (A/B/C/D/E)": " / ".join(f"{t['C'][m]:.3f}" for m in "ABCDE"),
        "CPTAC D-B": ci(t["D-B (primary)"], "diff"), "CPTAC C-A": ci(t["C-A"], "diff"),
        "CPTAC E-A": ci(t["E-A"], "diff"), "CPTAC r(H&E-RNA)": f"{t['r_HE_RNA']:.3f}",
        "slide HR/SD (CPTAC)": f"{t['slide_HR_per_SD_adjusted']['HR']:.2f}",
        "H1 / H2 / E": f"{t['decision_H1']} / {t['decision_H2']} / {t['decision_E']}"})
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "encoder_comparison.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
print(tab.T.to_string(header=False))
print(f"\nsaved {OUT / 'encoder_comparison.csv'}")
