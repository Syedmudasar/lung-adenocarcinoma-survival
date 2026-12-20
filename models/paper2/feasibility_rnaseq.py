"""
Feasibility check for additional RNA-seq validation cohorts (no analysis, nothing is downloaded except metadata).
  1. GEO GSE81089 (Uppsala NSCLC RNA-seq): series-matrix sample characteristics (field names + value counts) and the
     list of supplementary files.
  2. cBioPortal: every lung adenocarcinoma study, with mRNA expression profiles, whether OS/DFS clinical attributes
     exist, and sample counts.
Run on the LOGIN node (internet):  python models/paper2/feasibility_rnaseq.py
"""
import collections
import gzip
import io
import json
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (research feasibility check)"}


def get(url, binary=False, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        b = r.read()
    return b if binary else b.decode("utf-8", "replace")


# ------------------------------------------------------------------ 1. GEO GSE81089
print("=" * 100 + "\n1. GEO GSE81089\n" + "=" * 100)
base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81089"
try:
    listing = get(f"{base}/matrix/")
    mats = sorted(set(re.findall(r'href="(GSE81089[^"]*series_matrix\.txt\.gz)"', listing)))
    print("series matrix files:", mats)
    chars = collections.defaultdict(list)
    titles = []
    for m in mats:
        txt = gzip.decompress(get(f"{base}/matrix/{m}", binary=True)).decode("utf-8", "replace")
        for line in txt.splitlines():
            if line.startswith("!Sample_title"):
                titles += [v.strip('"') for v in line.split("\t")[1:]]
            if line.startswith("!Sample_characteristics_ch1"):
                vals = [v.strip('"') for v in line.split("\t")[1:]]
                for v in vals:
                    if ":" in v:
                        k, x = v.split(":", 1)
                        chars[k.strip()].append(x.strip())
    print(f"samples: {len(titles)} | first titles: {titles[:5]}")
    for k, v in chars.items():
        c = collections.Counter(v)
        shown = dict(c.most_common(8)) if len(c) <= 30 else f"{len(c)} distinct values, e.g. {list(c)[:6]}"
        print(f"  [{k}] n={len(v)}: {shown}")
except Exception as ex:
    print("  GEO matrix failed:", repr(ex))
try:
    sup = get(f"{base}/suppl/")
    print("supplementary files:", sorted(set(re.findall(r'href="(GSE81089[^"]+)"', sup))))
except Exception as ex:
    print("  GEO suppl listing failed:", repr(ex))

# ------------------------------------------------------------------ 2. cBioPortal lung adenocarcinoma studies
print("\n" + "=" * 100 + "\n2. cBioPortal lung adenocarcinoma studies with mRNA expression\n" + "=" * 100)
API = "https://www.cbioportal.org/api"
try:
    studies = json.loads(get(f"{API}/studies?projection=SUMMARY&pageSize=10000"))
    luad = [s for s in studies if s.get("cancerTypeId") in ("luad", "nsclc", "lung") or
            re.search(r"lung adeno|luad|non-small cell lung|nsclc", (s.get("name", "") + " " + s.get("studyId", "")), re.I)]
    print(f"{len(luad)} candidate lung studies")
    rows = []
    for s in luad:
        sid = s["studyId"]
        try:
            prof = json.loads(get(f"{API}/studies/{sid}/molecular-profiles"))
            mrna = [p["molecularProfileId"] for p in prof if p.get("molecularAlterationType") == "MRNA_EXPRESSION"]
            if not mrna:
                continue
            attrs = {a["clinicalAttributeId"] for a in json.loads(get(f"{API}/studies/{sid}/clinical-attributes"))}
            surv = [a for a in ("OS_MONTHS", "OS_STATUS", "DFS_MONTHS", "DFS_STATUS", "PFS_MONTHS") if a in attrs]
            stage = [a for a in attrs if "STAGE" in a.upper()][:3]
            rows.append((sid, s.get("name", "")[:60], s.get("allSampleCount"), surv, stage, mrna[:3]))
        except Exception as ex:
            rows.append((sid, s.get("name", "")[:60], s.get("allSampleCount"), f"error {ex!r}", [], []))
    for r in sorted(rows, key=lambda r: -(r[2] or 0)):
        print(f"\n  {r[0]} | {r[1]} | samples {r[2]}\n     survival attrs {r[3]} | stage attrs {r[4]}\n     mRNA profiles {r[5]}")
except Exception as ex:
    print("  cBioPortal failed:", repr(ex))
print("\nDone. Send the whole output.")
