"""
Make every figure of the paper at journal print size, in one go.

Output: outputs/figures_hd/  Figures 3-9 and S1-S5 (and 1, 2, 10 when asked for) as .pdf (vector; use these in Overleaf), .png (600 dpi)
        and .tif (LZW; 1000 dpi line art, 600 dpi with photographs), plus two zips:
          outputs/figures_hd_overleaf.zip   PDF + PNG  (upload to Overleaf: replace the files in figures/)
          outputs/figures_hd_tiff.zip       TIFF       (for the journal's artwork upload, if asked)

Usage (from HCAF_Project):
  python models/figures/make_all_figures.py                 # all data figures: 3-9, S1-S5 (about 10-30 min, 8 CPUs)
  python models/figures/make_all_figures.py --only 3 4 S3   # just these
  python models/figures/make_all_figures.py --skip-slides   # all data figures except 7 and 8 (no slide reading)
  python models/figures/make_all_figures.py --only 1 2 10   # the three schematics (no data; need fig_schematics.py)
One failing figure does not stop the others; a summary is printed at the end.
"""
import argparse
import sys
import time
import traceback
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hdstyle as S                                                    # noqa: E402

ORDER = ["1", "10", "3", "4", "S2", "S4", "5", "6", "9", "S3", "S1", "S5", "7", "8", "2"]


SCHEMATIC = ("1", "2", "10")                  # drawn from text only (no data); need fig_schematics.py + diagram.py


def job(key):
    if key in SCHEMATIC:
        import fig_schematics as X
        return {"1": X.figure1, "2": X.figure2, "10": X.figure10}[key]
    if key in ("3", "4", "S2", "S3", "S4"):
        import fig_partA as A
        return {"3": A.fig3, "4": A.fig4, "S2": A.figS2, "S3": A.figS3, "S4": A.figS4}[key]
    import fig_partB as B
    return {"5": B.fig5, "6": B.fig6, "9": B.fig9, "S1": B.figS1, "S5": B.figS5}[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip-slides", action="store_true")
    a = ap.parse_args()
    want = [k.upper().replace("FIGURE", "") for k in a.only] if a.only else [k for k in ORDER if k not in SCHEMATIC]
    if a.skip_slides:
        want = [k for k in want if k not in ("7", "8")]
    want = [k for k in ORDER if k in want]
    if not (Path(__file__).resolve().parent / "fig_schematics.py").exists():
        skipped = [k for k in want if k in SCHEMATIC]
        want = [k for k in want if k not in SCHEMATIC]
        if skipped:
            print(f"Figures {', '.join(skipped)} skipped: fig_schematics.py is not installed (they need no data; "
                  f"use the delivered PDFs).")
    print(f"Figures to make: {', '.join(want)}  ->  {S.OUT.resolve()}   (font: {S.FONT})", flush=True)
    status = {}
    slides = [k for k in want if k in ("7", "8")]
    for k in want:
        t0 = time.time()
        if k in ("7", "8"):
            if k != slides[0]:
                continue
            print(f"\n=== Figure(s) {' and '.join(slides)} (slide images) ===", flush=True)
            try:
                import fig_slides
                fig_slides.run(slides)
                for s_ in slides:
                    status[s_] = f"ok ({time.time() - t0:.0f} s)"
            except Exception as ex:
                traceback.print_exc()
                for s_ in slides:
                    status[s_] = f"FAILED: {ex!r}"
            continue
        print(f"\n=== Figure {k} ===", flush=True)
        try:
            job(k)()
            status[k] = f"ok ({time.time() - t0:.0f} s)"
        except Exception as ex:
            traceback.print_exc()
            status[k] = f"FAILED: {ex!r}"
    # zips
    out = S.OUT
    files = sorted(p for p in out.glob("Figure*.*") if p.suffix in (".pdf", ".png", ".tif", ".svg"))
    z1, z2 = out.parent / "figures_hd_overleaf.zip", out.parent / "figures_hd_tiff.zip"
    with zipfile.ZipFile(z1, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.suffix in (".pdf", ".png"):
                z.write(p, f"figures/{p.name}")
    with zipfile.ZipFile(z2, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            if p.suffix == ".tif":
                z.write(p, f"figures_tiff/{p.name}")
    print("\n================ SUMMARY ================")
    for k in want:
        print(f"  Figure {k:>3s}: {status.get(k, 'not run')}")
    print(f"  font used: {S.FONT}")
    print(f"  files in {out.resolve()}")
    print(f"  {z1.resolve()}  ({z1.stat().st_size / 1e6:.1f} MB)  <- Overleaf (PDF + PNG)")
    print(f"  {z2.resolve()}  ({z2.stat().st_size / 1e6:.1f} MB)  <- journal TIFFs")
    bad = [k for k in want if not status.get(k, "").startswith("ok")]
    if bad:
        print(f"  NOT MADE: {', '.join(bad)} (see the error above each)")


if __name__ == "__main__":
    main()
