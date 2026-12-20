# Looking Beyond Cancer Stage: survival prediction after resection of lung adenocarcinoma

Code for the paper *"Looking Beyond Cancer Stage: Multimodal Integration of Clinical Data, Gene Expression and
Histopathology for Survival Prediction After Resection of Lung Adenocarcinoma"* (submitted to the International
Journal of Medical Informatics).

The study asks what tumour gene expression and routine H&E slides add to age, sex and pathological stage:

| Part | Question | Data | Main scripts |
|---|---|---|---|
| A | Do tumour gene-expression models add to stage? | GSE68465 (development, 439 patients); 8 microarray + 3 RNA-seq external cohorts (1,568 patients) | `models/rank1/`, `models/paper2/validate_extra_rnaseq.py`, `calibration_partA.py`, `subgroup_analysis.py` |
| B | Do H&E slides add beyond stage and the RNA score? | TCGA-LUAD (450) and CPTAC-LUAD (205): slides + RNA-seq + survival | `models/paper2/partb_*.py`, `tile_slides.py`, `extract_features.py` |
| C | Can slides learn what the RNA knows (distillation), and does deep fusion help? | as Part B | `partb_distill.py`, `partb_fusion.py`, `partb_anchored.py` |
| Benchmark | Six established deep survival models (SNN, ABMIL, TransMIL, PORPOISE, MCAT, SurvPath) | as Part B | `partb_baselines.py` |

Every model was developed in one cohort, **frozen** (with a SHA-256 checksum), and then applied once to the external
cohorts. Analysis plans were written to file, with their checksums, before the outcomes they concern were used.

## Repository layout

```
models/rank1/      Part A: Rank 1 model, multi-cohort validation, stage I utility, leave-one-cohort-out
models/paper2/     Part A extensions (RNA-seq cohorts, calibration, subgroups) and Parts B, C and the benchmark
models/figures/    every figure of the paper at journal print size (PDF / 600-dpi PNG / TIFF)
models/preprocessing/  earlier preprocessing scripts referred to by the pipeline (if present)
results/           frozen models, analysis plans and their SHA-256 checksums (no patient-level data);
                   weights of the deep models (.pt) are in the release "v1.0" (frozen_deep_model_weights_v1.zip)
docs/PIPELINE.md   run order, inputs and outputs of every step
docs/DATA.md       public data sources and the expected folder layout
environment.yml    conda environment;  requirements-lock.txt  exact versions used (pip freeze)
```

## Quick start

```bash
git clone https://github.com/Syedmudasar/lung-adenocarcinoma-survival.git HCAF_Project && cd HCAF_Project
conda env create -f environment.yml && conda activate hcaf_env
# put the public data in data/ (see docs/DATA.md), then run the steps in docs/PIPELINE.md, e.g.
python models/rank1/multicohort_validation.py
python models/paper2/partb_models.py develop phikon && python models/paper2/partb_models.py test phikon
python models/figures/make_all_figures.py          # all figures -> outputs/figures_hd/
```

All scripts are run from the project folder (paths such as `outputs/...` and `data/...` are relative to it).
The SLURM scripts (`submit_*.slurm`) were written for our cluster (partition `shortq`; H100 MIG slices for the GPU
steps): change `--partition`, `--qos` and `--gres` for another cluster, and set `HCAF_PROJECT` to the project
folder if you submit from elsewhere. Random seeds are fixed in the code; rerunning the main analysis in a
separate job reproduced every number exactly.

## Frozen deep-model weights

The PyTorch weights of the frozen deep models (ABMIL, RNA-guided distillation, deep fusion, RNA-anchored fusion and the six
established models; 19 files, about 390 MB) are attached to the GitHub release **v1.0** as
`frozen_deep_model_weights_v1.zip`. Unzip it in the project folder: the files go to `results/partb/...` next to their
`.json` / `.sha256` files, and `SHA256SUMS.txt` inside the zip lists their checksums.

## Data

All data are public (GEO, NCI Genomic Data Commons, NCI Imaging Data Commons, cBioPortal); none are redistributed
here. Download scripts are included for the slides (`download_slides.py`, IDC via `s5cmd`), the TCGA/CPTAC RNA-seq
(`download_rna_gdc.py`) and the further RNA-seq cohorts (`download_extra_rnaseq.py`). See `docs/DATA.md`.

Pathology foundation models (downloaded from Hugging Face by `extract_features.py`): Phikon (`owkin/phikon`) and
Midnight-12k (`kaiko-ai/midnight`). If a model needs a Hugging Face token, put it in `~/.hf_token` or the `HF_TOKEN`
environment variable; never commit it.

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## Licence

Code: MIT (see `LICENSE`). The bundled font in `models/figures/fonts/` (Liberation Sans) is under the SIL Open Font
Licence 1.1. Data remain under the terms of their original providers.
