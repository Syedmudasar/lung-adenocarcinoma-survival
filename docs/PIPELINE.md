# Pipeline: run order, inputs and outputs

Run every command from the project folder. Each script's docstring states its design in full; plans marked
*plan* are written to `outputs/.../analysis_plan*.json` (with SHA-256) before the outcomes they concern are used.
`TCGA=<tcga_matched.csv>` points to the matched TCGA-LUAD expression file used in the Rank 1 analyses.

## Part A: transcriptomic models (GSE68465 -> 11 external cohorts)

| # | Command | What it does | Main outputs |
|---|---|---|---|
| A1 | `TCGA=... python models/rank1/rank1_run.py` | Rank 1 model: clinically anchored penalised Cox, nested CV in GSE68465, frozen | `outputs/rank1_results/frozen_model/` |
| A2 | `TCGA=... python models/rank1/variants.py` ; `finish_analyses.py` | pre-specified variants and remaining checks (optional) | `outputs/rank1_results/` |
| A3 | `python models/rank1/build_full_matrices.py` | full gene-level matrices (no variance filter) | `data/full_matrices/` |
| A4 | `TCGA=... python models/rank1/benchmark_signatures.py` ; `module_pilot.py` | published signatures; module pilot | `outputs/...` |
| A5 | `python models/rank1/harmonize_cohorts.py` | harmonise the 8 GEO validation cohorts (no outcome modelling) | `data/cohorts/` |
| A6 | `TCGA=... python models/rank1/multicohort_validation.py` | *plan*; frozen M1-M4 in the 8 primary cohorts, random-effects pooling (Figure 3) | `outputs/multicohort/` |
| A7 | `TCGA=... python models/rank1/multicohort_sensitivity.py` ; `multicohort_benchmark.py` | sensitivity analyses; published signatures on the 8 cohorts | `outputs/multicohort*/` |
| A8 | `TCGA=... python models/rank1/stage1_utility.py` | *plan*; stage I risk groups and decision curves (Figure 4) | `outputs/stage1_utility/` |
| A9 | `TCGA=... python models/rank1/loco_pooled.py` | *plan*; training on more cohorts, leave one cohort out (Figure S2) | `outputs/loco_pooled/` |
| A10 | `python models/paper2/download_extra_rnaseq.py` ; `validate_extra_rnaseq.py` | 3 RNA-seq cohorts (GSE81089, OncoSG, CAS): frozen models applied once | `outputs/extra_rnaseq/` |
| A11 | `python models/paper2/calibration_partA.py` | *plan*; calibration in the 11 external cohorts (Figure S3) | `outputs/calibration/` |
| A12 | `python models/paper2/subgroup_analysis.py` | *plan*; subgroups and interactions (Figure S4) | `outputs/subgroups/` |
| A13 | `python models/paper2/molecular_adjust.py` ; `cohort_characteristics.py` | driver mutations and smoking; Table 1 | `outputs/...` |

## Part B: H&E slides (TCGA-LUAD development, CPTAC-LUAD external test, then reversed)

| # | Command | What it does | Main outputs |
|---|---|---|---|
| B1 | `python models/paper2/feasibility_multimodal.py` | eligible patients (slide + RNA-seq + survival + stage) | `outputs/feasibility_multimodal/` |
| B2 | `python models/paper2/download_slides.py` ; `download_rna_gdc.py` ; `fix_sex_gdc.py` | slides from IDC, RNA-seq from GDC (one pipeline for both cohorts) | `data/slides/`, `data/rna_gdc/` |
| B3 | `python models/paper2/tile_slides.py 16` | tissue detection, 224-px tiles at 0.5 um/px (at most 2,000 per slide) | `data/tiles/` |
| B4 | `python models/paper2/extract_features.py download phikon` (login node, once), then `extract_features.py run phikon [shard] [n_shards]` (GPU; `submit_features.slurm`); the same for `midnight`; `subset_features.py midnight 500` | frozen foundation-model tile features | `data/features/<encoder>/` |
| B5 | `python models/paper2/partb_sanity.py phikon` | do slide features carry biology? (TCGA only, no outcome) | `outputs/partb/` |
| B6 | `python models/paper2/partb_models.py develop phikon` then `... test phikon` (and `midnight_t500`); `DIRECTION=reverse` for the reverse direction | *plan*; Models A-E, frozen with SHA-256, tested once (Figure 6) | `outputs/partb/` |
| B7 | `python models/paper2/partb_clinical.py <encoder>` | stage I groups, decision curves, pooling of both directions (Figures S1, S5) | `outputs/partb/` |
| B8 | `python models/paper2/partb_abmil.py develop <encoder>` (GPU) | *plan*; attention-based MIL slide score | `outputs/partb/abmil/` |
| B9 | `python models/paper2/final_checks.py` ; `compare_encoders.py` | robustness checks; slide-predicted vs measured modules (Figure 5) | `outputs/final_checks/` |
| B10 | `python models/paper2/slide_maps.py` | slide maps and tile gallery (Figures 7, 8) | `outputs/slide_maps/` |

## Part C: RNA-guided distillation and deep fusion

| # | Command | What it does |
|---|---|---|
| C1 | `python models/paper2/partb_distill.py develop phikon s1` (GPU; seeds s1-s3, both encoders) then `test` | *plan*; slide-only student trained to reproduce the RNA score and module scores |
| C2 | `python models/paper2/partb_fusion.py develop phikon s1` then `test` | *plan*; deep fusion of the student output with module-gene tokens |
| C3 | `python models/paper2/partb_anchored.py develop phikon s1` then `test` | post hoc RNA-anchored variant (reported as post hoc) |

Chains used on the cluster: `models/paper2/run_distill_chain.sh`, `run_s2rev_fusion_chain.sh`.

## Benchmark: six established deep survival models

`python models/paper2/partb_baselines.py develop <encoder> <method>` then `test` (GPU), for
`method` in `snn abmil transmil porpoise mcat survpath` and `encoder` in `phikon midnight_t500` (SNN uses genes only).
*plan* in `outputs/partb/baselines/analysis_plan_baselines.json`; chain: `models/paper2/run_baselines_chain.sh`. (Figure 9)

## Figures

`python models/figures/make_all_figures.py` makes Figures 1-10 and S1-S5 at print size (7.2 in wide; supplement 6.3 in)
in `outputs/figures_hd/` as vector PDF, 600-dpi PNG and LZW TIFF, plus `outputs/figures_hd_overleaf.zip` and
`outputs/figures_hd_tiff.zip`. It reads saved results only (Figures S1, S3, S5 recompute frozen-model scores; Figures 7
and 8 read the slides). On SLURM: `sbatch models/figures/submit_figures_hd.slurm`.
