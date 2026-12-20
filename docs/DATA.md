# Data sources and folder layout

No data are included in this repository. All sources are public.

| Cohort | Role | Source |
|---|---|---|
| GSE68465 (Director's Challenge, 439 patients) | Part A development | GEO |
| GSE72094, GSE31210, GSE41271, GSE13213, GSE37745, GSE26939, GSE30219, GSE14814 | Part A primary external validation (microarray) | GEO |
| GSE81089; cBioPortal `luad_oncosg_2020`, `luad_cas_2020` | Part A external validation (RNA-seq) | GEO; cBioPortal datahub |
| TCGA-LUAD, GSE50081 | secondary cohorts (used before the multi-cohort plan; no claim of independent validation) | GDC; GEO |
| TCGA-LUAD (450 patients) | Part B development (slides + RNA-seq + survival) | slides: NCI Imaging Data Commons; RNA-seq and clinical: NCI GDC |
| CPTAC-LUAD (205 patients) | Part B external test | slides: NCI Imaging Data Commons; RNA-seq and clinical: NCI GDC |

Expected layout inside the project folder (created by the download and preparation scripts):

```
data/
  full_matrices/          gene-level matrices (build_full_matrices.py)
  cohorts/                harmonised GEO cohorts: <GSE>_genes.csv.gz + clinical_harmonized.csv (harmonize_cohorts.py)
  extra_rnaseq/           GSE81089, luad_oncosg_2020, luad_cas_2020 (download_extra_rnaseq.py)
  slides/manifest.csv     slide list; slides/<collection>/<patient>/<series>/*.dcm (download_slides.py)
  tiles/<series>.csv      tile coordinates (tile_slides.py)
  features/<encoder>/<series>.npy   tile features (extract_features.py)
  rna_gdc/<cohort>_log2tpm.csv.gz   TCGA/CPTAC RNA-seq (download_rna_gdc.py)
outputs/
  gse68465_survival_inputs/   survival_labels.csv, clinical_covariates.csv, gene_expression_verified_symbols.csv
                              (sample_id in the same order in all three; built from the GSE68465 series matrix)
  ...                         every analysis writes its results here (see PIPELINE.md)
```

Pathology encoders: Phikon (`owkin/phikon`, ViT-B/16, 768 features) and Midnight-12k (`kaiko-ai/midnight`,
3,072 features), both frozen (not fine-tuned), downloaded from Hugging Face.
