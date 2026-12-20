# Frozen models and analysis plans

Copied from the project's `outputs/` folder (no patient-level data):

* `analysis_plan*.json` - every pre-specified plan, written before the outcomes it concerns were used; most contain
  the plan text and its SHA-256 checksum, and the date it was written.
* Part A frozen models: `rank1_results/frozen_model/` (Rank 1 model), `multicohort/frozen_models.json` (M1-M4 and the
  module gene lists), `loco_pooled/final_pooled_models.json`.
* Part B frozen models: `partb/frozen_partb_<encoder>[_rev].json` with `.sha256` (the test scripts refuse to run if the
  checksum does not match); ABMIL, distillation, fusion, RNA-anchored fusion and the six established models in
  `partb/abmil/`, `partb/distill/`, `partb/fusion/`, `partb/fusion_anchored/` and `partb/baselines/` (settings in the
  `.json` files; the `.pt` weights are in the release v1.0, `frozen_deep_model_weights_v1.zip`).
* `SHA256SUMS.txt` - checksums of every file in this folder.
