#!/bin/bash
# Benchmark of established deep survival models (11 GPU jobs, one after another).
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
S=models/paper2/submit_baselines.slurm
prev=""
ids=""
for run in "phikon snn" "phikon abmil" "phikon transmil" "phikon porpoise" "phikon mcat" "phikon survpath" \
           "midnight_t500 abmil" "midnight_t500 transmil" "midnight_t500 porpoise" "midnight_t500 mcat" "midnight_t500 survpath"; do
  set -- $run
  dep=${prev:+--dependency=afterany:$prev}
  prev=$(ENC=$1 METHOD=$2 DIRECTION=forward sbatch --parsable $dep $S)
  ids="$ids $1_$2=$prev"
done
echo "submitted:$ids" | tee logs/baseline_job_ids.txt
squeue -u $USER
