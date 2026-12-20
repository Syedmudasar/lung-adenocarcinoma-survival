#!/bin/bash
#SBATCH --job-name=subgroups
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/subgroups_%j.out
#SBATCH --error=logs/subgroups_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
python -u models/paper2/subgroup_analysis.py
