#!/bin/bash
#SBATCH --job-name=finalchk
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/finalchk_%j.out
#SBATCH --error=logs/finalchk_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export CUDA_VISIBLE_DEVICES=""
python -u models/paper2/final_checks.py
