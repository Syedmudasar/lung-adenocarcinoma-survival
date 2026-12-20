#!/bin/bash
#SBATCH --job-name=slidemaps
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slidemaps_%j.out
#SBATCH --error=logs/slidemaps_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export CUDA_VISIBLE_DEVICES=""
python -u models/paper2/slide_maps.py
