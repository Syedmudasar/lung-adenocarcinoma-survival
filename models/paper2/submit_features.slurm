#!/bin/bash
#SBATCH --job-name=feat
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --gres=gpu:h100_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/feat_%j.out
#SBATCH --error=logs/feat_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
MODEL=${MODEL:-phikon}
python -u models/paper2/extract_features.py run $MODEL 0 1
