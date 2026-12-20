#!/bin/bash
#SBATCH --job-name=loco
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --gres=gpu:h100_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/loco_%j.out
#SBATCH --error=logs/loco_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export TCGA=$(find ${HCAF_DATA_ROOT:-..} -maxdepth 4 -iname "tcga_matched*.csv" 2>/dev/null | head -1)
python -u models/rank1/loco_pooled.py 4
