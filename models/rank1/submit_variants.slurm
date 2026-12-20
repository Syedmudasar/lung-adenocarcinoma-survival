#!/bin/bash
#SBATCH --job-name=variants
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/variants_%j.out
#SBATCH --error=logs/variants_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export TCGA=$(find ${HCAF_DATA_ROOT:-..} -maxdepth 4 -iname "tcga_matched*.csv" 2>/dev/null | head -1)
python -u models/rank1/variants.py 8
