#!/bin/bash
#SBATCH --job-name=rank1
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/rank1_%j.out
#SBATCH --error=logs/rank1_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export TCGA=$(find ${HCAF_DATA_ROOT:-..} -maxdepth 4 -iname "tcga_matched*.csv" 2>/dev/null | head -1)
echo "TCGA file: $TCGA"
python -u models/rank1/rank1_run.py 10 8
