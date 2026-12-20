#!/bin/bash
#SBATCH --job-name=fusion
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/fusion_%j.out
#SBATCH --error=logs/fusion_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export CUDA_VISIBLE_DEVICES=""
echo "encoder ${ENC} | student ${VAR} | direction ${DIRECTION:-forward}"
python -u models/paper2/partb_fusion.py develop ${ENC} ${VAR}
python -u models/paper2/partb_fusion.py test ${ENC} ${VAR}
