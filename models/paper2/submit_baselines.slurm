#!/bin/bash
#SBATCH --job-name=baseline
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "baseline ${METHOD} | encoder ${ENC} | direction ${DIRECTION:-forward}"
python -u models/paper2/partb_baselines.py develop ${ENC} ${METHOD}
python -u models/paper2/partb_baselines.py test ${ENC} ${METHOD}
