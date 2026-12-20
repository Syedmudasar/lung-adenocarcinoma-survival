#!/bin/bash
#SBATCH --job-name=abmil
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --gres=gpu:h100_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=logs/abmil_%j.out
#SBATCH --error=logs/abmil_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -u models/paper2/partb_abmil.py develop ${ENC:-phikon}
python -u models/paper2/partb_abmil.py test ${ENC:-phikon}
