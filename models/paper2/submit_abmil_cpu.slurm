#!/bin/bash
#SBATCH --job-name=abmil
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/abmil_%j.out
#SBATCH --error=logs/abmil_%j.err

set -eo pipefail
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -u models/paper2/partb_abmil.py develop ${ENC:-phikon}
python -u models/paper2/partb_abmil.py test ${ENC:-phikon}
