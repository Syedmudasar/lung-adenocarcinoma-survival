#!/bin/bash
#SBATCH --job-name=distill
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/distill_%j.out
#SBATCH --error=logs/distill_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
export CUDA_VISIBLE_DEVICES=""
echo "encoder ${ENC} | variant ${VAR} | direction ${DIRECTION:-forward}"
python -u models/paper2/partb_distill.py develop ${ENC} ${VAR}
python -u models/paper2/partb_distill.py test ${ENC} ${VAR}
