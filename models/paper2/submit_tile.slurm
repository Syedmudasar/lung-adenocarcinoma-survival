#!/bin/bash
#SBATCH --job-name=tile
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --gres=gpu:h100_1g.12gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/tile_%j.out
#SBATCH --error=logs/tile_%j.err

set -eo pipefail
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate hcaf_env
python -u models/paper2/tile_slides.py 4
