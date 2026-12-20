#!/bin/bash
# Re-run every Part B analysis after the sex correction. Earlier results are kept in outputs/partb_before_sexfix/.
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -d outputs/partb_before_sexfix ] || cp -r outputs/partb outputs/partb_before_sexfix
S=models/paper2/submit_partb.slurm
C=models/paper2/submit_abmil_cpu.slurm
j() { sbatch --parsable "$@"; }
J1=$(DIRECTION=forward MODE=develop ENC=phikon j $S)
J2=$(DIRECTION=forward MODE=test ENC=phikon j --dependency=afterok:$J1 $S)
J3=$(DIRECTION=forward MODE=develop ENC=phikon_t500 j --dependency=afterok:$J2 $S)
J4=$(DIRECTION=forward MODE=test ENC=phikon_t500 j --dependency=afterok:$J3 $S)
J5=$(DIRECTION=forward MODE=develop ENC=midnight_t500 j --dependency=afterok:$J4 $S)
J6=$(DIRECTION=forward MODE=test ENC=midnight_t500 j --dependency=afterok:$J5 $S)
J7=$(DIRECTION=reverse MODE=develop ENC=phikon j --dependency=afterok:$J6 $S)
J8=$(DIRECTION=reverse MODE=test ENC=phikon j --dependency=afterok:$J7 $S)
J9=$(DIRECTION=reverse MODE=develop ENC=midnight_t500 j --dependency=afterok:$J8 $S)
J10=$(DIRECTION=reverse MODE=test ENC=midnight_t500 j --dependency=afterok:$J9 $S)
J11=$(ENC=phikon j --dependency=afterok:$J10 $C)
J12=$(ENC=midnight_t500 j --dependency=afterok:$J11 $C)
J13=$(j --dependency=afterok:$J12 --partition=shortq --qos=shortq --cpus-per-task=4 --mem=16G --time=01:00:00 \
  --job-name=partbsum --output=logs/partbsum_%j.out \
  --wrap "cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}" && source \$(conda info --base)/etc/profile.d/conda.sh && conda activate hcaf_env && export CUDA_VISIBLE_DEVICES='' && python models/paper2/compare_encoders.py && python models/paper2/partb_clinical.py phikon && python models/paper2/partb_clinical.py midnight_t500 && python models/paper2/partb_figures.py")
echo "submitted: $J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8 $J9 $J10 $J11 $J12 $J13"
echo "$J1 $J13" > logs/partb_rerun_ids.txt
squeue -u $USER
