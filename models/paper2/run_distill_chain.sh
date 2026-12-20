#!/bin/bash
# Six distillation jobs, one after another (afterany: a failed job does not block the rest).
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
S=models/paper2/submit_distill.slurm
j() { sbatch --parsable "$@"; }
J1=$(DIRECTION=forward ENC=phikon        VAR=s1 j $S)
J2=$(DIRECTION=forward ENC=midnight_t500 VAR=s1 j --dependency=afterany:$J1 $S)
J3=$(DIRECTION=forward ENC=phikon        VAR=s2 j --dependency=afterany:$J2 $S)
J4=$(DIRECTION=forward ENC=midnight_t500 VAR=s2 j --dependency=afterany:$J3 $S)
J5=$(DIRECTION=reverse ENC=phikon        VAR=s1 j --dependency=afterany:$J4 $S)
J6=$(DIRECTION=reverse ENC=midnight_t500 VAR=s1 j --dependency=afterany:$J5 $S)
echo "submitted: $J1 $J2 $J3 $J4 $J5 $J6"
echo "phikon_s1=$J1 midnight_s1=$J2 phikon_s2=$J3 midnight_s2=$J4 phikon_s1_rev=$J5 midnight_s1_rev=$J6" > logs/distill_job_ids.txt
squeue -u $USER
