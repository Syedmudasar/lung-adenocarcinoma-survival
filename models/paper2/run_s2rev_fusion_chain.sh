#!/bin/bash
# Step 1: post hoc S2 reverse (2 jobs). Step 2: pre-specified deep fusion of the distilled slide representation
# (6 jobs), starting only after both reverse jobs. All jobs run one after another.
cd "${HCAF_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p logs
S=models/paper2/submit_distill.slurm
F=models/paper2/submit_fusion.slurm
j() { sbatch --parsable "$@"; }
J1=$(DIRECTION=reverse ENC=phikon        VAR=s2 j $S)
J2=$(DIRECTION=reverse ENC=midnight_t500 VAR=s2 j --dependency=afterany:$J1 $S)
J3=$(DIRECTION=forward ENC=phikon        VAR=s1 j --dependency=afterany:$J2 $F)
J4=$(DIRECTION=forward ENC=midnight_t500 VAR=s1 j --dependency=afterany:$J3 $F)
J5=$(DIRECTION=forward ENC=phikon        VAR=s2 j --dependency=afterany:$J4 $F)
J6=$(DIRECTION=forward ENC=midnight_t500 VAR=s2 j --dependency=afterany:$J5 $F)
J7=$(DIRECTION=reverse ENC=phikon        VAR=s1 j --dependency=afterany:$J6 $F)
J8=$(DIRECTION=reverse ENC=midnight_t500 VAR=s1 j --dependency=afterany:$J7 $F)
echo "submitted: $J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8"
echo "s2rev_phikon=$J1 s2rev_midnight=$J2 fusion_phikon_s1=$J3 fusion_midnight_s1=$J4 fusion_phikon_s2=$J5 fusion_midnight_s2=$J6 fusion_phikon_s1_rev=$J7 fusion_midnight_s1_rev=$J8" > logs/fusion_job_ids.txt
squeue -u $USER
