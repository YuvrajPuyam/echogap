#!/bin/bash
#SBATCH --job-name=echogap-ft-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=03:00:00
#SBATCH --array=0-14
# Task i: variant = A|B1|B2 (i / 5), fold = i % 5. Same initial weights and recipe for every task.
# Check the recipe once on one task first:  sbatch ... --array=0 72_ft_train.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
V=(A B1 B2); VAR=${V[$((SLURM_ARRAY_TASK_ID / 5))]}; FOLD=$((SLURM_ARRAY_TASK_ID % 5))
apptainer exec --cleanenv --nv "$SIF" python "$ECHOGAP_REPO/scripts/ft_train.py" \
  "$FT/data/infos/train_${VAR}_fold${FOLD}.pkl" "$FT/detectors/${VAR}_fold${FOLD}" "$CENTERPOINT_CKPT" \
  --iters "$FT_ITERS" --batch "$FT_BATCH" --lr "$FT_LR"
