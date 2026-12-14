#!/bin/bash
#SBATCH --job-name=echogap-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=04:00:00
#SBATCH --array=0-19
# Task i: method = splatad (0-9) or neurad (10-19), scene = SCENES[i % 10].
# Submit: source config.sh && sbatch -A $SLURM_ACCOUNT -p $GPU_PARTITION 10_train.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
read -ra S <<< "$SCENES"
METHOD=$([ "$SLURM_ARRAY_TASK_ID" -lt 10 ] && echo splatad || echo neurad)
SCENE=${S[$((SLURM_ARRAY_TASK_ID % 10))]}
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" \
  python nerfstudio/scripts/train.py "$METHOD" --vis tensorboard --output-dir "$RUN/models" --experiment-name "seq$SCENE" \
  pandaset-data --data "$PANDASET" --sequence "$SCENE"
# Check the flag order once with: python nerfstudio/scripts/train.py splatad --help
