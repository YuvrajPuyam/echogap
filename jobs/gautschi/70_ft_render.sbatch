#!/bin/bash
#SBATCH --job-name=echogap-ft-render
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=02:00:00
#SBATCH --array=0-9
# SplatAD renders of all 40 held-out frames of one scene, at the recorded pose and 1 m / 2 m to each side.
# Needs the SplatAD models from 10_train.sbatch (tasks 0-9).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
read -ra S <<< "$SCENES"
SCENE=${S[$SLURM_ARRAY_TASK_ID]}
CFG=$(ls -t "$RUN/models/seq$SCENE/splatad"/*/config.yml | head -1)
mkdir -p "$FT/renders"
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" \
  echogap-render "$CFG" "$SCENE" "$FT/renders" "$FT_SCANS" $FT_OFFSETS
