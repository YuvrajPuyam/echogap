#!/bin/bash
#SBATCH --job-name=echogap-render
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --array=0-19
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
read -ra S <<< "$SCENES"
METHOD=$([ "$SLURM_ARRAY_TASK_ID" -lt 10 ] && echo splatad || echo neurad)
SCENE=${S[$((SLURM_ARRAY_TASK_ID % 10))]}
CFG=$(ls -t "$RUN/models/seq$SCENE/$METHOD"/*/config.yml | head -1)
OUT="$RUN/sweeps_$METHOD"
mkdir -p "$OUT"
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" \
  echogap-render "$CFG" "$SCENE" "$OUT" 10 $OFFSETS
