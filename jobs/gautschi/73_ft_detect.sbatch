#!/bin/bash
#SBATCH --job-name=echogap-ft-detect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:00:00
#SBATCH --array=0-15
# Tasks 0-14: fine-tuned detector (variant, fold) on its fold's TEST scenes only.
# Task 15: the original nuScenes detector on all scenes (the 'base' row).
# Test sets: real held-out sweeps (main) and SplatAD renders of the same frames at the recorded pose.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
OUT="$FT/det"; mkdir -p "$OUT"
run() {  # name, scenes, detector args...
  local name=$1 scenes=$2; shift 2
  local real=() rend=()
  for s in $scenes; do real+=("$FT/data/bins/$s"/f*_real.bin); rend+=("$FT/data/bins/$s"/f*_dx0_dy0_dz0.bin); done
  apptainer exec --cleanenv --nv "$SIF" echogap-detect "$@" "$OUT/${name}_real.json" "${real[@]}"
  apptainer exec --cleanenv --nv "$SIF" echogap-detect "$@" "$OUT/${name}_render.json" "${rend[@]}"
}
if [ "$SLURM_ARRAY_TASK_ID" -eq 15 ]; then
  run base "$SCENES" "$CENTERPOINT_CKPT"
else
  V=(A B1 B2); VAR=${V[$((SLURM_ARRAY_TASK_ID / 5))]}; FOLD=$((SLURM_ARRAY_TASK_ID % 5))
  TEST=$(python3 -c "import json;print(' '.join(json.load(open('$FT/data/folds.json'))[$FOLD]['test']))")
  D="$FT/detectors/${VAR}_fold${FOLD}"
  run "${VAR}_fold${FOLD}" "$TEST" --config "$D/ft_config.py" "$D/final.pth"
fi
