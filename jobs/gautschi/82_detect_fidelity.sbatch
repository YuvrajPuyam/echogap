#!/bin/bash
#SBATCH --job-name=eg-detect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=00:40:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=4
sha256sum "$CENTERPOINT_CKPT" "$OVERLAY/echogap/detect.py" "$OVERLAY/echogap/render.py" \
  "$_P/models/splatad.py" "$_P/data/datamanagers/full_images_lidar_datamanager.py" > software.sha256
apptainer exec --cleanenv --nv "$SIF" python -u "$PWD/prepare_fidelity.py" "$PWD" "$FT/renders"
bins=("$PWD"/inputs/*.bin)
[[ ${#bins[@]} -eq 1400 ]]
apptainer exec --cleanenv --nv "$SIF" echogap-detect "$CENTERPOINT_CKPT" "$PWD/detections.json" "${bins[@]}"
echo DETECTION_COMPLETE
