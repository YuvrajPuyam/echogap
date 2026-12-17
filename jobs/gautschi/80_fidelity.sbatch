#!/bin/bash
#SBATCH --job-name=eg-rays
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=00:20:00
#SBATCH --array=0-9%2
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
read -ra scenes <<< "$SCENES"
scene=${scenes[$SLURM_ARRAY_TASK_ID]}
configs=("$RUN/models/seq$scene/splatad/"*/config.yml)
[[ ${#configs[@]} == 1 && -f "${configs[0]}" ]]
out="$PWD/rays/$scene"
mkdir -p "$out"
cp "${configs[0]}" "$out/config.yml"
sha256sum "${configs[0]}" "$(dirname "${configs[0]}")/nerfstudio_models/step-000030000.ckpt" > "$out/checksums.txt"
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" \
  python -u "$PWD/capture_fidelity.py" "${configs[0]}" "$scene" "$out" --side "$PWD/side/$scene"
echo "CAPTURE_OK $scene"
