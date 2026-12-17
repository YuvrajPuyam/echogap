#!/bin/bash
#SBATCH --job-name=eg-side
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
out="$PWD/side/$scene"
mkdir -p "$out"
# The vehicle moves toward local -y. Local +x points to the driver's left.
# Re-render the origin to check that the cached views use this same model.
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" \
  echogap-render "${configs[0]}" "$scene" "$out" 10 0,0,0 3,0,0 -3,0,0
for k in {00..09}; do
  for dx in 1 -1 2 -2; do
    file="${scene}_s${k}_dx${dx}_dy0_dz0.bin"
    test -s "$FT/renders/$file"
    ln -s "$FT/renders/$file" "$out/$file"
  done
done
echo "SIDE_OK $scene"
