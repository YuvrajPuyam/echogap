#!/bin/bash
#SBATCH --job-name=eg-fixed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=00:20:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="$(dirname "$PWD")"
source "$root/config.sh"
sha256sum -c "$root/software.sha256"
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_OMP_NUM_THREADS=4
apptainer exec --cleanenv --nv "$SIF" python -u "$PWD/fixed_noise.py" "$root" "$PWD"
bins=("$PWD"/inputs/*.bin)
[[ ${#bins[@]} -eq 300 ]]
apptainer exec --cleanenv --nv "$SIF" echogap-detect "$CENTERPOINT_CKPT" "$PWD/fixed.json" "${bins[@]}"
sha256sum checks.json fixed.json > output.sha256
echo FIXED_COMPLETE
