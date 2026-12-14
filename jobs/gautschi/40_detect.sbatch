#!/bin/bash
#SBATCH --job-name=echogap-detect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=02:00:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
for D in sweeps_splatad sweeps_neurad prep/real prep/floor prep/neighbour prep/swap_splatad prep/swap_neurad; do
  N=$(echo "$D" | tr / _)
  apptainer exec --cleanenv --nv "$SIF" echogap-detect "$CENTERPOINT_CKPT" "$RUN/det_$N.json" "$RUN/$D"/*.bin
done
# copy-real needs no detector run: its sweeps equal prep/real (checked by echogap-validate and the prep tests).
