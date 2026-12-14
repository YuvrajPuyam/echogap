#!/bin/bash
# CPU only. Pools the 5 folds (each scene is a test scene exactly once) and scores every detector on
# real held-out sweeps; the ':render' rows score the same detectors on SplatAD renders (Real2Sim).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
D="$FT/det"; args=(base="$D/base_real.json" base:render="$D/base_render.json")
for V in A B1 B2; do for F in 0 1 2 3 4; do
  args+=("$V=$D/${V}_fold${F}_real.json" "$V:render=$D/${V}_fold${F}_render.json")
done; done
apptainer exec --cleanenv "$SIF" echogap-ft-score "$FT/data" "$PANDASET" "$FT/score" --det "${args[@]}"
