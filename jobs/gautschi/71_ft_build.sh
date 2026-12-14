#!/bin/bash
# CPU only (a login node is fine, about 10 min). Sensor-frame sweeps + labels for A, B1, B2, then one
# train info per (variant, fold). Folds: 5 x 2 test scenes, in SCENES order.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
apptainer exec --cleanenv "$SIF" echogap-ft build "$PANDASET" "$FT/renders" "$FT/data" --scenes $SCENES --offsets $FT_OFFSETS --max-scans "$FT_SCANS"
apptainer exec --cleanenv "$SIF" echogap-ft infos "$FT/data" --folds 5
