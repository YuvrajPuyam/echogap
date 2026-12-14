#!/bin/bash
# CPU only. Builds every non-rendered detector input. Run after 20_render (swap needs SplatAD renders).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
P="$RUN/prep"
echogap-prep real "$PANDASET" "$P/real"
echogap-prep floor "$P/real" "$P/floor"
echogap-prep neighbour "$PANDASET" "$P/neighbour"
echogap-queries "$PANDASET" "$RUN/queries_v1.json"
echogap-baseline copy-real "$PANDASET" "$RUN/queries_v1.json" "$P/copy_real"
echogap-validate "$P/copy_real" "$RUN/queries_v1.json"
echogap-prep swap "$P/real" "$RUN/sweeps_splatad" "$P/swap_splatad"
echogap-prep swap "$P/real" "$RUN/sweeps_neurad" "$P/swap_neurad"
