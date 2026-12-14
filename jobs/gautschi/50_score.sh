#!/bin/bash
# CPU only. Every number in results/ comes from here.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
R="$RUN/results"; mkdir -p "$R"
python - "$RUN" <<'PY'
import json, sys, pathlib
run = pathlib.Path(sys.argv[1])
# Merge real detections into each method file so stage C finds the (real, render) pairs.
real = json.load(open(run / "det_prep_real.json"))
for m in ("splatad", "neurad"):
    d = json.load(open(run / f"det_sweeps_{m}.json"))
    d.update(real)
    json.dump(d, open(run / f"det_{m}_with_real.json", "w"))
PY
for M in splatad neurad; do
  echogap-aggregate "$RUN/sweeps_$M" "$RUN/det_${M}_with_real.json" "$R/$M" --title "$M, protocol v0.3"
  echogap-compare "$R/$M/agreement_rows.json" --within --out "$R/$M" --names "$M"
  echogap-gt "$RUN/sweeps_$M" "$RUN/det_${M}_with_real.json" "$PANDASET" "$R/${M}_gt"
done
echogap-compare "$R/splatad/agreement_rows.json" "$R/neurad/agreement_rows.json" --out "$R/splatad_vs_neurad" --names SplatAD NeuRAD
# Noise floor, neighbour baseline and channel swap reuse the same scorer: rename their sweeps to the
# render naming (e.g. *_floorA.bin -> *_dx0_dy0_dz0.bin in a separate folder) and run echogap-aggregate.
