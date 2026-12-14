#!/bin/bash
#SBATCH --job-name=echogap-figures
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=02:00:00
# README reconstruction figures with the NeuRAD panel. Needs NeuRAD trained on 028 (10_train.sbatch,
# array task 13) and the real front-camera JPGs of 028 in $PANDASET/028/camera/front_camera.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
F="$RUN/figures"; mkdir -p "$F"
CFG=$(ls -t "$RUN/models/seq028/neurad"/*/config.yml | head -1)
X() { apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" "$@"; }
X echogap-render "$CFG" 028 "$F/neurad_lidar" 10 0,0,0          # lidar, recorded pose, 10 held-out scans
X echogap-detect "$CENTERPOINT_CKPT" "$F/det_neurad.json" "$F/neurad_lidar"/*_dx0_dy0_dz0.bin
X python "$ECHOGAP_ROOT/echogap/scripts/render_rgb.py" "$CFG" "$F/neurad_028_path.mp4" 0 0,0,0   # sensor 0 = front camera
# CPU part (inside or outside the container):
python "$ECHOGAP_ROOT/echogap/scripts/make_recon_figures.py" lidar "$F/lidar_028.gif" --real "$RUN/sweeps_splatad" \
  --splatad "$RUN/sweeps_splatad" --neurad "$F/neurad_lidar" --scans 0 1 2 3 4 5 6 7 8 9 \
  --detections "$RUN/det_sweeps_splatad.json" "$F/det_neurad.json"
python "$ECHOGAP_ROOT/echogap/scripts/make_recon_figures.py" rgb "$F/rgb_028.gif" --real-cam "$PANDASET/028/camera/front_camera" \
  --splatad-mp4 "$ECHOGAP_ROOT/echogap/docs/media/rgb_seq028_path_vs_lat2m.mp4" --neurad-mp4 "$F/neurad_028_path.mp4" \
  --frames 1 3 5 7 9 11 13 15 17 19
