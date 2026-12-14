#!/bin/bash
#SBATCH --job-name=echogap-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=01:30:00
# One H100, before anything else in the chain: GPU stack, gsplat lidar kernel JIT for sm_90, mmcv CUDA ops,
# and CenterPoint on one real PandaSet sweep. The rest of the chain depends on this job (afterok).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
X() { apptainer exec --cleanenv --nv "$SIF" "$@"; }
X python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); assert torch.cuda.is_available()"
X python -c "import gsplat; from gsplat.rendering import lidar_rasterization, rasterization; print('gsplat ok')"
X python -c "
import torch
from mmcv.ops import Voxelization
v = Voxelization([0.2, 0.2, 8], [-51.2, -51.2, -5, 51.2, 51.2, 3], 20, 30000).cuda()
p = torch.rand(1000, 5, device='cuda') * 10
print('mmcv Voxelization on GPU ok:', [t.shape for t in v(p)])"
# 300 SplatAD iterations on scene 028: exercises tcnn (PTX JIT on sm_90), the gsplat camera + lidar kernels
# (torch JIT for sm_90) and the PandaSet parser, and leaves both JIT caches warm for the 10-task array.
apptainer exec --cleanenv --nv --pwd "$NEURAD_STUDIO" "$SIF" python nerfstudio/scripts/train.py splatad \
  --output-dir "$RUN/smoke/models" --experiment-name seq028 --max-num-iterations 300 --vis tensorboard \
  pandaset-data --data "$PANDASET" --sequence 028
mkdir -p "$RUN/smoke"
X echogap-prep real "$PANDASET" "$RUN/smoke" --scenes 028 >/dev/null
B=$(ls "$RUN/smoke"/*.bin | head -1)
X echogap-detect "$CENTERPOINT_CKPT" "$RUN/smoke/det.json" "$B"
echo SMOKE_OK
