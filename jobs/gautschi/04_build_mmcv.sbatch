#!/bin/bash
#SBATCH --job-name=echogap-mmcv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --time=02:00:00
# The mmcv 2.1.0 cu118 wheel has no sm_90 kernels ("no kernel image is available" on H100).
# Builds mmcv 2.1.0 from source (src/mmcv-2.1.0, the v2.1.0 GitHub tag) for sm_80 + sm_90 with the
# container's nvcc 11.8 and torch 2.0.1, installs it into the overlay over the wheel, then checks a
# CUDA op on this H100. Run once, before 06_smoke.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
SRC="$ECHOGAP_ROOT/src/mmcv-2.1.0"
export APPTAINERENV_MMCV_WITH_OPS=1 APPTAINERENV_FORCE_CUDA=1 APPTAINERENV_MAX_JOBS=14
export APPTAINERENV_TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX"
X() { apptainer exec --cleanenv --nv "$SIF" "$@"; }
rm -rf "$SRC/build"
X bash -c "cd '$SRC' && python -m pip install --no-build-isolation --no-deps --upgrade --target '$OVERLAY' ."
X python -c "
import torch, mmcv
from mmcv.ops import Voxelization
v = Voxelization([0.2, 0.2, 8], [-51.2, -51.2, -5, 51.2, 51.2, 3], 20, 30000).cuda()
p = torch.rand(1000, 5, device='cuda') * 10
print('mmcv', mmcv.__version__, 'Voxelization on', torch.cuda.get_device_name(0), 'ok:', [t.shape for t in v(p)])"
echo MMCV_BUILD_OK
