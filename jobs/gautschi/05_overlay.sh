#!/bin/bash
# One-time, on a login node (no GPU needed): install mmdet3d 1.4 and this repo into $OVERLAY with
# `pip install --target`, using the container's Python 3.10 / torch 2.0.1+cu118. The mm* packages go in
# with --no-deps so pip cannot replace the image's torch/numpy; the few missing pure-Python deps follow.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/config.sh"
mkdir -p "$OVERLAY"
X() { apptainer exec --cleanenv "$SIF" "$@"; }
X python -m pip --version
X python -m pip install -q --target "$OVERLAY" --no-deps mmengine==0.10.4 mmdet==3.3.0 mmdet3d==1.4.0 \
  mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
# nerfstudio in the image imports JSONSerializable, which dataclass-wizard 0.23 removed
X python -m pip install -q --target "$OVERLAY" --no-deps "dataclass-wizard<0.23"
X python -m pip install -q --target "$OVERLAY" --no-deps addict yapf==0.40.1 termcolor terminaltables pycocotools \
  plyfile lyft_dataset_sdk descartes fire
X python -m pip install -q --target "$OVERLAY" --no-deps --upgrade "$ECHOGAP_REPO"
# smoke: imports only (CPU); GPU ops are checked by 06_smoke.sbatch
X python -c "import mmcv, mmdet3d, mmcv.ops; from mmdet3d.apis import LidarDet3DInferencer; import echogap.ftdata; print('mmcv', mmcv.__version__, 'mmdet3d', mmdet3d.__version__, 'OVERLAY_OK')"
# the fine-tuning config builds without a GPU
X python "$ECHOGAP_REPO/scripts/ft_train.py" /dev/null "$ECHOGAP_ROOT/logs/ft_dryrun" "$CENTERPOINT_CKPT" --dry-run
X bash -c "cd $NEURAD_STUDIO && python nerfstudio/scripts/train.py splatad pandaset-data --help >/dev/null && echo NERFSTUDIO_CLI_OK"
