# EchoGap on Gautschi: edit these, then `source config.sh` in every job.
export ECHOGAP_ROOT="/scratch/gautschi/$USER/echogap"  # work tree
export PANDASET="$ECHOGAP_ROOT/pandaset"               # contains 001/, 011/, ...
export SIF="$ECHOGAP_ROOT/neurad-v3.sif"               # Gilbreth build (torch 2.0.1+cu118); gsplat kernels JIT-compile for sm_90
export NEURAD_STUDIO="/workspace/neurad-studio"        # path INSIDE the container; PR #93 files are bound over it (below)
export CENTERPOINT_CKPT="$ECHOGAP_ROOT/checkpoints/centerpoint_nus.pth"
export RUN="$ECHOGAP_ROOT/runs/v0.3"
export SCENES="001 011 016 028 053 063 084 106 123 158"
export OFFSETS="0,0,0 0,1,0 0,2,0 0,3,0 0,0,1"
export SLURM_ACCOUNT="dhic"
export GPU_PARTITION="ai"
# jobs run `apptainer exec --cleanenv`: host variables do not reach the container, only APPTAINERENV_* ones
export APPTAINERENV_HF_HOME="$ECHOGAP_ROOT/cache/hf" APPTAINERENV_TORCH_HOME="$ECHOGAP_ROOT/cache/torch" APPTAINERENV_PIP_CACHE_DIR="$ECHOGAP_ROOT/cache/pip"
export APPTAINERENV_MPLCONFIGDIR="$ECHOGAP_ROOT/cache/mpl" APPTAINERENV_XDG_CACHE_HOME="$ECHOGAP_ROOT/cache"
export APPTAINER_CACHEDIR="$ECHOGAP_ROOT/cache/apptainer"
# --- detector fine-tuning study (A, B1, B2); see 70_* to 74_* ---
export ECHOGAP_REPO="$ECHOGAP_ROOT/echogap"            # this repo (pip install -e . in the overlay)
export FT="$RUN/ft"                                    # renders, sweeps, infos, detectors, scores
export FT_OFFSETS="0,0,0 1,0,0 -1,0,0 2,0,0 -2,0,0"   # +x = LEFT of the driving direction (the car drives along -y)
export FT_SCANS=40                                     # all 40 held-out frames per scene
export FT_ITERS=4000 FT_BATCH=8 FT_LR=5e-5             # identical for A, B1, B2
# --- container wiring ---
export OVERLAY="$ECHOGAP_ROOT/overlay"                 # mmdet3d 1.4 + echogap, pip --target (see 00_setup.md)
export APPTAINERENV_PYTHONPATH="$OVERLAY"
export APPTAINERENV_PREPEND_PATH="$OVERLAY/bin"
export APPTAINERENV_TORCH_EXTENSIONS_DIR="$ECHOGAP_ROOT/torch_ext"
# neurad-studio PR #93 (aea389a9, SplatAD get_outputs_for_lidar) applied to the image's code; its 5 changed files are bound over the image's copies.
_P="$ECHOGAP_ROOT/neurad-studio-pr93/nerfstudio"
APPTAINER_BIND="$ECHOGAP_ROOT"
for f in $(cd "$_P" 2>/dev/null && find . -name "*.py" | sed 's|^\./||'); do
  APPTAINER_BIND="$APPTAINER_BIND,$_P/$f:$NEURAD_STUDIO/nerfstudio/$f"
done
export APPTAINER_BIND
# tiny-cuda-nn in the image has sm_80/86 only; on H100 it loads _86_C and the driver JIT-compiles its PTX once. Keep that cache.
export APPTAINERENV_CUDA_CACHE_PATH="$ECHOGAP_ROOT/cache/cuda" APPTAINERENV_CUDA_CACHE_MAXSIZE=4294967296
