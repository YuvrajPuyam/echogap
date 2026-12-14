# One-time setup (by hand, on Gautschi)

1. `source config.sh && mkdir -p $ECHOGAP_ROOT $RUN $HF_HOME $TORCH_HOME $PIP_CACHE_DIR $APPTAINER_CACHEDIR`
2. PandaSet (public mirror, CC-BY-4.0, 44.5 GB zip): `hf download georghess/pandaset pandaset.zip --repo-type dataset --local-dir $ECHOGAP_ROOT/dl`, then unzip and move the sequences to `$PANDASET`. Delete the zip after.
3. neurad-studio: `git clone https://github.com/georghess/neurad-studio $NEURAD_STUDIO` (main already has PR #93).
4. Container: in `$NEURAD_STUDIO/apptainer_recipe`, set `TCNN_CUDA_ARCHITECTURES="90"` (keep your PR #92 fixes: `--no-build-isolation`, the dataclass-wizard pin), then `apptainer build $SIF apptainer_recipe` in a build job.
5. Check the GPU stack on one H100 before any array job:
   `apptainer exec --nv $SIF python -c "import torch, tinycudann; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"`
6. mmdet3d + CenterPoint: install mmdet3d (>= 1.4) and mmcv for the image's torch/CUDA into an overlay on `$SCRATCH`, then
   `mim download mmdet3d --config centerpoint_pillar02_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d --dest $ECHOGAP_ROOT/checkpoints`
   and point `CENTERPOINT_CKPT` at the downloaded .pth. Record its sha256 in the run notes. (The config name is the one `echogap/detect.py` loads; the source of the original checkpoint was not recorded, so check that `mim download` gets the same file before mixing old and new numbers.)
7. `pip install -e .` of this repo inside the overlay (for `echogap-*` commands).
