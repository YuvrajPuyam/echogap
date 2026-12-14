# Running EchoGap on Gautschi (H100)

Templates, not yet run on Gautschi. Fill in `config.sh` first. Partition and account names come from `slist`; per-user GPU limits on the AI partition changed on 2026-11-02 (rcac.purdue.edu/news/7941), and they decide how many scenes train at once.

## Order

| Step | Script | Needs a GPU | What it does |
|---|---|---|---|
| 0 | `00_setup.md` (by hand) | build only | PandaSet, container rebuilt for H100, CenterPoint checkpoint |
| 1 | `10_train.sbatch` (array, 20 tasks) | yes | SplatAD and NeuRAD on the 10 scenes |
| 2 | `20_render.sbatch` (array, 20 tasks) | yes | `echogap-render` at the 5 sensor poses |
| 3 | `30_prep.sh` | no | real sweeps, noise floor, neighbour frame, copy-real, channel swap |
| 4 | `40_detect.sbatch` | yes | CenterPoint on every sweep |
| 5 | `50_score.sh` | no | agreement, ground truth, paired tests, diagnosis |
| 6 | `60_figures.sbatch` | yes | README figures with the NeuRAD panel (lidar and camera, scene 028) |

## Time on the A30s (Gilbreth job history), for planning

| Job | A30 time | H100 estimate |
|---|---|---|
| SplatAD training, 30k iterations, 1 scene | 1 h 52 min to 2 h 05 min | about 30 to 60 min |
| NeuRAD training, 1 scene | 2 h 39 min to 3 h 45 min | about 45 min to 1 h 30 min |
| Full sweep: render 500 + detect 600 + score | 45 min | about 15 to 25 min |
| Container build | 42 min | similar (CPU-bound) |

H100 numbers are estimates: 3DGS rasterization and hash-grid encoding are mostly memory-bound, and H100 has about 2 to 3.5 times the A30's memory bandwidth (PCIe vs SXM). Check which H100 variant the nodes have with `nvidia-smi`. With 8 GPUs per node, the 20 training runs take about 3 waves of 8, if the partition limits allow it.

## Risks to check on the first job

1. **tiny-cuda-nn (NeuRAD) is built for GPU architectures 80 and 86 only** (`TCNN_CUDA_ARCHITECTURES="86;80"` in the Apptainer recipe). H100 is 90. Rebuild with `TCNN_CUDA_ARCHITECTURES="90"` (CUDA 11.8 in the image supports it).
2. **gsplat / SplatAD kernels** compile on first use for the GPU they run on, so they should work. The first run is slower while they compile.
3. **mmcv CUDA ops** (CenterPoint voxelization, NMS) in the mmdet3d overlay were compiled on an A30. If detection fails with "no kernel image is available for execution on the device", rebuild mmcv with `TORCH_CUDA_ARCH_LIST="9.0"`.
4. Home quota on Gilbreth was full (100.8%). Keep caches (`HF_HOME`, `TORCH_HOME`, pip, Apptainer cache) on `$SCRATCH` from the start.

## Detector fine-tuning study (A, B1, B2)

Does training on SplatAD renders give a detector that works on **real** sweeps?

| Variant | Training data (training scenes of a fold, 40 held-out frames each) |
|---|---|
| A | real Pandar64 sweeps (the control) |
| B1 | SplatAD renders of the same frames, recorded sensor pose |
| B2 | B1 + renders with the sensor moved 1 m and 2 m to each side (5x the sweeps) |

Same start (nuScenes CenterPoint), recipe and number of iterations for all three. Test: real sweeps of
the fold's 2 test scenes (main) and SplatAD renders of them (Real2Sim). 5 folds, so each scene is
tested once, by detectors that never saw any frame of it. Metrics: EchoGap GT recall and UniSim-style
vehicle AP at BEV IoU 0.1/0.3/0.5/0.7/0.8, with scene-bootstrap CIs and paired differences.

| Step | Script | GPU | What it does |
|---|---|---|---|
| 7 | `70_ft_render.sbatch` (10 tasks) | yes | SplatAD renders, 40 frames x 5 poses per scene |
| 8 | `71_ft_build.sh` | no | sensor-frame sweeps + labels, then 15 train infos |
| 9 | `72_ft_train.sbatch` (15 tasks) | yes | fine-tune: 3 variants x 5 folds |
| 10 | `73_ft_detect.sbatch` (16 tasks) | yes | each detector on its test scenes; task 15 = nuScenes baseline |
| 11 | `74_ft_score.sh` | no | `ft/score/ft_summary.json` |

Not yet run anywhere: `scripts/ft_train.py` and `--config` in `echogap-detect` need mmdet3d, which is
only in the container. Before the full array, run `python scripts/ft_train.py <info> <dir> <ckpt> --dry-run`,
then one task (`--array=0`), and check the loss falls and `final.pth` loads in `echogap-detect --config`.
The data builder and scorer are tested locally (`tests/test_ft.py`; scene 028 reproduces `echogap-gt`).

Side benefit: the 70_ renders are also true sideways moves for the benchmark itself. The original
moved poses (`OFFSETS`, 0,1,0 to 0,3,0) are along the lidar y axis, which is the driving direction.
