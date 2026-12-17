# EchoGap submission format (version 1)

EchoGap scores **any** lidar simulator, not only neurad-studio models. Stages B (detect) and C (score) read only point files, so a simulator takes part by writing one file per query. `echogap/render.py` is one producer of this format: the neurad-studio adapter.

```
echogap-queries   ->  queries.json  ->  your simulator  ->  submission dir  ->  echogap-validate  ->  echogap-detect / aggregate / gt
```

## 1. What the benchmark gives you

`echogap-queries <pandaset_root> queries.json` lists every query:

| Field | Meaning |
|---|---|
| `scene`, `scan`, `frame` | PandaSet sequence, eval-scan index (0 to 9), PandaSet frame (`eval_frames()[scan]`: 1, 3, 5, ...) |
| `lidar_to_world` | 4x4 pose of the Pandar64 at the true pose of that frame (front-camera pose x PandaSet extrinsic, as neurad-studio) |
| `offset_lidar_m` | Sensor translation in that lidar frame: (0,0,0), (0,1,0), (0,2,0), (0,3,0), (0,0,1) |
| `file` | The file name your sweep must have |

**Sensor direction.** The default positive y offsets move the sensor backward. Use `echogap-queries --sideways <pandaset_root> queries.json` for the recorded pose and 1, 2 and 3 m on both sides. Positive lidar x is left. Negative lidar x is right.

**Training data.** You may train on every PandaSet frame of the scene **except** `eval_frames()` (odd frames 1 through 77 plus frame 78). Eval frames must not be used for training in any form.

## 2. What you return

A directory with one file per query plus `submission.json`.

**Sweep files.** `float32`, little-endian, N x 5 rows of `x, y, z, intensity, t`:
- `x, y, z` in metres, in the **original lidar frame of the true pose**, even when the query moves the sensor. (Render from the moved sensor, then express the points in the original frame. This keeps object positions comparable across poses.)
- `intensity` from 0 to 255.
- `t` may be 0.
- Leave dropped rays out. Do not return probabilities: make your own hard drop decision.
- Points closer than (|x| < 1, |y| < 2, |z| < 2) m are ignored, as in the real sweeps.

**`submission.json`:**

| Key | Type | Meaning |
|---|---|---|
| `method` | string | Name and version |
| `format_version` | string | `"1"` |
| `beam_pattern` | `"real"` or `"own"` | `real`: rays cast along the real sweep's ray directions. `own`: your own Pandar64 model. Scores are reported separately for the two |
| `uses_gt_actor_boxes` | bool | Whether the scene model used the annotated cuboids of moving actors. SplatAD and NeuRAD do. Reported next to every score |

## 3. Checks

`echogap-validate <submission_dir> queries.json` fails the submission on: a missing file, a size that is not a multiple of 5 floats, non-finite values, intensity outside 0 to 255, or a ground plane that is not 1 to 3 m below the origin (points not in the original lidar frame). It warns on unusual point counts and on intensity that looks like 0 to 1.

## 4. Reference baselines

| Baseline | Command | Why it is there |
|---|---|---|
| copy-real | `echogap-baseline copy-real` | Returns the real sweep for every pose. It reproduces EchoGap's real sweeps exactly. It scores agreement F1 1.0 at every pose by construction, so **agreement at a moved pose measures detection stability, not novel-view correctness**. The ground-truth anchor (`echogap-gt`) has the same blind spot: single-pass data has no real sweep from a moved pose |
| neighbour frame | planned | Nearest training sweep moved into the eval frame by ego poses. Shows how hard the true-pose column really is |

## 5. Known limits of version 1

- One dataset (PandaSet), one sensor (Pandar64), one detector (CenterPoint pillar, nuScenes weights, single sweep).
- The real beam pattern is not yet shipped as a file: `beam_pattern: real` methods currently need the neurad-studio dataparser to get the ray directions.
- Moved poses have no real reference (see copy-real above). Multi-traversal data would fix this.
