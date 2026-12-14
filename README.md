# EchoGap

**A Detection-Based Benchmark For Lidar Reconstruction Methods**

EchoGap scores a lidar reconstruction method by what a 3D object detector finds in the sweeps it re-simulates. It compares those detections with the real sweep and with labelled objects, at the recorded sensor pose and at moved poses. Any simulator that writes sweeps in the [EchoGap format](docs/SUBMISSION.md) can be scored.

Built on [neurad-studio](https://github.com/georghess/neurad-studio). Two upstream fixes merged: lidar rendering for SplatAD ([#93](https://github.com/georghess/neurad-studio/pull/93)) and the Apptainer build ([#92](https://github.com/georghess/neurad-studio/pull/92)).

## Reconstructions

EchoGap trains a scene model on each PandaSet log and renders the sensors again. Each panel shows a held-out frame, with the real and re-simulated data from the same viewpoint.

### Lidar

<p align="center">
  <img src="docs/media/lidar_real_vs_splatad_028.gif" width="100%" alt="Real Pandar64 sweep next to the SplatAD re-simulated sweep of the same held-out scan, PandaSet scene 028, seen from the same virtual camera behind the car, coloured by return intensity, with CenterPoint detection boxes">
</p>

Real Pandar64 sweep and the re-simulated sweep, seen from one virtual camera behind and above the car. Colour is the return intensity, on one scale for all panels. White boxes are the detections of the same CenterPoint model on each sweep (score ≥ 0.5).

### Camera

<p align="center">
  <img src="docs/media/rgb_real_vs_splatad_028.gif" width="100%" alt="Real front-camera image next to the SplatAD render of the same held-out frame, PandaSet scene 028">
</p>

Real front camera and the render from the same camera pose. The same scene model produces both the lidar and the camera output.

Clips from moved camera poses (2 m to the right): [Scene 001](docs/media/rgb_seq001_path_vs_lat2m.mp4) · [Scene 016](docs/media/rgb_seq016_path_vs_lat2m.mp4) · [Scene 028](docs/media/rgb_seq028_path_vs_lat2m.mp4).

## Main Result

<p align="center">
  <img src="docs/media/result_main.png" width="100%" alt="Two panels. a: ground-truth recall per sensor pose; the real sweep is a line at 0.54, the re-simulated sweeps sit between 0.34 and 0.37. b: detection agreement F1 per pose, from 0.61 at the recorded pose to 0.55 at 1 m up, far below a geometry-only reference of at least 0.91.">
</p>

- At the recorded pose, the detector finds **54%** of labelled objects in the real sweep and **37%** in the re-simulated sweep (gap −16 points, 95% CI [−22, −11]).
- What it does detect is as correct as on real data ([precision](https://en.wikipedia.org/wiki/Precision_and_recall) 0.88 real, 0.89 re-simulated). The re-simulated sweep loses objects; it does not invent them.
- Moving the sensor up to 3 m back along the path adds little (gap −18 points at 3 m, 95% CI [−23, −13]). Most of the gap is already there at the recorded pose.
- Adding SplatAD's measured range error and point loss to the **real** sweep keeps agreement at 0.91 or more. The re-simulated sweep reaches 0.61. So the geometric error that reconstruction papers report explains only a small part of the gap.

<sub>Labelled objects: detectable classes, within 50 m, at least 5 real points. CenterPoint uses nuScenes weights with no fine-tuning, so real recall is modest; the comparison is what matters. Recall pools all objects; the gap is the mean over scans of the per-scan difference, so it can differ from the pooled values by a point. CIs resample whole scenes.</sub>

## How It Works

EchoGap runs one detector on two versions of the same lidar scan: the real sweep and the re-simulated sweep. It then compares the detections. The stages exchange plain files, so a simulator, a detector or a scorer can be replaced on its own.

```mermaid
flowchart LR
  P[PandaSet log] --> Q[echogap-queries<br/>scans + sensor poses]
  Q --> S[Simulator<br/>echogap-render or your own]
  S --> V[echogap-validate]
  P --> R[echogap-prep real<br/>real sweeps]
  V --> D[echogap-detect<br/>CenterPoint]
  R --> D
  D --> G[echogap-gt<br/>recall vs labels]
  D --> A[echogap-aggregate<br/>agreement vs real]
  A --> C[echogap-compare<br/>paired tests]
  D --> X[echogap-diagnose<br/>per-object causes]
```

| Stage | Command | Output |
|---|---|---|
| 1. Queries | `echogap-queries` | `queries.json`: scene, scan, sensor pose, file name per sweep |
| 2. Re-simulate | `echogap-render` (neurad-studio adapter) or any simulator | One sweep per query: `float32` x, y, z, intensity, t |
| 3. Check | `echogap-validate` | Pass or fail: missing files, units, intensity range, sensor frame |
| 4. Real reference | `echogap-prep real` | Real sweeps of the same scans |
| 5. Detect | `echogap-detect` | Boxes, scores, classes per sweep |
| 6. Score | `echogap-gt`, `echogap-aggregate` | Recall and precision vs labels; agreement F1 vs real detections; 95% scene CIs |
| 7. Compare | `echogap-compare` | Paired difference, CI, number of scenes in favour |
| 8. Diagnose | `echogap-diagnose`, `echogap-prep floor`, `echogap-prep swap` | Per-object point count, position and intensity; geometry-only and channel-swap sweeps |

**Design**

- **Simulator-agnostic:** Stages 5 to 8 read only point files. neurad-studio is one adapter; the [submission format](docs/SUBMISSION.md) admits any simulator.
- **Detector-replaceable:** `echogap-detect --config` loads another mmdet3d config and checkpoint. The fine-tuning study uses this.
- **GPU only where needed:** Re-simulation and detection use a GPU. Queries, checks, scoring and diagnosis run on a CPU.
- **Fixed protocol:** Match radius, score thresholds and bootstrap settings sit in one versioned record (v0.3). A change to any of them changes the version.

**What each metric answers**

| Metric | Reference | Answers | Limit |
|---|---|---|---|
| **GT [recall, precision](https://en.wikipedia.org/wiki/Precision_and_recall)** | PandaSet labels | Does the detector find the labelled objects in the re-simulated sweep? | At a moved pose, the label set is the one of the recorded pose |
| **Agreement [F1](https://en.wikipedia.org/wiki/F-score)** | Detections on the real sweep | Does the detector output the same objects as on real data? | A simulator that returns the real sweep scores 1.0 at every pose. At a moved pose, agreement measures stability, not correctness |

**Setup**

| | |
|---|---|
| Data | PandaSet, Pandar64 spinning lidar, 10 scenes (001, 011, 016, 028, 053, 063, 084, 106, 123, 158) |
| Scene models | SplatAD (3D Gaussians, rasterized lidar) and NeuRAD (neural field, ray-traced lidar), trained with neurad-studio on 40 of the 80 frames |
| Scans | The first 10 held-out scans per scene (frames 1, 3, ..., 19): 100 scans per pose |
| Poses | The recorded pose; the sensor moved 1, 2 and 3 m back along the path; the sensor moved 1 m up. Re-simulated points are written in the recorded sensor frame |
| Beam pattern | SplatAD renders its own Pandar64 raster; NeuRAD casts the real rays |
| Detector | CenterPoint (pillars, nuScenes weights), no fine-tuning, the same input format for real and re-simulated sweeps |
| Match | One-to-one (Hungarian) on BEV centre distance, pairs beyond 2 m removed before assignment |
| Uncertainty | 95% CIs resample whole scenes (2,000 resamples); poses and methods are compared as paired differences |

<p align="center">
  <img src="docs/media/poses.png" width="60%" alt="Top view of the sensor poses. The recorded pose is at the centre of the car. Benchmark poses are 1, 2 and 3 m behind it along the driving direction, plus 1 m up. Fine-tuning renders are 1 and 2 m to the left and right.">
</p>

A **re-simulated sweep** is the scene model's output for a held-out scan. The **recorded pose** is where the real sensor was. A **moved pose** is the recorded pose plus an offset.

## Use Cases

| Question | What to run | What you get | Example from this repo |
|---|---|---|---|
| Is a simulator good enough for perception testing? | Stages 1 to 6 | Recall loss vs real, agreement F1, 95% CIs | Recall 0.37 vs 0.54 on real |
| Is method A better than method B, or version 2 better than version 1? | Stage 6 for both, then `echogap-compare A B` | Paired F1 difference, CI, scenes in favour | SplatAD better by 0.13 F1 |
| How far can the sensor move before detection changes? | Moved poses in stage 1, then `echogap-compare --within` | Change vs the recorded pose, per offset | 1 m up: −0.06 F1 |
| Why does the detector miss objects? | `echogap-diagnose`, `echogap-prep floor`, `echogap-prep swap` | Per-object statistics; geometry-only reference; geometry vs intensity test | 0.30 F1 not explained by geometry |
| Does a rendering metric predict perception? | Per-scene rendering error vs per-scene agreement | Rank correlation over scenes | [Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) ρ = −0.85 |
| Can re-simulated sweeps train a detector? | `echogap-ft`, `scripts/ft_train.py`, `echogap-ft-score` | Recall and vehicle AP on real scans of unseen scenes | Running |

## Results

- **Settings:** score ≥ 0.5, class-agnostic, 2 m match radius, 10 scenes, 100 scans per pose.
- **Scorer:** v0.3 unless a line says v0.2. v0.2 has no 2 m gate before assignment, so its F1 is equal or lower.
- **Paired change:** the F1 at a moved pose minus the F1 at the recorded pose, on the same scans. CI resamples whole scenes.
- **Scenes worse:** how many of the 10 scenes have a negative paired change.

**SplatAD, all poses**

| Pose | GT recall, real | GT recall, re-simulated | Recall gap [95% CI] | Agreement F1 [95% CI] | Paired change [95% CI] | Scenes worse |
|---|---|---|---|---|---|---|
| Recorded | 0.537 | 0.368 | −0.162 [−0.220, −0.112] | 0.610 [0.539, 0.671] | | |
| 1 m back | 0.537 | 0.364 | −0.164 [−0.215, −0.118] | 0.601 [0.534, 0.662] | −0.008 [−0.030, +0.011] | 5 |
| 2 m back | 0.537 | 0.358 | −0.173 [−0.225, −0.128] | 0.592 [0.531, 0.647] | −0.017 [−0.033, −0.002] | 7 |
| 3 m back | 0.537 | 0.354 | −0.177 [−0.229, −0.132] | 0.568 [0.508, 0.625] | −0.041 [−0.059, −0.021] | 9 |
| 1 m up | 0.537 | 0.344 | −0.191 [−0.238, −0.154] | 0.550 [0.495, 0.604] | −0.059 [−0.091, −0.024] | 9 |

<sub>Recall gap: mean over scans of re-simulated minus real recall. Sources: `results/v0.3/gt_10scenes/gt_summary.md`, `results/v0.3/run1_splatad/summary.json`, `within.json`.</sub>

### Sensor Pose

<p align="center">
  <img src="docs/media/pose_effect.png" width="80%" alt="Paired change in agreement F1 versus the recorded pose for SplatAD: 1 m back -0.008, worse in 5 of 10 scenes; 2 m back -0.017, 7 of 10; 3 m back -0.041, 9 of 10; 1 m up -0.059, 9 of 10. Grey dots show each scene.">
</p>

- **Back along the path:** no measurable change at 1 m (the CI includes 0). The change grows to −0.041 at 3 m.
- **1 m up:** −0.059, the largest change. All pose changes are below 0.06, against a 0.30 gap at the recorded pose ([Geometry-Only Reference](#geometry-only-reference)).
- **NeuRAD (v0.2 matching):** 3 m back −0.040 [−0.058, −0.024], the same as SplatAD. 1 m up −0.001 [−0.054, +0.047], no measurable change. The up-move cost occurs with SplatAD only; the cause is not tested.

### SplatAD Vs NeuRAD

<p align="center">
  <img src="docs/media/two_methods.png" width="100%" alt="Two panels. a: agreement F1 by pose; SplatAD from 0.59 to 0.53, NeuRAD between 0.43 and 0.48. b: paired difference SplatAD minus NeuRAD, positive at every pose, +0.125 at the recorded pose and +0.065 at 1 m up, SplatAD better in 9 or 10 of 10 scenes.">
</p>

| Pose | SplatAD F1 | NeuRAD F1 | Difference [95% CI] | Scenes SplatAD better |
|---|---|---|---|---|
| Recorded | 0.592 | 0.467 | +0.125 [+0.077, +0.171] | 9 |
| 1 m back | 0.581 | 0.483 | +0.098 [+0.060, +0.132] | 9 |
| 2 m back | 0.574 | 0.449 | +0.125 [+0.076, +0.164] | 9 |
| 3 m back | 0.547 | 0.427 | +0.120 [+0.076, +0.168] | 10 |
| 1 m up | 0.531 | 0.466 | +0.065 [+0.027, +0.117] | 9 |

- **Result:** SplatAD agrees more with the real sweep at every pose. No CI includes 0.
- **Smallest difference:** 1 m up (+0.065), where NeuRAD has no pose cost and SplatAD has.
- **Like for like:** same scans, same detector, same scorer (v0.2 matching) on both sides. The SplatAD values here are therefore about 0.02 below the v0.3 table above.

<sub>Source: `results/v0.3/splatad_vs_neurad_v02matching/paired.json` (`echogap-compare`).</sub>

### Geometry-Only Reference

- **Geometry-only reference:** the real sweep with each point moved along its ray by Gaussian noise (σ = 1.2 cm), then 6.5% of points dropped at random. The detector output on it is scored against its output on the untouched real sweep.
- **Purpose:** it gives the agreement that a simulator with only this range error and point loss would get. 1.2 cm is the median range error of the SplatAD sweeps (1.23 cm).

<p align="center">
  <img src="docs/media/noise_floor.png" width="85%" alt="Horizontal bars of agreement F1: real sweep with 1.2 cm range noise 0.93; with noise and 6.5% point drop 0.91; SplatAD at the recorded pose 0.61; NeuRAD at the recorded pose 0.47. An arrow marks 0.30 between 0.91 and 0.61 as not explained by geometry.">
</p>

- **Effect of geometry error:** range noise and point drop on the real sweep lower agreement by less than 0.10: 0.929 [0.917, 0.940] with noise, 0.906 [0.893, 0.919] with noise and point drop.
- **Unexplained gap:** 0.906 − 0.610 ≈ 0.30 of F1 that range error and point loss do not cause.
- **Scorer:** the reference runs use v0.2 with scan-level CIs. The v0.3 gate never removes a match, so 0.906 is a lower bound under v0.3, and 0.30 is a lower bound on the gap.

<sub>Source: `results/run1/noise_floor.json` (`echogap-prep floor`).</sub>

### Rendering Fidelity Vs Agreement

- **Rendering fidelity:** the per-point error of the re-simulated sweep against the real sweep of the same scan: median range error, ray-drop accuracy, intensity RMSE.
- **Question:** does a scene with lower rendering error also get higher agreement?

| | This repo, 10 scenes | SplatAD paper |
|---|---|---|
| Median range error | 1.23 cm | 1 to 2 cm |
| Ray-drop accuracy | 96.7% | 92.6 to 96.7% |
| Intensity RMSE | 0.061 | 0.036 to 0.059 |

<p align="center">
  <img src="docs/media/fidelity.png" width="70%" alt="Scatter of per-scene median range error against agreement F1 at the recorded pose for 10 scenes. Scene 028 has the lowest error, 0.24 cm, and the highest F1, 0.75. Scene 011 has 1.46 cm and the lowest F1, 0.37. Spearman rho -0.85, p 0.002.">
</p>

- **Scene models:** range error and ray-drop accuracy are in the range the SplatAD paper reports. Intensity RMSE is slightly above it.
- **Rank correlation:** median range error vs agreement F1, [Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) ρ = −0.855 (p = 0.002), [Kendall](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient) τ = −0.733 (p = 0.002), n = 10 scenes. Ray-drop accuracy vs F1: ρ = +0.56 (p = 0.09).
- **Extremes:** scene 028 has the lowest error (0.24 cm) and the highest F1 (0.75). Scene 011 has the lowest F1 (0.37) at 1.46 cm.
- **With the geometry-only reference:** range error predicts the order of the scenes. Adding that error to the real sweep does not reproduce the size of the drop. Even the best scene stays at 0.75.

<sub>SplatAD, v0.2 scorer. Sources: `results/fidelity_table.md`, `results/run1/extras.json` (`rank_correlation`).</sub>

### Detection Confidence

- **Matched pair:** a real-sweep detection (score ≥ 0.5) and the re-simulated box matched to it at score ≥ 0.3.
- **Strict recall:** share of real-sweep detections found on the re-simulated sweep at score ≥ 0.5.
- **Lenient recall:** the same share at re-simulated score ≥ 0.3.
- **Recovered:** share of strict misses that the lenient rule finds.

<p align="center">
  <img src="docs/media/confidence.png" width="100%" alt="Two panels. a: share of matched pairs with a lower re-simulated score, 79 to 81% at every pose, against a 50% line for no shift. b: recall of real-sweep detections, strict 0.47 to 0.52, lenient 0.73 to 0.77.">
</p>

| Pose | Strict recall | Lenient recall | Recovered | Pairs with lower re-simulated score | Median score change |
|---|---|---|---|---|---|
| Recorded | 0.520 | 0.773 | 53% | 80% | −0.112 |
| 1 m back | 0.513 | 0.773 | 53% | 79% | −0.113 |
| 2 m back | 0.501 | 0.765 | 53% | 80% | −0.119 |
| 3 m back | 0.488 | 0.747 | 51% | 81% | −0.122 |
| 1 m up | 0.472 | 0.728 | 49% | 79% | −0.132 |

- **Systematic shift:** 79 to 81% of matched pairs score lower on the re-simulated sweep, at every pose. With no shift, this would be about 50%.
- **Misses:** about half of the strict misses are found at score ≥ 0.3. These objects are present with a lower score. The other half have no box at score ≥ 0.3 within 2 m.
- **Pose:** the median score change grows from −0.112 (recorded) to −0.132 (1 m up).

<sub>SplatAD, v0.3 scorer. Source: `results/v0.3/run1_splatad/summary.json` (`confidence_check`).</sub>

### Object Range

<p align="center">
  <img src="docs/media/range.png" width="70%" alt="Agreement F1 by range of the real-sweep detection, 0 to 20, 20 to 40 and 40 to 80 m. Recorded pose 0.74, 0.54, 0.45. 3 m back 0.71, 0.49, 0.37. 1 m up 0.64, 0.53, 0.39.">
</p>

| Range | Real detections | Recorded | 3 m back | 1 m up |
|---|---|---|---|---|
| 0 to 20 m | 806 | 0.743 | 0.711 | 0.638 |
| 20 to 40 m | 1047 | 0.539 | 0.493 | 0.525 |
| 40 to 80 m | 353 | 0.454 | 0.374 | 0.386 |

- **Range bin:** the distance of the real-sweep detection from the sensor.
- **All poses:** agreement falls with range. At the recorded pose, 0.74 below 20 m and 0.45 beyond 40 m.
- **1 m up:** −0.10 below 20 m, −0.01 at 20 to 40 m, −0.07 beyond 40 m, against the recorded pose.
- **3 m back:** −0.03, −0.05 and −0.08 in the same bins. The loss grows with range.

<sub>SplatAD, v0.2 scorer. Source: `results/run1/extras.json` (`per_range`).</sub>

## Detection Disparity

- **Disparity**: a labelled object that CenterPoint detects on the real sweep and not on the re-simulated sweep of the same scan.
- **Matched**: a labelled object detected on both sweeps.
- **Detected**: matched one-to-one to a box with score ≥ 0.5 and BEV centre distance ≤ 2 m, class-agnostic.
- **Best score**: the highest score of any box (score ≥ 0.05) with BEV centre within 2 m of the object, without one-to-one assignment.

<sub>Scene 028 (best reconstructed of 10), recorded pose, labelled objects detected on the real sweep: 185. Source: `results/v0.3/diagnosis_028/diagnosis.md` (`echogap-diagnose`).</sub>

<p align="center">
  <img src="docs/media/disparity_range.png" width="85%" alt="Stacked bars of labelled objects detected on the real sweep in scene 028, by range: 0 to 20 m, 8 of 102 are disparities (8%); 20 to 40 m, 34 of 77 (44%); 40 to 50 m, 3 of 6 (50%).">
</p>

**Matched vs disparity objects** (medians)

| | Matched | Disparity |
|---|---|---|
| Objects | 140 | 45 |
| Range | 15.5 m | 26.9 m |
| Real points on object | 834 | 302 |
| Re-simulated / real points | 1.05 | 1.02 |
| Re-simulated to real point distance | 4.9 cm | 8.7 cm |
| Intensity, real / re-simulated | 8.6 / 12.0 | 12.1 / 14.0 |
| Best score, real | 0.79 | 0.63 |
| Best score, re-simulated | 0.71 | 0.40 |

- Disparity rate rises with range: 8% below 20 m, 44% at 20 to 40 m.
- Point count on disparity objects matches the real sweep (ratio 1.02). Disparities are not caused by missing points.
- Best score drops 0.23 on disparities and 0.08 on matched objects.
- Point distance is larger on disparities (8.7 vs 4.9 cm), but disparities are also farther (26.9 vs 15.5 m). A range-matched comparison separates the two.

**Next test.** Channel swap: real geometry with re-simulated intensity, and re-simulated geometry with real intensity, on the same scans (`echogap-prep swap`).

## Future Work

**Training a detector on re-simulated sweeps**

- **Question:** does a detector fine-tuned on SplatAD sweeps work on real sweeps?
- **Variants:** the same start, recipe and iterations for all three.

| Variant | Training data: 40 held-out frames per training scene |
|---|---|
| A (control) | Real Pandar64 sweeps |
| B1 | SplatAD sweeps of the same frames, recorded pose |
| B2 | B1 plus SplatAD sweeps with the sensor moved 1 m and 2 m to each side (5x the sweeps) |

- **Start:** CenterPoint with nuScenes weights.
- **Recipe:** AdamW, lr 5e-5, warm-up then cosine decay, 4,000 iterations, batch 8.
- **Split:** 5 folds of 2 test scenes. Each scene is tested once, by detectors that saw none of its frames, real or re-simulated. 15 detectors (3 variants × 5 folds), plus the nuScenes model as a baseline.
- **Test data:** real sweeps of the test scenes. Secondary: SplatAD sweeps of the same scenes.
- **Metrics:** EchoGap GT recall, and vehicle AP at BEV IoU 0.1, 0.3, 0.5, 0.7 and 0.8 (UniSim protocol, here within 50 m all around). Scene-bootstrap CIs and paired differences between variants.
- **Readout:** B1 vs A shows whether re-simulated sweeps can replace real ones. B2 vs B1 shows whether extra sensor poses help.

## Run It

**Score a simulator**

```bash
echogap-queries  $PANDASET queries.json                # what to render
# your simulator writes one sweep per query into sub/
echogap-validate sub/ queries.json                     # format and frame checks
echogap-prep real $PANDASET sub/                       # real sweeps of the same scans
echogap-detect   centerpoint_nus.pth det.json sub/*.bin
echogap-gt        sub/ det.json $PANDASET out/         # recall, precision vs labels
echogap-aggregate sub/ det.json out/                   # agreement vs real, scene CIs
```

**Compare two methods or two versions**

```bash
echogap-compare outA/agreement_rows.json outB/agreement_rows.json --out cmp/ --names A B
```

A paired comparison on the same scans can serve as a regression check between simulator releases: the CI of the difference shows whether a change is real or noise.
