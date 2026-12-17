# EchoGap results

[README](../README.md) · [Range noise](#range-noise) · [Sensor poses](#sensor-poses) · [Method comparison](#splatad-vs-neurad) · [Object analysis](#detection-disparity) · [Reproduction](#reproduction)

At the recorded sensor position, CenterPoint found 1,899 of 3,539 labelled observations on real scans and 1,313 on SplatAD scans. These are observations across frames. An object can appear in several frames.

## Which results go together?

| Experiment | Recorded agreement F1 | Scorer | What changed |
|---|---:|---|---|
| Current SplatAD run | 0.612 | v0.3 | New models, corrected range calibration and sideways moves |
| Earlier SplatAD run | 0.610 | v0.3 | Earlier models, backward and upward moves |
| Earlier method comparison | 0.592 for SplatAD, 0.467 for NeuRAD | v0.2 | Both methods use the earlier matching rule |

Each pose comparison uses its own recorded position as the reference. Differences use unrounded scores, so subtracting the displayed values can give a slightly different result.

## Evaluation setup

| Setting | Value |
|---|---|
| Data | PandaSet, Pandar64 spinning lidar, 10 scenes (001, 011, 016, 028, 053, 063, 084, 106, 123, 158) |
| Scene models | SplatAD (3D Gaussians, rasterized lidar) and NeuRAD (neural field, ray-traced lidar), trained with neurad-studio on 40 of the 80 frames |
| Scans | The first 10 held-out scans per scene (frames 1, 3, ..., 19): 100 scans per pose |
| Poses | Recorded pose and 1, 2 and 3 m to each side. Earlier runs used backward and upward offsets. All points use the recorded sensor frame. |
| Beam pattern | Both start from the recorded rays of each scan. SplatAD bins them into a Pandar64 azimuth-elevation raster and renders the raster. NeuRAD renders each recorded ray. At a moved pose, the rays move with the sensor |
| Detector | CenterPoint (pillars, nuScenes weights), no fine-tuning, the same input format for real and re-simulated sweeps |
| Match | One-to-one (Hungarian) on horizontal centre distance, pairs beyond 2 m removed before assignment |
| Uncertainty | 95% confidence intervals (CIs) use 2,000 resamples of whole scenes with seed 0. Differences use paired scenes. |

A **re-simulated sweep** is the scene model's output for a held-out scan. The **recorded pose** is where the real sensor was. A **moved pose** is the recorded pose plus an offset.

- **Recall** counts the share of eligible labelled observations found. Eligible objects belong to [supported classes](../echogap/gt.py), have centres within 50 m and contain at least five real points.
- **Precision against labels** counts detections within 50 m. Matches can use supported labels within 52 m without the five-point condition.
- **Agreement F1** combines precision and recall relative to detections on the real sweep. Each scan has equal weight. A simulator that copies the real scan can score 1 at any position.
- **Matching** uses scores of at least 0.5 and ignores class unless a table says otherwise. Version 0.3 excludes pairs over 2 m apart before assignment. Version 0.2 applies the distance limit after assignment.

See the [scorer](../echogap/metrics.py) and [label evaluation](../echogap/gt.py) for the matching and visibility rules.

## Current SplatAD run

The latest run used ten new SplatAD checkpoints trained for 30,000 steps each on NVIDIA H100 GPUs. Recall compares detections with PandaSet labels. Agreement F1 compares detections with those on the clean real sweep.

| Detector input | Recall | Recall loss vs real in percentage points [95% confidence interval] | Agreement F1 vs real |
|---|---:|---:|---:|
| Real scan | 53.7% | Reference | 1.000 by definition |
| Real scan with 11.10 cm median absolute range error | 41.9% | 11.8 [7.7, 15.7] | 0.685 |
| SplatAD at the recorded pose | 37.1% | 16.6 [12.5, 20.9] | 0.612 |

Recall and the change in recall both pool labelled observations. For each noisy scan, the three random seeds contribute equally. The counts were 1,480, 1,481 and 1,487 out of 3,539 observations per trial.

See [label counts by scan](../results/corrected/gt_rows.json) and [pooled recall](../results/corrected/gt_summary.json).

## Range noise

The fixed noise test moves each real point along its ray. Gaussian noise is scaled to a **median absolute range error of 11.10 cm** in each trial. The measured standard deviation is 16.46 cm. The test keeps all points and averages three trials per scan using random seeds 0, 1 and 2.

| Real scan with added noise | Mean agreement F1 [95% confidence interval] | Paired F1 difference vs SplatAD [95% confidence interval] |
|---|---:|---:|
| 11.10 cm median in every trial, all points kept | 0.685 [0.639, 0.726] | +0.073 [+0.027, +0.123] |
| Noise calibrated per scan, all points kept | 0.692 [0.627, 0.751] | +0.080 [+0.031, +0.129] |
| Noise calibrated per scan plus random point loss | 0.694 [0.629, 0.753] | +0.082 [+0.034, +0.130] |

- Random range noise reduced recall by 11.8 percentage points. This is 71% of the size of the 16.6-point drop on SplatAD sweeps. The ratio cannot establish how much of SplatAD's loss came from range errors.
- Recall on noisy sweeps exceeded SplatAD recall by 4.8 percentage points. The 95% CI [−0.3, +10.5] includes zero.
- The last two rows use each scan's own median error. The final row also removes points randomly at that scan's measured miss rate. SplatAD missed 1.36% of real returns overall.

SplatAD missed 138,644 of 10,208,578 real returns. It also produced 240,042 points on rays with no real return. Random removal cannot reproduce these extra points or the spatial pattern of misses.

<sub>See the [fixed noise trials](../results/corrected/fixed_111mm.json), [per-scan controls](../results/corrected/summary.json) and [paired recall differences](../results/corrected/readme_metrics.json). The default settings in `echogap-prep floor` belong to the earlier run.</sub>

The [verification results](../results/corrected/fixed_111mm_verification.json) cover 100 original scans and all 300 fixed noise trials.

## Rendering fidelity

| PandaSet metric | EchoGap | SplatAD paper |
|---|---:|---:|
| Median squared depth error, averaged over scans | 0.01316 m² | 0.01 m² |
| Correct predictions of whether a ray returns a point | 96.68% | 96.7% |
| Root mean square intensity error on a 0 to 1 scale | 0.0612 | 0.059 |

The [SplatAD paper, Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Hess_SplatAD_Real-Time_Lidar_and_Camera_Rendering_with_3D_Gaussian_Splatting_CVPR_2025_paper.pdf#page=7) reports **squared** depth error. The earlier EchoGap table treated square metres as metres and set the noise too low. The corrected result rounds to the published value. EchoGap evaluates only the first ten held-out scans per scene. Rounding prevents a more precise comparison.

- A shared return is a ray on which both the sensor and SplatAD produced a point. The median of the scan medians is **11.10 cm** on shared returns and **11.25 cm** on all real returns. Pooling all shared returns gives **10.44 cm**.
- The median of the 95th percentiles of absolute range error is **3.78 m** for SplatAD on shared returns and **0.32 m** for the fixed noise trials.
- Across ten scenes, higher median absolute error on shared returns tended to accompany lower agreement at the recorded pose ([Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) ρ = **−0.794**).

<sub>See the [scan measurements](../results/corrected/scan_metrics.json), [scene summaries](../results/corrected/summary.json) and [error calculations](../results/corrected/readme_metrics.json).</sub>

## Sensor poses

### Sideways moves

| Sideways distance | Left F1 | Right F1 | Mean F1 | Change from recorded pose [95% confidence interval] | Scenes with lower mean F1 |
|---|---:|---:|---:|---:|---:|
| Recorded | | | 0.612 | Reference | |
| 1 m | 0.600 | 0.590 | 0.595 | −0.017 [−0.039, −0.002] | 6 of 10 |
| 2 m | 0.574 | 0.580 | 0.577 | −0.035 [−0.050, −0.020] | 9 of 10 |
| 3 m | 0.536 | 0.526 | 0.531 | −0.081 [−0.115, −0.045] | 9 of 10 |

Positive lidar x points left. Each scan contributes the mean of its left and right F1 scores. The same recorded scan serves as the reference at every pose. This measures detection stability because there is no real sweep from the displaced pose.

<sub>See the [per-scan scores](../results/corrected/agreement_rows.json) and [paired comparisons](../results/corrected/summary.json).</sub>

### Backward and upward moves

The original runs used different checkpoints. Positive lidar y moved the sensor backward.

<p align="center">
  <img src="media/poses.png" width="60%" alt="Top view of the earlier sensor poses. The recorded pose is at the centre of the car. Benchmark poses are 1, 2 and 3 m behind it along the driving direction, plus 1 m up. Fine-tuning renders are 1 and 2 m to the left and right.">
</p>

| Pose | Real recall | Rendered recall | Recall gap [95% CI] | Agreement F1 [95% CI] | Paired change [95% CI] | Scenes worse |
|---|---|---|---|---|---|---|
| Recorded | 0.537 | 0.368 | −0.162 [−0.220, −0.112] | 0.610 [0.539, 0.671] | | |
| 1 m back | 0.537 | 0.364 | −0.164 [−0.215, −0.118] | 0.601 [0.534, 0.662] | −0.008 [−0.030, +0.011] | 5 |
| 2 m back | 0.537 | 0.358 | −0.173 [−0.225, −0.128] | 0.592 [0.531, 0.647] | −0.017 [−0.033, −0.002] | 7 |
| 3 m back | 0.537 | 0.354 | −0.177 [−0.229, −0.132] | 0.568 [0.508, 0.625] | −0.041 [−0.059, −0.021] | 9 |
| 1 m up | 0.537 | 0.344 | −0.191 [−0.238, −0.154] | 0.550 [0.495, 0.604] | −0.059 [−0.091, −0.024] | 9 |

This earlier table reports pooled recall, but its recall gap averages the differences per scan. See the [earlier recall table](../results/v0.3/gt_10scenes/gt_summary.md), [agreement](../results/v0.3/run1_splatad/summary.md) and [paired changes](../results/v0.3/run1_splatad/within.md).

<p align="center">
  <img src="media/pose_effect.png" width="80%" alt="Paired change in agreement F1 versus the recorded pose for SplatAD: 1 m back -0.008, worse in 5 of 10 scenes. 2 m back -0.017, 7 of 10. 3 m back -0.041, 9 of 10. 1 m up -0.059, 9 of 10. Grey dots show each scene.">
</p>

The 1 m backward interval includes zero. Moving the sensor up by 1 m produced the largest drop in this earlier SplatAD run. For [NeuRAD with v0.2 matching](../results/v0.3/run2_neurad_v02matching/within.md), the change was −0.040 at 3 m back and −0.001 at 1 m up. The interval for the upward move spans −0.054 to +0.047.

## SplatAD vs NeuRAD

This earlier comparison uses v0.2 matching for both methods. The original NeuRAD detections are unavailable for rescoring. NeuRAD has no sideways results here.

<p align="center">
  <img src="media/two_methods.png" width="100%" alt="Two panels. Agreement F1 by pose. SplatAD from 0.59 to 0.53, NeuRAD between 0.43 and 0.48. The paired difference SplatAD minus NeuRAD, positive at every pose, +0.125 at the recorded pose and +0.065 at 1 m up, SplatAD better in 9 or 10 of 10 scenes.">
</p>

| Pose | SplatAD F1 | NeuRAD F1 | Difference [95% CI] | Scenes SplatAD better |
|---|---|---|---|---|
| Recorded | 0.592 | 0.467 | +0.125 [+0.077, +0.171] | 9 |
| 1 m back | 0.581 | 0.483 | +0.098 [+0.060, +0.132] | 9 |
| 2 m back | 0.574 | 0.449 | +0.125 [+0.076, +0.164] | 9 |
| 3 m back | 0.547 | 0.427 | +0.120 [+0.076, +0.168] | 10 |
| 1 m up | 0.531 | 0.466 | +0.065 [+0.027, +0.117] | 9 |

SplatAD scored higher at all five positions. The smallest difference occurred at 1 m up. See the [paired comparisons](../results/v0.3/splatad_vs_neurad_v02matching/paired.md).

## Detection confidence

The confidence, object range and disparity analyses use the earlier checkpoints and poses.

The real detections always require a score of at least 0.5. Strict recall requires the same threshold on the render. Lenient recall lowers the rendered threshold to 0.3. The recovered fraction is the gain in recall divided by the original shortfall from 1.

<p align="center">
  <img src="media/confidence.png" width="70%" alt="Recall of real-sweep detections per pose: re-simulated score at least 0.5 gives 0.47 to 0.52. At least 0.3 gives 0.73 to 0.77.">
</p>

| Pose | Strict recall | Lenient recall | Recovered |
|---|---|---|---|
| Recorded | 0.520 | 0.773 | 53% |
| 1 m back | 0.513 | 0.773 | 53% |
| 2 m back | 0.501 | 0.765 | 53% |
| 3 m back | 0.488 | 0.747 | 51% |
| 1 m up | 0.472 | 0.728 | 48% |

Lowering the score threshold recovered about half of the shortfall in aggregate. The unequal thresholds favour lower rendered scores among matched pairs, so these results alone cannot establish systematic bias. See the [confidence check](../results/v0.3/run1_splatad/summary.md).

## Object range

The earlier v0.2 analysis groups detections by their distance from the sensor on real scans. The three pose columns report agreement F1.

<p align="center">
  <img src="media/range.png" width="70%" alt="Agreement F1 by range of the real-sweep detection, 0 to 20, 20 to 40 and 40 to 80 m. Recorded pose 0.74, 0.54, 0.45. 3 m back 0.71, 0.49, 0.37. 1 m up 0.64, 0.53, 0.39.">
</p>

| Range | Real detections | Recorded | 3 m back | 1 m up |
|---|---|---|---|---|
| 0 to 20 m | 806 | 0.743 | 0.711 | 0.638 |
| 20 to 40 m | 1047 | 0.539 | 0.493 | 0.525 |
| 40 to 80 m | 353 | 0.454 | 0.374 | 0.386 |

Agreement fell with distance in all three cases. See `per_range` in the [original scores](../results/run1/extras.json). The range calibration in the separate `rank_correlation` section of that file is obsolete.

## Detection disparity

Scene 028 provides a single-scene comparison of detections at the recorded pose. CenterPoint found 185 labelled observations on real scans. It found 140 of them on renders, missed 45 and found 17 additional observations.

A **disparity** is a labelled observation detected only on the real scan. A **match** is detected on both scans. The best score uses the highest confidence of any detection scoring at least 0.05 within 2 m of the label centre. This score does not require one-to-one assignment.

<p align="center">
  <img src="media/disparity_range.png" width="85%" alt="Stacked bars of labelled objects detected on the real sweep in scene 028, by range: 0 to 20 m, 8 of 102 are disparities (8%). 20 to 40 m, 34 of 77 (44%). 40 to 50 m, 3 of 6 (50%).">
</p>

**Matched vs disparity objects** (medians)

| Measurement | Matched | Disparity |
|---|---|---|
| Objects | 140 | 45 |
| Range | 15.5 m | 26.9 m |
| Real points on object | 834 | 302 |
| Re-simulated / real points | 1.05 | 1.02 |
| Re-simulated to real point distance | 4.9 cm | 8.7 cm |
| Intensity, real / re-simulated | 8.6 / 12.0 | 12.1 / 14.0 |
| Best score, real | 0.79 | 0.63 |
| Best score, re-simulated | 0.71 | 0.40 |

- The missed fraction rises from 8% below 20 m to 44% at 20 to 40 m.
- The median point count ratio on missed objects is 1.02. Similar counts alone cannot rule out differences in point placement.
- The distances measure proximity to the nearest real point, a different quantity from error along a laser ray. Missed objects also tend to be farther from the sensor.

See the [original diagnosis](../results/v0.3/diagnosis_028/diagnosis.md). Intensity in this table uses a 0 to 255 scale.

## Additional camera views

The simulated camera moves 2 m to the right in these clips. [Scene 001](media/rgb_seq001_path_vs_lat2m.mp4) · [Scene 016](media/rgb_seq016_path_vs_lat2m.mp4) · [Scene 028](media/rgb_seq028_path_vs_lat2m.mp4).

## Pipeline

EchoGap exchanges files between stages. A different simulator can write the [submission format](SUBMISSION.md). A different detector can load through `echogap-detect --config`. Rendering and detection require a GPU. Query generation and scoring run on a CPU.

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
  D --> X[echogap-diagnose<br/>per-object statistics]
```

| Stage | Command | Output |
|---|---|---|
| 1. Queries | `echogap-queries` | `queries.json` with scene, scan, sensor pose, file name per sweep |
| 2. Re-simulate | `echogap-render` (neurad-studio adapter) or any simulator | One sweep per query with `float32` x, y, z, intensity, t |
| 3. Check | `echogap-validate` | File format, intensity range and approximate ground height checks |
| 4. Real reference | `echogap-prep real` | Real sweeps of the same scans |
| 5. Detect | `echogap-detect` | Boxes, scores, classes per sweep |
| 6. Score | `echogap-gt`, `echogap-aggregate` | Recall and precision against labels, agreement F1 and 95% scene CIs |
| 7. Compare | `echogap-compare` | Paired difference, CI, number of scenes in favour |
| 8. Diagnose | `echogap-diagnose`, `scripts/fixed_noise.py`, `echogap-prep swap` | Per-object point count, position and intensity, plus random-noise and channel-swap sweeps |

## Use Cases

| Question | What to run | What you get | Example from this repo |
|---|---|---|---|
| Is a simulator good enough for perception testing? | Stages 1 to 6 | Recall loss vs real, agreement F1, 95% CIs | Recall 0.37 vs 0.54 on real |
| Is method A better than method B, or version 2 better than version 1? | Stage 6 for both, then `echogap-compare A B` | Paired F1 difference, CI, scenes in favour | SplatAD +0.125 F1 at the recorded pose (earlier v0.2 comparison) |
| How far can the sensor move before detection changes? | Moved poses in stage 1, then `echogap-compare --within` | Change vs the recorded pose, per offset | 3 m sideways, −0.081 F1 |
| How much does random range noise affect detection? | `scripts/fixed_noise.py`, `scripts/score_fixed_noise.py` | Recall loss and agreement F1 | Recall falls by 11.8 percentage points |
| Does a rendering metric predict perception? | Per-scene rendering error vs per-scene agreement | Rank correlation over scenes | [Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) ρ = −0.794 |
| Can re-simulated sweeps train a detector? | `echogap-ft`, `scripts/ft_train.py`, `echogap-ft-score` | Recall and vehicle AP on real scans of unseen scenes | Planned |

## Reproduction

The [README commands](../README.md#run-it) score a simulator. For a paired comparison, run the same queries on both methods and keep the same detector settings.

```bash
echogap-compare outA/agreement_rows.json outB/agreement_rows.json --out cmp/ --names A B
```

Run this command from the repository root to regenerate the four README figures from saved scores. It reads both `results/corrected` and the earlier scores under `results/v0.3`.

```bash
python -B -m scripts.readme_results results/corrected
```

The [experiment notes](../results/corrected/measurements.md#reproduction) describe how to reproduce the per-scan noise and pose results. The separate [fixed noise job](../jobs/gautschi/83_fixed_noise.sbatch) generated the 300 trials in the main comparison.

The commands below require the original PandaSet subset and raw run files, stored separately from the repository. The input directory needs `detections.json`, `fixed.json`, `rays-backup.tgz`, `software.sha256` and `checks.json`. The verification step also requires the original sweeps under `fixed_real/` and the checksum lists `real.sha256` and `input.sha256`.

```bash
src=outputs/fidelity-20261217
python -B -m scripts.score_fixed_noise "$src" results/corrected --pandaset "$PANDASET"
python -B -m scripts.verify_fixed_noise "$src" results/corrected
python -B -m scripts.readme_results results/corrected --source "$src"
```

## Planned tests

**Separate range and intensity errors.** Test the actual predicted ranges and intensities independently on corresponding rays. The existing `echogap-prep swap` command pairs nearest points, which can belong to different surfaces.

**Train on simulated sweeps.** The planned study tests whether training on SplatAD sweeps improves detection on real scans from unseen scenes. The following settings describe the design. No training results are reported here.

| Variant | Training data from 40 held-out frames per training scene |
|---|---|
| A (control) | Real Pandar64 sweeps |
| B1 | SplatAD sweeps of the same frames, recorded pose |
| B2 | B1 plus SplatAD sweeps with the sensor moved 1 m and 2 m to each side (5x the sweeps) |

- Start with CenterPoint trained on nuScenes. Use AdamW with a learning rate of 0.00005, warm-up followed by cosine decay, 4,000 iterations and a batch size of eight.
- Use five splits with two held-out scenes each. Each detector trains without either test scene. The three variants require 15 detectors plus the original pretrained model as a reference.
- Evaluate on real and rendered scans of the test scenes. Measure recall and vehicle average precision within 50 m. For the latter, use horizontal box intersection over union thresholds of 0.1, 0.3, 0.5, 0.7 and 0.8.
- Compare B1 with A for replacement of real sweeps. Compare B2 with B1 for the effect of adding new poses. B2 also has five times the number of distinct sweeps.
- Repeat with 40 sweeps per scene sampled across the five poses to hold the sweep count fixed.
