# EchoGap

**A Detection-Based Benchmark For LiDAR Reconstruction Methods**

EchoGap runs CenterPoint, a 3D object detector, on real and reconstructed LiDAR scans. It checks which labelled objects the detector finds and how its predictions change when the simulated sensor moves.

On 100 held-out PandaSet scans, CenterPoint found **53.7%** of labelled object observations in real scans and **37.1%** in SplatAD reconstructions.

[Main result](#main-result) · [Sensor pose](#sensor-pose) · [SplatAD vs NeuRAD](#splatad-vs-neurad) · [How it works](#how-it-works) · [Run it](#run-it) · [Detailed results](docs/RESULTS.md)

## Reconstructions

SplatAD learns a 3D representation of each driving scene from 40 of its 80 frames. The examples below show scene 028 from PandaSet. For each held-out frame, the simulator renders the scene from the recorded sensor position.

### LiDAR

<p align="center">
  <img src="docs/media/lidar_real_vs_splatad_028.gif" width="100%" alt="Real Pandar64 sweep next to the SplatAD re-simulated sweep of the same held-out scan, PandaSet scene 028, seen from the same virtual camera behind the car, coloured by return intensity, with CenterPoint detection boxes">
</p>

Both views show the point cloud from behind and above the car. Colour shows the strength of each laser reflection on a shared scale. White boxes show CenterPoint detections with a score of at least 0.5.

### Camera

<p align="center">
  <img src="docs/media/rgb_real_vs_splatad_028.gif" width="100%" alt="Real front-camera image next to the SplatAD render of the same held-out frame, PandaSet scene 028">
</p>

The same scene model renders the front camera and LiDAR. CenterPoint receives only the LiDAR points. [Additional camera views](docs/RESULTS.md#additional-camera-views) show the effect of moving the camera 2 m to the right.

## Main Result

**Recall** is the share of eligible labelled objects that the detector finds. EchoGap counts an object once per scan if its centre is within 50 m and at least five real points fall inside its labelled box.

At the recorded sensor position, CenterPoint found **1,899 of 3,539** labelled observations on real scans and **1,313** on SplatAD scans. That is a loss of **16.6 percentage points**. The 95% confidence interval spans 12.5 to 20.9 points.

![CenterPoint recall was 53.7% on real scans, 41.9% with added range noise and 37.1% on SplatAD reconstructions.](results/corrected/recall.png)

### How much does range noise affect detection?

The test moves each real point along its laser ray and keeps its intensity. Every scan gets Gaussian noise scaled to **11.10 cm median absolute range error**. This target comes from rays where the sensor and SplatAD both returned a point. EchoGap takes the median absolute error in each scan, then the median across scans.

The test also measures **agreement F1**. This score combines the share of real detections recovered and the share of test detections that match a real detection. A score of 1 means every box has a match.

| Detector input | Recall against labels | Agreement F1 against real detections |
|---|---:|---:|
| Real scan | 53.7% | 1.000 by definition |
| Real scan with added range noise | 41.9% | 0.685 |
| SplatAD at the recorded position | 37.1% | 0.612 |

Random noise alone reduced recall by **11.8 percentage points** across three trials. The two sets of scans still differed in how large the errors could get. For each scan, the test measured the error below which 95% of absolute errors fell. The median of those values was **0.32 m for noise** and **3.78 m for SplatAD** on shared returns.

The noise test shows that range errors alone can reduce recall. It cannot establish how much of SplatAD's recall loss came from those errors.

[Noise calibration, trial counts and confidence intervals](docs/RESULTS.md#range-noise)


## Sensor Pose

Moving the simulated sensor 3 m sideways reduced SplatAD's agreement from **0.612 to 0.531**, averaged over left and right.

![Sideways moves of 1, 2 and 3 m scored 0.595, 0.577 and 0.531 F1. Earlier backward moves scored 0.601, 0.592 and 0.568. Moving 1 m up scored 0.550.](results/corrected/displacement.png)

Each run used different SplatAD models. The graph compares each move with the recorded position in the same run.

- **Sideways.** Agreement fell at each distance. At 3 m, the average of the left and right scores fell in nine of ten scenes.
- **Backward.** In the earlier run, agreement fell from 0.610 to 0.568 at 3 m.
- **Upward.** Raising the sensor by 1 m reduced agreement from 0.610 to 0.550 in that same run.

The simulator writes all points in the original sensor frame. PandaSet has no simultaneous real scan from the moved position. This test measures detection stability, and a change in visibility can affect the score. [Scores for every pose](docs/RESULTS.md#sensor-poses)

## SplatAD vs NeuRAD

SplatAD had higher agreement at all five positions in the earlier comparison. At the recorded position, SplatAD scored **0.592** and NeuRAD scored **0.467**.

![SplatAD scored higher than NeuRAD at the recorded position, at 1, 2 and 3 m back, and at 1 m up.](results/corrected/methods.png)

At the recorded position, SplatAD scored higher in **nine of ten scenes**. The paired difference was +0.125 F1, with a 95% confidence interval of +0.077 to +0.171.

This comparison uses the same scans, detector and version 0.2 scoring rules for both methods. Version 0.3 filters out distant box pairs before matching. The earlier NeuRAD run retained match counts only, so its detections cannot be rescored. [Paired comparison](docs/RESULTS.md#splatad-vs-neurad)

## Agreement by Object Distance

Detection agreement fell with distance at all three sensor positions. At the recorded position, agreement F1 fell from **0.743** within 20 m to **0.454** in the 40 to 80 m range.

| Distance from sensor | Detections on real scans | Recorded F1 | 3 m back F1 | 1 m up F1 |
|---|---:|---:|---:|---:|
| 0 to 20 m | 806 | 0.743 | 0.711 | 0.638 |
| 20 to 40 m | 1,047 | 0.539 | 0.493 | 0.525 |
| 40 to 80 m | 353 | 0.454 | 0.374 | 0.386 |

These results use the earlier SplatAD run and version 0.2 scoring. Distance comes from the detection on the real scan. [Graph and source data](docs/RESULTS.md#object-range)

## Rendering Fidelity vs Agreement

Across ten scenes, larger range errors tended to accompany lower agreement. The graph uses rays where both the real sensor and SplatAD returned a point. Each label identifies a PandaSet scene.

![Scene 028 had the lowest median absolute range error and the highest agreement. The rank correlation across ten scenes was −0.794.](results/corrected/range_agreement.png)

The Spearman rank correlation was **−0.794**. This statistic compares how the scenes rank by range error and by agreement. Scenes 001 and 011 illustrate the limit of that relationship. Their median range errors were 11.28 cm and 11.48 cm, yet their agreement scores were 0.653 and 0.394.

The graph uses absolute error in centimetres. The SplatAD paper reports squared error in square metres. On that metric, EchoGap measured **0.01316 m²**, which rounds to the published 0.01 m². The paper's rounding and EchoGap's smaller evaluation set limit the comparison. [Metric definitions and paper comparison](docs/RESULTS.md#rendering-fidelity)

## How It Works

EchoGap separates rendering, detection and scoring. The stages exchange files, so a new simulator can use the existing detector and scorer.

1. **Select the scans.** Each query specifies a PandaSet frame, the recorded sensor position and the requested displacement.
2. **Render the sweeps.** Any simulator can write one point cloud per query in the [EchoGap format](docs/SUBMISSION.md). Each point stores its position, intensity and time offset.
3. **Detect objects.** CenterPoint predicts 3D boxes, classes and confidence scores for each scan.
4. **Score the detections.** The scorer matches boxes one to one in the horizontal plane. It computes recall against human labels and agreement against real detections.

### Evaluation setup

| Setting | Main experiment |
|---|---|
| Data | PandaSet, 10 driving scenes, Pandar64 LiDAR |
| Scans | First 10 held-out frames per scene, odd frames 1 through 19 |
| Rendering | SplatAD trained for 30,000 steps per scene, 100 scans at each of seven sensor positions |
| Detector | CenterPoint with nuScenes weights, no fine-tuning |
| Matching | Version 0.3, score ≥ 0.5, centres within 2 m, predicted class ignored |
| Statistics | Pool labelled observations for recall. Give each scan equal weight for agreement F1. Resample whole scenes 2,000 times for confidence intervals. |

The [detailed results](docs/RESULTS.md) also cover [detection confidence](docs/RESULTS.md#detection-confidence), [distance from the sensor](docs/RESULTS.md#object-range) and [missed objects in scene 028](docs/RESULTS.md#detection-disparity).

EchoGap builds on [neurad-studio](https://github.com/georghess/neurad-studio). Upstream contributions include [SplatAD LiDAR rendering](https://github.com/georghess/neurad-studio/pull/93) and the [Apptainer build](https://github.com/georghess/neurad-studio/pull/92).

## Run It

Set `PANDASET` to the dataset root. The commands assume an installed EchoGap environment with the detector dependencies and CenterPoint weights.

```bash
echogap-queries --sideways "$PANDASET" queries.json
# Render the queries and write the sweeps and submission.json into sub/.
echogap-validate sub/ queries.json
echogap-prep real "$PANDASET" sub/
echogap-detect centerpoint_nus.pth det.json sub/*.bin
echogap-gt sub/ det.json "$PANDASET" out/
echogap-aggregate sub/ det.json out/
```

Omit `--sideways` for the earlier backward and upward positions.

### Compare two simulators

Score both simulators using the same queries and detector. The comparison pairs scores by scene, scan and position for each threshold and matching mode.

```bash
echogap-compare outA/agreement_rows.json outB/agreement_rows.json --out cmp/ --names A B
```

See the [pipeline](docs/RESULTS.md#pipeline) for each stage's inputs and outputs and the [reproduction instructions](docs/RESULTS.md#reproduction) for the experiments and figures.

## Future Work

- **Identify sources of detection loss.** Apply SplatAD's predicted ranges, intensities and missing returns separately to the same real scans.
- **Test synthetic training data.** Compare detectors trained on real scans, SplatAD scans and SplatAD scans with additional sensor positions. Evaluate each detector on real scenes held out from training.

[Planned experiments and evaluation criteria](docs/RESULTS.md#planned-tests)
