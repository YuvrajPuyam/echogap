# EchoGap measurements on Gautschi, 17 December 2026

The calibrated random control scored **0.694 agreement F1**. SplatAD scored **0.612** at the recorded pose. The paired difference was **0.082** with a 95% confidence interval of **[0.034, 0.130]**.

![Measured detector agreement and changes after lateral displacement](experiment.png)

## Experiment

These results use ten SplatAD models trained on Gautschi for 30,000 steps each. The earlier run used other checkpoints. The new run used 10 held-out PandaSet scans per scene, frames 1 through 19 in steps of two.

CenterPoint used the nuScenes weights. Agreement F1 combines precision and recall against detections from the real scan. Each scan has equal weight. The v0.3 scorer matches box centres within 2 m in the horizontal plane, ignoring class. It applies the distance limit before one-to-one matching. The score threshold is 0.5.

The detector processed 1,400 sweeps. These include 100 real sweeps, 700 rendered sweeps and 600 noise trials. Each trial with random point loss uses the same noise as its paired trial without point loss.

## Range calibration

Each scan has its own calibration. A shared return means that both real and rendered rays returned a point.

| Measurement | Result |
|---|---:|
| Median absolute error across all shared returns pooled together | 10.44 cm |
| Median of the 100 scan medians on shared returns | 11.10 cm |
| Median of the 300 realized noise medians | 11.10 cm |
| Largest difference between a realized median and its scan target | 1.73 mm |
| Median of the 100 scan medians on all real returns, including predicted misses | 11.25 cm |
| Real returns missed by the renderer | 138,644 of 10,208,578 (1.36%) |
| Rendered returns with no real return | 240,042 |
| Mean return classification accuracy across scans | 96.68% |
| Mean intensity root mean square error on the 0 to 1 scale | 0.0612 |

The standard deviation of the zero-mean Gaussian equals the scan's shared-return median absolute error divided by 0.67448975. The probability of removing a real point equals that scan's fraction of missed real returns. The detector retains rays with predicted drop probability below 0.5. The same strict comparison applies to the calibration.

The control preserves real intensities. It does not add false returns or reproduce the spatial pattern and full distribution of rendering errors. The 0.082 difference cannot establish a cause.

## Agreement results

The control averages seeds 0, 1 and 2 within each scan. Intervals resample ten scenes with replacement 2,000 times using seed 0. Changes compare the same scans with the recorded SplatAD pose.

| Input | Mean F1 | Paired change [95% confidence interval] |
|---|---:|---:|
| SplatAD at recorded pose | 0.612 | Reference |
| Real plus range noise | 0.692 | +0.080 [+0.031, +0.129] |
| Real plus range noise and point loss | 0.694 | +0.082 [+0.034, +0.130] |
| 1 m sideways, both sides averaged | 0.595 | −0.017 [−0.039, −0.002] |
| 2 m sideways, both sides averaged | 0.577 | −0.035 [−0.050, −0.020] |
| 3 m sideways, both sides averaged | 0.531 | −0.081 [−0.115, −0.045] |

The detector found 1,899 of 3,539 labelled observations on real scans (53.7%). It found 1,313 on recorded-pose renders (37.1%). The pooled recall loss was 16.6 percentage points [12.5, 20.9]. The reference labels stay fixed at the recorded pose. Agreement at moved poses measures detection stability.

| Sideways displacement | Left F1 | Right F1 | Left recall | Right recall |
|---|---:|---:|---:|---:|
| 1 m | 0.600 | 0.590 | 38.4% | 36.6% |
| 2 m | 0.574 | 0.580 | 35.9% | 35.4% |
| 3 m | 0.536 | 0.526 | 34.0% | 33.3% |

Positive lidar x points left. The original benchmark used positive y, which points backward. The new run reused cached 1 m and 2 m lateral sweeps. All 100 new recorded-pose renders matched the corresponding cached sweeps byte for byte.

Across ten scenes, the Spearman rank correlation of scene median absolute range error with recorded-pose agreement was −0.794. The original run's recovered **squared** range error gave −0.855 for both scorers. Its median across scene summaries was 0.012294 m². The original pooled absolute error remains unknown.

## Reproduction

The local input directory is `outputs/fidelity-20261217`. It contains the detector outputs, ray data archive and checksums. The corresponding cluster run directory is `runs/fidelity-20261217` under the project root.

For a fresh run, stage the current `80_fidelity.sbatch` and `82_detect_fidelity.sbatch` in an empty run directory with `config.sh`, `capture_fidelity.py` and `prepare_fidelity.py`. The current 80 job captures both the recorded pose and the two 3 m views. It supersedes the separate 81 job. The 82 job requires the existing 1 m and 2 m renders from `70_ft_render.sbatch`.

Run the following commands from the repository root to reproduce the analysis from saved inputs.

```powershell
python -B -m scripts.score_fidelity outputs/fidelity-20261217 results/corrected --pandaset ../pandaset_subset
python -B -m scripts.verify_fidelity outputs/fidelity-20261217/rays-backup.tgz results/corrected
python -B scripts/plot_fidelity.py results/corrected
python -B scripts/recover_legacy.py ../run1_local results/corrected
```

The numerical sources are [scan metrics](scan_metrics.json), [agreement counts](agreement_rows.json), [summary](summary.json), [label counts](gt_rows.json), [recall](gt_summary.json), [verification](verification.json) and [original correlations](legacy_correlation.json).
