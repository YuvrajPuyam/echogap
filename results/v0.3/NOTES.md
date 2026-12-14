# Results under protocol v0.3 (scorer fixes)

What changed from v0.2, and what each folder holds. Produced by `echogap-aggregate` and `echogap-compare`.

## Scorer changes

| Change | Effect on these runs |
|---|---|
| Matches farther than 2 m are gated out **before** the Hungarian assignment | Never fewer matches than v0.2 (test `test_gate_never_has_fewer_matches_than_ungated`). SplatAD gains matches in 632 of 2,000 (scan, pose, threshold, mode) cells; F1 at the true pose 0.592 -> 0.610 |
| F1 is 0 (not NaN) when exactly one side has detections; NaN only when both are empty, counted as excluded | No scan in run 1 or run 2 hit this case; latent fix only |
| 95% CIs bootstrap over **scenes**, not scans | CIs about 2.4x wider; the scan-level CI is still printed for comparison |
| Paired tests (`echogap-compare`): method vs method, and each pose vs the true pose | Replaces "the intervals don't overlap" |
| Confidence-drop check: real >= 0.5 matched against render >= 0.3 (and the reverse) | See `run1_splatad/summary.md` |

## Folders

| Folder | Content |
|---|---|
| `run1_splatad/` | SplatAD, re-scored from the run 1 detections. `summary.md` (all thresholds and modes + confidence check), `within.md` (each pose vs the true pose) |
| `run2_neurad_v02matching/` | NeuRAD, pose vs true pose. **v0.2 matching** (no gate): only the per-scan match counts of run 2 survive, not its detections |
| `splatad_vs_neurad_v02matching/` | Paired SplatAD - NeuRAD. Both sides use v0.2 matching so the comparison is like for like |
| `gt_10scenes/` | `echogap-gt`: the detector against PandaSet cuboids on the real sweep and on each rendered sweep, SplatAD run 1, all 10 scenes |
| `diagnosis_028/` | `echogap-diagnose`: real vs rendered points on GT objects, scene 028 only |

## Ground-truth anchor (`echogap-gt`)

- **Frame check.** Eval scan k is PandaSet frame `eval_frames()[k]` (1, 3, 5, ...). Raw frame points moved into the lidar frame with `lidar_to_world` land on EchoGap's real sweep to 0 mm (scene 028, scans 0 to 2); the next eval frame does not (median 4 to 5 cm).
- **GT set.** Detectable classes (`DETECTABLE`), centre within 50 m, at least 5 real points inside, seen by the 360 lidar. The same set is used for every sensor pose. Class-agnostic, 2 m centre match.
- **Result:** see "Ground truth on all 10 scenes" below. (A first pass on scenes 001, 016, 028 alone gave a recall loss of -0.139; those scenes reconstruct better than average, and the 10-scene loss is -0.162.)
- **Limit.** A GT set fixed at the true pose cannot tell whether an object should appear or disappear from a displaced pose: single-pass data has no real scan from there.

## Known limits of this re-score

- **NeuRAD is not re-scored with the gate.** Its detections and scene models no longer exist; re-scoring needs retraining.
- **Noise floor not re-run.** Its detections are gone. Because the gate never removes matches, the v0.2 floor (F1 0.906, real sweep + 1.2 cm noise + 6.5% dropout, threshold 0.5, class-agnostic) is a **lower bound** for the gated floor. The part of the gap that geometry-only error does not explain is therefore at least 0.906 - 0.610, about 30 F1 points.
- **Confidence check has no flicker reference.** The share of matched pairs with a lower render score (about 80%, median -0.11) is one-sided, which random detector flicker would not produce, but the size of the "recovered" share for real-vs-real flicker is not measured.
- Spearman rank correlation of per-scene median range error vs per-scene F1 at the true pose, with v0.3 F1: rho = -0.84 (p = 0.002; v0.2: -0.86).

## Ground truth on all 10 scenes (`gt_10scenes/`)

The 7 scenes missing on the cluster were fetched from the public mirror (huggingface.co/datasets/georghess/pandaset, CC-BY-4.0) as single zip members; scene 028 files from the mirror are byte-identical to the cluster copies. Threshold 0.5, 3,539 visible GT objects: recall real 0.537, render true pose 0.368 (difference -0.162, scene CI [-0.220, -0.112]), 3 m lateral 0.354, +1 m up 0.344. Precision against GT: real 0.882, render 0.893 at the true pose, 0.848 at 3 m. Most of the recall loss is already present at the true pose.

## Sensor diagnosis, scene 028 only (`diagnosis_028/`, `echogap-diagnose`)

No detector run needed: real and rendered sweeps of scene 028 are the only ones still on disk. One scene, and the best reconstructed of the ten, so treat this as a pilot.
- Whole sweep: rendered point count = real within 1% up to 50 m; the render has fewer points beyond 60 m (0.89x at 60-80 m).
- On GT objects at the true pose: median point count ratio 1.05, mean intensity similar.
- Lost (detected on real, missed on render) vs kept, matched by range (20-40 m): same point count ratio (1.02 vs 1.07), same render-to-real point distance (9.0 vs 8.7 cm, mostly point spacing), same per-point intensity error (5.9 vs 6.8 of 255). Best score = highest detector score within 2 m of the object. At 20-40 m, lost objects scored the same as kept ones on the real sweep (0.65 vs 0.67), so they were not borderline; on the render they fell to 0.40, kept ones to 0.62. (An earlier version took the score from a second one-to-one matching, which can assign a weaker box; it reported 0.63 -> 0.34 and called lost objects borderline. That was wrong.)
- Range-matched, rendered points on objects are as close to real points as background points are (9.3 vs 9.4 cm at 20-40 m), but per-point intensity error is about 40% higher on objects (5.9 vs 4.2 at 20-40 m).
- Conclusion: the score drop is not explained by first-order per-object statistics (count, position, mean or per-point intensity). Next test needs the detector: channel swap (real geometry + rendered intensity and the reverse) on the same scans.

## Frame check at moved poses (scene 028, no detector)

Rendered points outside all object boxes (static scene, 5-30 m), median distance to the nearest real point: 4.0 cm at the true pose; 4.6, 4.9, 5.2 cm at 1, 2, 3 m lateral; 9.0 cm at +1 m up. A wrong transform back to the original lidar frame would give about 1 to 3 m. The growing tail (90th percentile 14 cm at the true pose, 35 cm at 3 m) is expected: a moved sensor samples surfaces at other places. The vertical median is higher because ground rings from a higher sensor fall between the real rings.
