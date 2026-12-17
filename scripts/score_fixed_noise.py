"""Measure CenterPoint agreement and labelled recall after fixed range noise."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from echogap import gt
from echogap.metrics import PROTOCOL, agree, cluster_bootstrap, select
from echogap.submission import SCENES
from scripts.fixed_noise import TARGET_M, SEEDS
from scripts.score_fidelity import score_scans, write


def calibration(checks):
    med = np.array([x["median_abs_m"] for x in checks])
    off_ray = max(x["max_off_ray_m"] for x in checks)
    if np.max(abs(med - TARGET_M)) > 2e-5 or off_ray > 5e-5:
        raise ValueError("Saved points failed calibration")
    weights = [x["n"] for x in checks]
    mean = np.average([x["mean_m"] for x in checks], weights=weights)
    variance = np.average([x["std_m"]**2 + (x["mean_m"] - mean)**2 for x in checks], weights=weights)
    return dict(trials=len(checks), point_trials=sum(weights), target_m=TARGET_M,
                median_abs_m=float(np.median(med)), min_median_m=float(med.min()),
                max_median_m=float(med.max()), pooled_signed_mean_m=float(mean),
                pooled_signed_std_m=float(np.sqrt(variance)), max_off_ray_m=off_ray)


def summarize(rows):
    scenes = [r["scene"] for r in rows]
    trials = np.array([[t["f1"] for t in r["trials"]] for r in rows])
    fixed = trials.mean(axis=1)
    recorded = np.array([r["recorded_f1"] for r in rows])
    variable = np.array([r["variable_f1"] for r in rows])
    def estimate(x):
        mean, lo, hi = cluster_bootstrap(x, scenes)
        return dict(mean=mean, ci95=[lo, hi])
    return dict(fixed=estimate(fixed), recorded=estimate(recorded), variable=estimate(variable),
                fixed_minus_recorded=estimate(fixed - recorded),
                fixed_minus_variable=estimate(fixed - variable),
                by_seed=trials.mean(axis=0).tolist())


def recall_summary(rows):
    n = sum(r["visible"] for r in rows)
    clean = sum(r["clean_tp"] for r in rows)
    hit = np.array([[t["label_tp"] for t in r["trials"]] for r in rows])
    by_scene = np.array([[sum(r["visible"] for r in rows if r["scene"] == s),
                          sum(r["clean_tp"] for r in rows if r["scene"] == s),
                          hit[[r["scene"] == s for r in rows]].sum() / len(SEEDS)] for s in SCENES])
    idx = np.random.default_rng(PROTOCOL["boot_seed"]).integers(
        0, len(SCENES), size=(PROTOCOL["n_boot"], len(SCENES)))
    total, ref, noisy = by_scene[idx].sum(1).T
    fixed = float(hit.sum() / (n * len(SEEDS)))
    return dict(visible=n, clean_tp=clean, fixed_tp_by_seed=hit.sum(axis=0).tolist(),
                clean=clean/n, fixed=fixed, fixed_minus_clean=fixed-clean/n,
                delta_ci95=np.percentile((noisy-ref)/total, [2.5, 97.5]).tolist())


def score(source, out, dataset):
    def read(path):
        return json.loads(path.read_text())
    def index(rows):
        return {(r["scene"], r["scan"]): r for r in rows}
    checks = read(source / "checks.json")
    by_file = {c["file"]: c for c in checks}
    new = read(source / "fixed.json")
    fixed = {Path(k).name: v for k, v in new.items()}
    scans = read(out / "scan_metrics.json")["scans"]
    expected = [(s, i) for s in SCENES for i in range(10)]
    if [(r["scene"], r["scan"]) for r in scans] != expected:
        raise ValueError("Wrong scan list")
    if not (len(new) == len(fixed) == len(checks) == len(by_file) == len(scans)*len(SEEDS)
            and fixed.keys() == by_file.keys()):
        raise ValueError("Incomplete or duplicate trials")
    old = read(source / "detections.json")
    prior = index(read(out / "agreement_rows.json"))
    if index(score_scans(old, scans)) != prior:
        raise ValueError("Previous reference scores did not reproduce")
    dets = {Path(k).name: v for k, v in old.items()}
    labels = index([r for r in read(out / "gt_rows.json") if not any(r["offset"])])
    rows = []
    for scan in scans:
        s, i = key = scan["scene"], scan["scan"]
        stem = f"{s}_s{i:02d}"
        real = dets[stem + "_real.bin"]
        ref = select(real, .5, "any")
        truth = gt.gt_for_scan(dataset / s, scan["frame"], 50, 5)
        clean = gt.score_scan(real, truth, .5, 50)
        if (clean["n_gt"], clean["tp_rec"]) != (labels[key]["n_gt"], labels[key]["real_tp"]):
            raise ValueError("Label mismatch at " + stem)
        trials = []
        for seed in SEEDS:
            name = f"{stem}_fixed{seed}.bin"
            c = by_file[name]
            if (c["scene"], c["scan"], c["seed"], c["n"]) != (s, i, seed, scan["real_points"]):
                raise ValueError(name)
            stats = agree(ref, select(fixed[name], .5, "any"))
            if not np.isfinite(stats["f1"]):
                raise ValueError("Undefined F1 at " + name)
            np.testing.assert_allclose(stats["f1"], 2*stats["matched"] / (stats["n_real"] + stats["n_render"]))
            tp = gt.score_scan(fixed[name], truth, .5, 50)["tp_rec"]
            trials.append(dict(seed=seed, label_tp=tp, **{k: stats[k] for k in
                               ("n_real", "n_render", "matched", "f1")}))
        scores = prior[key]["f1"]
        rows.append(dict(scene=s, scan=i, recorded_f1=scores["recorded"], variable_f1=scores["noise"],
                         visible=clean["n_gt"], clean_tp=clean["tp_rec"], trials=trials))
        if i == 9:
            print("Scored", s, flush=True)
    result = dict(protocol=PROTOCOL, seeds=SEEDS, threshold=.5, mode="any",
                  reference="CenterPoint on clean real scans",
                  recorded="SplatAD at the recorded pose",
                  variable="Real scans with per-scan Gaussian calibration and no point loss",
                  aggregation="Average the three F1 scores in each scan, then average scans equally",
                  label_reference="PandaSet visible objects within 50 m with at least 5 clean points, pooled",
                  noise="Gaussian draws scaled to each sample median, no point loss",
                  scene_count=len(SCENES), scan_count=len(scans), real_points=sum(r["real_points"] for r in scans),
                  calibration=calibration(checks), agreement_f1=summarize(rows),
                  label_recall=recall_summary(rows),
                  sha256={f: hashlib.sha256((source / f).read_bytes()).hexdigest()
                          for f in ("checks.json", "fixed.json", "detections.json", "software.sha256",
                                    "real.sha256", "input.sha256")})
    print(json.dumps(result, indent=2), flush=True)
    write(out / "fixed_111mm.json", dict(**result, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pandaset", type=Path, required=True)
    args = parser.parse_args()
    score(args.source, args.out, args.pandaset)
