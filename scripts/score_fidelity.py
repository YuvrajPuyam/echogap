"""Score the H100 rerun. Input files are produced by 82_detect_fidelity.sbatch."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from echogap import gt
from echogap.metrics import PROTOCOL, agree, cluster_bootstrap, select
from echogap.submission import SCENES, SIDEWAYS, sweep_name
from scripts.prepare_fidelity import SEEDS


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def arm(dx):
    return "recorded" if not dx else f"{'left' if dx > 0 else 'right'}_{abs(int(dx))}m"


def score_scans(dets, scans):
    by_name = {Path(k).name: v for k, v in dets.items()}
    if len(dets) != len(by_name) or len(dets) != len(scans) * (1 + len(SIDEWAYS) + 2 * len(SEEDS)):
        raise ValueError("Missing, extra or duplicate detections")
    out = []
    for row in scans:
        scene, scan = row["scene"], row["scan"]
        stem = f"{scene}_s{scan:02d}"
        ref = select(by_name[stem + "_real.bin"], .5, "any")
        files = {arm(o[0]): sweep_name(scene, scan, o) for o in SIDEWAYS}
        for name in ("noise", "drop"):
            for seed in SEEDS:
                files[f"{name}{seed}"] = f"{stem}_{name}{seed}.bin"
        results = {name: agree(ref, select(by_name[file], .5, "any")) for name, file in files.items()}
        scores = {name: value["f1"] for name, value in results.items()}
        for name in ("noise", "drop"):
            scores[name] = float(np.mean([scores[f"{name}{seed}"] for seed in SEEDS]))
        if not np.all(np.isfinite(list(scores.values()))):
            raise ValueError(f"Undefined F1 at {stem}")
        out.append(dict(scene=scene, scan=scan, f1=scores, counts=results))
    return out


def summarize(scored, rays):
    scans = rays["scans"]
    scenes = np.array([r["scene"] for r in scans])
    if [(r["scene"], r["scan"]) for r in scans] != [(s, k) for s in SCENES for k in range(10)]:
        raise ValueError("Expected ten scans per scene in protocol order")
    f = {name: np.array([r["f1"][name] for r in scored]) for name in scored[0]["f1"]}
    for dx in (1, 2, 3):
        f[f"both_{dx}m"] = (f[arm(dx)] + f[arm(-dx)]) / 2
    estimates = {}
    for key, values in f.items():
        d = values - f["recorded"]
        estimates[key] = dict(mean_ci=cluster_bootstrap(values, scenes),
                              delta_ci=cluster_bootstrap(d, scenes),
                              scenes_lower=sum(int(d[scenes == s].mean() < 0) for s in SCENES))
    def stats(rows):
        total = lambda key: sum(r[key] for r in rows)
        med = lambda key: float(np.median([r[key] for r in rows]))
        avg = lambda key: float(np.mean([r[key] for r in rows]))
        controls = [ctrl for r in rows for ctrl in r["controls"]]
        return dict(real_returns=total("gt_returns"), shared=total("shared_returns"),
                    misses=total("missed_returns"), false_returns=total("false_returns"),
                    valid_rays=total("valid_rays"), threshold_ties=total("threshold_ties"),
                    missed_fraction=total("missed_returns") / total("gt_returns"),
                    mean_scan_accuracy=avg("ray_accuracy"), mean_scan_intensity_rmse=avg("intensity_rmse"),
                    median_scan_absolute_m=med("absolute_median_m"),
                    median_scan_shared_m=med("shared_absolute_median_m"),
                    median_scan_squared_m2=med("model_median_squared_m2"),
                    median_control_absolute_m=float(np.median([v["realized_median_m"] for v in controls])),
                    mean_control_drop=float(np.mean([v["realized_drop"] for v in controls])),
                    mean_target_drop=avg("drop_given_return"))
    by_scene = {s: dict(**stats([r for r in scans if r["scene"] == s]),
                        recorded_f1=float(np.mean(f["recorded"][scenes == s]))) for s in SCENES}
    rank = {}
    for k in ("median_scan_absolute_m", "median_scan_shared_m", "median_scan_squared_m2", "mean_scan_accuracy"):
        rho, p = spearmanr([v[k] for v in by_scene.values()], [v["recorded_f1"] for v in by_scene.values()])
        rank[k] = dict(rho=float(rho), p_asymptotic=float(p), n=len(by_scene))
    return dict(protocol=PROTOCOL, threshold=.5, mode="any", seeds=SEEDS, agreement=estimates,
                per_scene=by_scene, fidelity=stats(scans), correlations=rank,
                pooled_absolute_median_m=rays["pooled_absolute_median_m"],
                pooled_shared_absolute_median_m=rays["pooled_shared_absolute_median_m"])


def ground_truth(dets_path, dataset, out):
    rows, missing, _ = gt.run(dets_path.parent, dets_path, dataset, thresholds=[.5])
    if missing or len(rows) != 700 or len({(r["scene"], r["scan"], r["offset"]) for r in rows}) != 700:
        raise ValueError((missing, len(rows)))
    write(out / "gt_rows.json", rows)
    result = {}
    for o in SIDEWAYS:
        sub = sorted([r for r in rows if r["offset"] == o], key=lambda r: (r["scene"], r["scan"]))
        if len(sub) != 100:
            raise ValueError(o)
        sc = np.array([r["scene"] for r in sub])
        counts = np.array([[sum(r[k] for r in sub if r["scene"] == s)
                            for k in ("n_gt", "real_tp", "render_tp")] for s in SCENES])
        total, real, render = map(int, counts.sum(0))
        idx = np.random.default_rng(PROTOCOL["boot_seed"]).integers(0, 10, (PROTOCOL["n_boot"], 10))
        n, a, b = counts[idx].sum(1).T
        result[arm(o[0])] = dict(n_gt=total, real_tp=real, render_tp=render,
                                 real_recall=real / total, render_recall=render / total,
                                 pooled_gap=(render - real) / total,
                                 pooled_gap_ci=np.percentile((b-a)/n, [2.5, 97.5]).tolist(),
                                 scan_gap_ci=cluster_bootstrap([r["render_recall"] - r["real_recall"] for r in sub], sc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pandaset", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rays = json.loads((args.source / "rays.json").read_text())
    path = args.source / "detections.json"
    scored = score_scans(json.loads(path.read_text()), rays["scans"])
    summary = summarize(scored, rays)
    write(args.out / "scan_metrics.json", rays)
    write(args.out / "agreement_rows.json", scored)
    write(args.out / "summary.json", summary)
    print(json.dumps(summary["agreement"], indent=1), flush=True)
    if args.pandaset:
        write(args.out / "gt_summary.json", ground_truth(path, args.pandaset, args.out))


if __name__ == "__main__":
    main()
