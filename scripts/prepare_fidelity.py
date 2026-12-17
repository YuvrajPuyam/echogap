"""Measure raw SplatAD rays and prepare paired detector controls, without changing old runs."""
import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from echogap.prep import floor
from echogap.submission import SCENES

SEEDS = (0, 1, 2)


def measure(data):
    gt, pred, got, prob, real_i, pred_i = [
        data[k] for k in ("gt_m", "pred_m", "returned", "drop_prob", "gt_intensity", "pred_intensity")]
    if got.dtype != bool or got.ndim != 1 or not all(
        a.shape == got.shape and np.isfinite(a).all() for a in (gt, pred, prob, real_i, pred_i)
    ):
        raise ValueError("Expected finite, aligned one-dimensional ray measurements")
    if (gt <= 0).any() or (prob < 0).any() or (prob > 1).any():
        raise ValueError("Invalid range or probability")
    keep = prob < 0.5  # Same threshold as render.py
    both = got & keep
    if not both.any():
        raise ValueError("No shared returns")
    err = pred[got] - gt[got]
    absolute = np.abs(err)
    shared = absolute[keep[got]]
    # torch.median takes the lower middle value. Preserve its convention for
    # the renderer's squared metric only. Absolute medians average both middle values.
    k = (len(err) - 1) // 2
    missed = int((got & ~keep).sum())
    false_returns = int((~got & keep).sum())
    row = dict(valid_rays=len(gt), gt_returns=int(got.sum()), shared_returns=len(shared),
               missed_returns=missed, false_returns=false_returns,
               drop_given_return=missed / int(got.sum()), ray_accuracy=float(np.mean(got == keep)),
               threshold_ties=int(np.sum(prob == 0.5)),
               model_median_squared_m2=float(np.partition(err ** 2, k)[k]),
               model_mean_squared_relative=float(np.mean((err / gt[got]) ** 2, dtype=np.float64)),
               intensity_rmse=float(np.sqrt(np.mean((pred_i[got] - real_i[got]) ** 2, dtype=np.float64))),
               absolute_median_m=float(np.median(absolute)), shared_absolute_median_m=float(np.median(shared)))
    return row, absolute, shared


def controls(real, row, seed, scene, scan):
    # For Z ~ N(0,1), P(|Z| <= q) = 0.5 at q = Phi^-1(0.75).
    sigma = row["shared_absolute_median_m"] / NormalDist().inv_cdf(0.75)
    rng = np.random.default_rng([seed, int(scene), scan])
    a, b = floor(real, sigma, row["drop_given_return"], rng)
    dr = np.linalg.norm(a[:, :3], axis=1) - np.linalg.norm(real[:, :3], axis=1)
    return a, b, dict(seed=seed, sigma_m=sigma, realized_median_m=float(np.median(np.abs(dr))),
                      realized_drop=1 - len(b) / len(real))


def prepare(root, cache, scenes=SCENES):
    rows, all_abs, shared_abs = [], [], []
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True)
    for scene in scenes:
        folder = root / "rays" / scene
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["step"] != 30000 or len(manifest["rows"]) != 10:
            raise ValueError(scene)
        for scan, ref in enumerate(manifest["rows"]):
            stem = f"{scene}_s{scan:02d}"
            if ref["scene"] != scene or ref["scan"] != scan:
                raise ValueError(stem)
            with np.load(folder / f"{stem}.npz") as data:
                row, absolute, shared = measure(data)
            for key in ("model_median_squared_m2", "model_mean_squared_relative", "gt_returns", "valid_rays"):
                if not np.isclose(ref[key], row[key], rtol=1e-5, atol=1e-9):
                    raise ValueError((stem, key, ref[key], row[key]))
            all_abs.append(absolute)
            shared_abs.append(shared)
            real = np.fromfile(folder / f"{stem}_real.bin", dtype="<f4").reshape(-1, 5)
            if len(real) != ref["real"] or row["false_returns"] + len(shared) != ref["render"]:
                raise ValueError(stem)
            row.update(scene=scene, scan=scan, frame=2 * scan + 1, real_points=len(real), controls=[])
            for seed in SEEDS:
                a, b, check = controls(real, row, seed, scene, scan)
                row["controls"].append(check)
                a.tofile(inputs / f"{stem}_noise{seed}.bin")
                b.tofile(inputs / f"{stem}_drop{seed}.bin")
            for dx in (0, -1, 1, -2, 2, -3, 3):
                name = f"{stem}_dx{dx}_dy0_dz0.bin"
                src = {0: folder, 1: cache, 2: cache, 3: root / "side" / scene}[abs(dx)] / name
                if not src.is_file() or src.stat().st_size == 0 or src.stat().st_size % 20:
                    raise ValueError(src)
                target = inputs / name
                if not target.exists():
                    target.symlink_to(src.resolve())
                if target.resolve() != src.resolve():
                    raise ValueError(target)
            real_path = inputs / f"{stem}_real.bin"
            if not real_path.exists():
                real_path.symlink_to((folder / real_path.name).resolve())
            rows.append(row)
        print(f"Prepared {scene}", flush=True)
    result = dict(scans=rows, pooled_absolute_median_m=float(np.median(np.concatenate(all_abs))),
                  pooled_shared_absolute_median_m=float(np.median(np.concatenate(shared_abs))))
    (root / "rays.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.cache)
