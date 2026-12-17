"""Give every real scan the same sample median absolute range error, without dropout."""
import argparse
import json
from pathlib import Path

import numpy as np

from echogap.submission import SCENES

TARGET_M = 0.111
SEEDS = (0, 1, 2)


def perturb(real, seed, scene, scan):
    xyz = real[:, :3].astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    if not len(real) or not np.isfinite(real).all() or np.any((r <= 0) | (r >= 500)):
        raise ValueError("Expected a finite sweep containing only real returns")
    rng = np.random.default_rng([seed, int(scene), scan])
    errors = rng.normal(0, 1, len(r))
    errors *= TARGET_M / np.median(np.abs(errors))
    if (r + errors <= 0).any():
        raise ValueError("Invalid noisy range")
    out = real.copy()
    out[:, :3] = xyz * ((r + errors) / r)[:, None]
    return out


def check(real, out):
    if out.shape != real.shape or not np.array_equal(real[:, 3:], out[:, 3:]):
        raise ValueError("Point count, intensity or time changed")
    xyz = real[:, :3].astype(np.float64)
    noisy = out[:, :3].astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    delta = np.linalg.norm(noisy, axis=1) - r
    deviation = np.linalg.norm(noisy - xyz * (1 + delta / r)[:, None], axis=1)
    med = float(np.median(np.abs(delta)))
    if not np.isfinite(delta).all() or abs(med - TARGET_M) > 0.00002 or deviation.max() > 0.00005:
        raise ValueError("Range or ray direction outside numerical tolerance")
    return dict(n=len(out), median_abs_m=med, mean_m=float(delta.mean()),
                std_m=float(delta.std()), p95_abs_m=float(np.percentile(np.abs(delta), 95)),
                max_off_ray_m=float(deviation.max()))


def prepare(root, out):
    folder = out / "inputs"
    folder.mkdir(exist_ok=False)
    rows = []
    for scene in SCENES:
        for scan in range(10):
            stem = f"{scene}_s{scan:02d}"
            real = np.fromfile(root / "rays" / scene / f"{stem}_real.bin", "<f4").reshape(-1, 5)
            for seed in SEEDS:
                name = f"{stem}_fixed{seed}.bin"
                path = folder / name
                perturb(real, seed, scene, scan).tofile(path)
                stats = check(real, np.fromfile(path, "<f4").reshape(-1, 5))
                rows.append(dict(scene=scene, scan=scan, seed=seed, file=name, **stats))
        print("Verified", scene, flush=True)
    (out / "checks.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.out)
