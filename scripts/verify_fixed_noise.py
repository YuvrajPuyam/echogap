"""Regenerate detector inputs from the original real scans and check their hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.fixed_noise import perturb, SEEDS, SCENES
from scripts.score_fixed_noise import calibration
from scripts.score_fidelity import write


def hashes(path):
    return {Path(name).name: digest for digest, name in
            (line.split() for line in path.read_text().splitlines())}


def verify(source):
    original = hashes(source / "real.sha256")
    expected = hashes(source / "input.sha256")
    checks = {r["file"]: r for r in json.loads((source / "checks.json").read_text())}
    if len(original) != len(SCENES)*10 or len(expected) != len(original)*len(SEEDS) or checks.keys() != expected.keys():
        raise ValueError("Missing scans or trials")
    for scene in SCENES:
        for i in range(10):
            stem = f"{scene}_s{i:02d}"
            name = stem + "_real.bin"
            raw = (source / "fixed_real" / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != original[name]:
                raise ValueError(name)
            real = np.frombuffer(raw, dtype="<f4").reshape(-1, 5)
            ranges = np.sqrt((real[:, :3].astype(float)**2).sum(axis=1))
            for seed in SEEDS:
                file = f"{stem}_fixed{seed}.bin"
                noisy = perturb(real, seed, scene, i)
                if hashlib.sha256(noisy.tobytes()).hexdigest() != expected[file]:
                    raise ValueError(file)
                dr = np.sqrt((noisy[:, :3].astype(float)**2).sum(axis=1)) - ranges
                np.testing.assert_array_equal(real[:, 3:], noisy[:, 3:])
                c = checks[file]
                np.testing.assert_allclose([np.median(abs(dr)), dr.mean(), dr.std()],
                                           [c["median_abs_m"], c["mean_m"], c["std_m"]], atol=1e-10)
    return dict(real_hashes_verified=len(original), noisy_hashes_verified=len(expected),
                calibration=calibration(list(checks.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = verify(args.source)
    print(result)
    write(args.out / "fixed_111mm_verification.json", result)
