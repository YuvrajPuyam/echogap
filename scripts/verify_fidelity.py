"""Check raw rays, return counts, generated noise and paired scores from a completed experiment."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from echogap.submission import SCENES
from scripts.prepare_fidelity import measure


def verify(archive, folder):
    rows = json.loads((folder / "scan_metrics.json").read_text())["scans"]
    summary = json.loads((folder / "summary.json").read_text())
    scores = json.loads((folder / "agreement_rows.json").read_text())
    keys = [(scene, k) for scene in SCENES for k in range(10)]
    assert [(r["scene"], r["scan"]) for r in rows] == keys
    assert [(r["scene"], r["scan"]) for r in scores] == keys
    pairs = {(r["scene"], r["scan"]): r for r in rows}
    seen, checksums, pooled, shared, deviations = set(), {}, [], [], []
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            path = Path(member.name)
            if path.name == "checksums.txt":
                checksums[path.parent.name] = [line.split()[0] for line in stream.extractfile(member).read().decode().splitlines()]
            elif path.suffix == ".npz":
                scene, scan = path.stem.split("_s")
                key = (scene, int(scan))
                assert key not in seen and path.parent.name == scene
                seen.add(key)
                with np.load(io.BytesIO(stream.extractfile(member).read())) as raw:
                    values, absolute, both = measure(raw)
                ref = pairs[key]
                for name, value in values.items():
                    np.testing.assert_allclose(value, ref[name], rtol=1e-6, atol=1e-8)
                assert ref["shared_returns"] + ref["missed_returns"] == ref["gt_returns"]
                pooled.append(absolute)
                shared.append(both)
                deviations.extend(abs(c["realized_median_m"]-ref["shared_absolute_median_m"]) for c in ref["controls"])
    assert seen == set(keys) and set(checksums) == set(SCENES)
    assert len(deviations) == 300
    np.testing.assert_allclose(np.median(np.concatenate(pooled)), summary["pooled_absolute_median_m"])
    np.testing.assert_allclose(np.median(np.concatenate(shared)), summary["pooled_shared_absolute_median_m"])
    for trial in scores:
        for name, c in trial["counts"].items():
            f1 = 2 * c["matched"] / (c["n_real"] + c["n_render"])
            np.testing.assert_allclose(f1, trial["f1"][name])
    for key in ("recorded", "noise", "drop"):
        v = np.mean([r["f1"][key] for r in scores])
        np.testing.assert_allclose(v, summary["agreement"][key]["mean_ci"][0])
    return dict(scans_verified=len(seen), controls_verified=len(deviations),
                max_absolute_calibration_difference_m=float(max(deviations)),
                sha256_config_and_checkpoint=checksums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    checks = verify(args.archive, args.folder)
    (args.folder / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks["scans_verified"], "scans and", checks["controls_verified"], "calibration draws verified")
