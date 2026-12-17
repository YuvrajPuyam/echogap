"""Recompute rank correlations from recovered squared errors and the two run 1 scorers."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, kendalltau


def recover(source, inputs):
    raw = json.loads(inputs.read_text())
    errors = raw["scene_median_squared_m2"]
    scenes = sorted(errors)
    squared = np.array([errors[s] for s in scenes])
    if len(scenes) != 10 or not np.isclose(np.median(
            [r["median_squared_m2"] for r in raw["scene_001_scans"]]), errors["001"]):
        raise ValueError("Incomplete validation records")
    result = dict(median_of_scene_median_squared_m2=float(np.median(squared)),
                  note="The square root of this summary is not the original pooled absolute median.")
    for version, folder in (("v0.2", "results"), ("v0.3", "results_v03")):
        rows = json.loads((source / folder / "agreement_rows.json").read_text())
        f1 = {}
        for scene in scenes:
            subset = [r for r in rows if r["scene"] == scene and r["mode"] == "any"
                      and r["thr"] == 0.5 and not any(r["offset"])]
            if sorted(r["scan"] for r in subset) != list(range(10)):
                raise ValueError(scene)
            f1[scene] = float(np.mean([r["f1"] for r in subset]))
        rho, p = spearmanr(squared, list(f1.values()))
        tau, pk = kendalltau(squared, list(f1.values()))
        result[version] = dict(scene_f1=f1, rho=float(rho), p_asymptotic=float(p),
                               tau=float(tau), kendall_p=float(pk))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = recover(args.source, args.out / "legacy_inputs.json")
    text = json.dumps(results, indent=2, allow_nan=False)
    (args.out / "legacy_correlation.json").write_text(text + "\n")
    print(text)
