"""EchoGap submission format: what the benchmark asks for, how a submission is checked, and the
trivial baselines. Any lidar simulator can be scored, not only neurad-studio models; see
docs/SUBMISSION.md for the full specification.

  echogap-queries  <pandaset_root> <out.json> [--scenes ...] [--scans 10]   write the query list
  echogap-validate <submission_dir> <queries.json>                         check a submission
  echogap-baseline copy-real <pandaset_root> <queries.json> <out_dir>       'return the real sweep'
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from echogap.gt import eval_frames, lidar_to_world, not_ego

SCENES = ("001", "011", "016", "028", "053", "063", "084", "106", "123", "158")
OFFSETS = ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 1.0))
SIDEWAYS = tuple((float(dx), 0.0, 0.0) for dx in (0, 1, -1, 2, -2, 3, -3))
FORMAT_VERSION = "1"
REQUIRED_MANIFEST = {"method": str, "format_version": str, "beam_pattern": str, "uses_gt_actor_boxes": bool}
BEAM_PATTERNS = ("real", "own")


def sweep_name(scene, scan, offset):
    dx, dy, dz = offset
    return f"{scene}_s{scan:02d}_dx{dx:g}_dy{dy:g}_dz{dz:g}.bin"


def make_queries(pandaset_root, scenes=SCENES, n_scans=10, offsets=OFFSETS):
    frames = eval_frames()
    q = []
    for s in scenes:
        for k in range(n_scans):
            l2w = lidar_to_world(Path(pandaset_root) / s, int(frames[k]))
            for off in offsets:
                q.append(dict(scene=s, scan=k, frame=int(frames[k]), lidar_to_world=l2w.round(9).tolist(),
                              offset_lidar_m=list(off), file=sweep_name(s, k, off)))
    return dict(format_version=FORMAT_VERSION, dataset="PandaSet (Pandar64)", train_frames="all frames not in eval_frames()",
                eval_frames=eval_frames().tolist(), queries=q)


def validate(sub_dir, queries, min_points=10_000, max_points=400_000):
    """Return (errors, warnings). Errors make the submission unscorable; warnings are worth a look."""
    sub_dir, errors, warnings = Path(sub_dir), [], []
    mpath = sub_dir / "submission.json"
    if not mpath.exists():
        return [f"missing {mpath.name}"], warnings
    man = json.load(open(mpath))
    for k, t in REQUIRED_MANIFEST.items():
        if not isinstance(man.get(k), t):
            errors.append(f"submission.json: '{k}' missing or not {t.__name__}")
    if man.get("beam_pattern") not in BEAM_PATTERNS:
        errors.append(f"submission.json: beam_pattern must be one of {BEAM_PATTERNS}")
    if man.get("format_version") != queries["format_version"]:
        errors.append(f"format_version {man.get('format_version')} != queries {queries['format_version']}")
    for q in queries["queries"]:
        p = sub_dir / q["file"]
        if not p.exists():
            errors.append(f"missing sweep {q['file']}")
            continue
        raw = np.fromfile(p, np.float32)
        if raw.size % 5:
            errors.append(f"{q['file']}: size not a multiple of 5 float32 (x, y, z, intensity, t)")
            continue
        a = raw.reshape(-1, 5)
        if not np.isfinite(a).all():
            errors.append(f"{q['file']}: non-finite values")
            continue
        if not (min_points <= len(a) <= max_points):
            warnings.append(f"{q['file']}: {len(a)} points (expected {min_points}-{max_points} for Pandar64)")
        if a[:, 3].min() < 0 or a[:, 3].max() > 255:
            errors.append(f"{q['file']}: intensity outside 0-255")
        elif a[:, 3].max() <= 1.0 and len(a):
            warnings.append(f"{q['file']}: intensity max <= 1; expected 0-255")
        # Frame check: points must be in the ORIGINAL lidar frame of the true pose. The ground then sits
        # about 1.5-2.2 m below the origin whatever offset was rendered.
        r = np.linalg.norm(a[:, :2], axis=1)
        ring = a[(r > 5) & (r < 30)]
        if len(ring) > 100:
            ground = float(np.percentile(ring[:, 2], 5))
            if not (-3.0 <= ground <= -1.0):
                errors.append(f"{q['file']}: ground at z = {ground:.2f} m; points do not look like the original lidar frame")
    return errors, warnings


def copy_real(pandaset_root, queries, out_dir):
    """Baseline that ignores the sensor pose: every query gets the real sweep of its frame.
    Under detection agreement it scores F1 1.0 at every pose by construction, which is why agreement
    at displaced poses measures detection stability, not novel-view correctness."""
    import pandas as pd
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    for q in queries["queries"]:
        key = (q["scene"], q["frame"])
        if key not in cache:
            seq = Path(pandaset_root) / q["scene"]
            df = pd.read_pickle(seq / f"lidar/{q['frame']:02d}.pkl.gz")
            df = df[df["d"] == 0]
            pw = np.c_[df[["x", "y", "z"]].to_numpy(), np.ones(len(df))]
            pl = (np.linalg.inv(np.asarray(q["lidar_to_world"])) @ pw.T).T[:, :3]
            keep = not_ego(pl)
            cache[key] = np.c_[pl[keep], df["i"].to_numpy()[keep], np.zeros(keep.sum())].astype(np.float32)
        cache[key].tofile(out / q["file"])
    json.dump(dict(method="copy-real", format_version=FORMAT_VERSION, beam_pattern="real", uses_gt_actor_boxes=False,
                   note="returns the real sweep for every pose; a reference, not a simulator"),
              open(out / "submission.json", "w"), indent=1)


def main_queries(argv=None):
    ap = argparse.ArgumentParser(description="Write the EchoGap query list.")
    ap.add_argument("pandaset_root")
    ap.add_argument("out")
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    ap.add_argument("--scans", type=int, default=10)
    ap.add_argument("--sideways", action="store_true",
                    help="Recorded pose plus 1, 2 and 3 m to both sides on lidar x. Positive x is left.")
    a = ap.parse_args(argv)
    q = make_queries(a.pandaset_root, a.scenes, a.scans, SIDEWAYS if a.sideways else OFFSETS)
    json.dump(q, open(a.out, "w"), indent=1)
    print(f"{len(q['queries'])} queries -> {a.out}")


def main_validate(argv=None):
    ap = argparse.ArgumentParser(description="Check an EchoGap submission.")
    ap.add_argument("submission_dir")
    ap.add_argument("queries")
    a = ap.parse_args(argv)
    errors, warnings = validate(a.submission_dir, json.load(open(a.queries)))
    for w in warnings[:20]:
        print("WARN ", w)
    for e in errors[:50]:
        print("ERROR", e)
    print(f"{len(errors)} errors, {len(warnings)} warnings")
    sys.exit(1 if errors else 0)


def main_baseline(argv=None):
    ap = argparse.ArgumentParser(description="Write a trivial baseline submission.")
    ap.add_argument("kind", choices=["copy-real"])
    ap.add_argument("pandaset_root")
    ap.add_argument("queries")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    copy_real(a.pandaset_root, json.load(open(a.queries)), a.out_dir)
    print(f"wrote {a.kind} -> {a.out_dir}")
