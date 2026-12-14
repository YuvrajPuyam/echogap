"""EchoGap ground-truth anchor: score the detector against PandaSet cuboids on the real sweep and on
every rendered sweep, so the reference does not depend on the detector's own output on the real scan.
Usage: echogap-gt <run_dir> <detections.json> <pandaset_root> <out_dir> [--min-points 5] [--max-range 50]

Frame and split conventions follow neurad-studio's PandaSet dataparser (verified: raw frame 2k+1,
transformed with lidar_to_world below, reproduces EchoGap's real sweep k to 0 mm):
- eval scans = frames not in linspace(0, 79, 40) -> 1, 3, 5, ..., 77, 78; eval scan k = frame eval[k]
- lidar_to_world = front_camera_pose @ front_camera_from_lidar (pandaset_extrinsics.yaml)
GT set per scan (fixed across sensor poses): cuboids seen by the 360 lidar (sensor_id -1 or 0) whose
label is in DETECTABLE, centre within max_range of the true sensor pose, with >= min_points real
lidar points inside. Recall uses this set. Precision counts a detection (within max_range) as correct
if it matches any DETECTABLE cuboid within max_range + match radius, visible or not.
What this does NOT measure: an object that becomes visible or hidden only from a displaced pose.
Single-pass data has no real scan from that pose."""
import argparse
import json
from pathlib import Path

import numpy as np

from echogap.aggregate import jsonable, load_manifest
from echogap.metrics import PROTOCOL, cluster_bootstrap, match, scan_bootstrap, select

N_FRAMES, TRAIN_FRACTION = 80, 0.5
MIN_LIDAR_DIST = (1.0, 2.0, 2.0)  # neurad-studio drops points with |x|<1, |y|<2 and |z|<2 (returns from the ego car)

# Front-camera extrinsic from neurad-studio nerfstudio/data/dataparsers/pandaset_extrinsics.yaml.
_FRONT_CAM_FROM_LIDAR = dict(
    heading=dict(w=0.016213200031258722, x=0.0030578899383849464, y=0.7114721800418571, z=-0.7025205466606356),
    position=dict(x=0.0002585796504896516, y=-0.03907777167811011, z=-0.0440125762408362))

# PandaSet labels a nuScenes-trained detector has a class for (nuScenes class in the comment).
DETECTABLE = {
    "Car": "car", "Pickup Truck": "car", "Medium-sized Truck": "truck", "Semi-truck": "truck",
    "Bus": "bus", "Other Vehicle - Construction Vehicle": "construction_vehicle",
    "Other Vehicle - Uncommon": "car", "Other Vehicle - Pedicab": "bicycle", "Emergency Vehicle": "car",
    "Towed Object": "trailer", "Motorcycle": "motorcycle", "Motorized Scooter": "motorcycle",
    "Bicycle": "bicycle", "Personal Mobility Device": "bicycle", "Pedestrian": "pedestrian",
    "Pedestrian with Object": "pedestrian", "Cones": "traffic_cone", "Temporary Construction Barriers": "barrier",
}


def eval_frames(n=N_FRAMES, frac=TRAIN_FRACTION):
    train = np.linspace(0, n - 1, int(np.ceil(n * frac)), dtype=np.int64)
    return np.setdiff1d(np.arange(n), train)


def _quat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _pose(p):
    T = np.eye(4)
    T[:3, :3] = _quat(*(p["heading"][k] for k in "wxyz"))
    T[:3, 3] = [p["position"][k] for k in "xyz"]
    return T


def lidar_to_world(seq_dir, frame):
    cam = json.load(open(Path(seq_dir) / "camera/front_camera/poses.json"))
    return _pose(cam[frame]) @ _pose(_FRONT_CAM_FROM_LIDAR)


def real_points(seq_dir, frame):
    """Pandar64 points of one frame in the lidar frame (as in EchoGap's real sweep, without missing rays)."""
    import pandas as pd
    df = pd.read_pickle(Path(seq_dir) / f"lidar/{frame:02d}.pkl.gz")
    df = df[df["d"] == 0]
    pw = np.c_[df[["x", "y", "z"]].to_numpy(), np.ones(len(df))]
    pl = (np.linalg.inv(lidar_to_world(seq_dir, frame)) @ pw.T).T[:, :3]
    return pl[not_ego(pl)]


def not_ego(points):
    return (np.abs(points[:, :3]) >= np.asarray(MIN_LIDAR_DIST)).any(axis=1)


def cuboids(seq_dir, frame):
    """DETECTABLE cuboids of one frame in the lidar frame: centres [N,3], dims [N,3], R [N,3,3], labels."""
    import pandas as pd
    c = pd.read_pickle(Path(seq_dir) / f"annotations/cuboids/{frame:02d}.pkl.gz")
    c = c[c["cuboids.sensor_id"].isin([-1, 0]) & c["label"].isin(list(DETECTABLE))]
    w2l = np.linalg.inv(lidar_to_world(seq_dir, frame))
    ctr_w = np.c_[c[["position.x", "position.y", "position.z"]].to_numpy(float), np.ones(len(c))]
    ctr = (w2l @ ctr_w.T).T[:, :3]
    yaw = c["yaw"].to_numpy(float)
    Rz = np.zeros((len(c), 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = np.cos(yaw), -np.sin(yaw), np.sin(yaw), np.cos(yaw), 1
    R = w2l[:3, :3] @ Rz
    dims = c[["dimensions.x", "dimensions.y", "dimensions.z"]].to_numpy(float)
    return ctr, dims, R, c["label"].to_numpy()


def points_in_boxes(points, ctr, dims, R):
    """Number of points inside each oriented box."""
    out = np.zeros(len(ctr), int)
    for i in range(len(ctr)):
        local = (points - ctr[i]) @ R[i]  # R columns are box axes
        out[i] = int(np.all(np.abs(local) <= dims[i] / 2, axis=1).sum())
    return out


def gt_for_scan(seq_dir, frame, max_range, min_points):
    ctr, dims, R, labels = cuboids(seq_dir, frame)
    rng = np.linalg.norm(ctr[:, :2], axis=1)
    npts = points_in_boxes(real_points(seq_dir, frame), ctr, dims, R)
    return dict(ctr=ctr, labels=labels, range=rng, n_points=npts,
                recall_set=(rng <= max_range) & (npts >= min_points),
                precision_set=rng <= max_range + PROTOCOL["match_radius_m"])


def score_scan(det_entry, gt, thr, max_range):
    """Class-agnostic: recall over the visible GT set, precision of detections within max_range."""
    b, l, _ = select(det_entry, thr, "any")
    in_rng = np.linalg.norm(b[:, :2], axis=1) <= max_range if len(b) else np.zeros(0, bool)
    g_rec = (gt["ctr"][gt["recall_set"]], np.zeros(int(gt["recall_set"].sum()), int))
    g_pre = (gt["ctr"][gt["precision_set"]], np.zeros(int(gt["precision_set"].sum()), int))
    tp_rec = len(match(g_rec, (b, l), PROTOCOL["match_radius_m"]))
    tp_pre = len(match(g_pre, (b[in_rng], l[in_rng]), PROTOCOL["match_radius_m"]))
    n_gt, n_det = len(g_rec[0]), int(in_rng.sum())
    return dict(n_gt=n_gt, n_det=n_det, tp_rec=tp_rec, tp_pre=tp_pre,
                recall=tp_rec / n_gt if n_gt else np.nan, precision=tp_pre / n_det if n_det else np.nan)


def run(run_dir, det_path, pandaset_root, max_range=50.0, min_points=5, thresholds=None):
    dets = json.load(open(det_path))
    manifest = load_manifest(run_dir, dets)
    frames = eval_frames()
    thresholds = thresholds or PROTOCOL["score_thresholds"]
    real_by = {(m["scene"], m["scan"]): m["bin"] for m in manifest if m["kind"] == "real"}
    rows, missing = [], set()
    gt_cache = {}
    for m in manifest:
        if m["kind"] != "render" or real_by.get((m["scene"], m["scan"])) not in dets or m["bin"] not in dets:
            continue
        seq = Path(pandaset_root) / m["scene"]
        frame = int(frames[m["scan"]])
        if not (seq / f"annotations/cuboids/{frame:02d}.pkl.gz").exists():
            missing.add(m["scene"])
            continue
        key = (m["scene"], m["scan"])
        if key not in gt_cache:
            gt_cache[key] = gt_for_scan(seq, frame, max_range, min_points)
        gt = gt_cache[key]
        for thr in thresholds:
            r = score_scan(dets[real_by[key]], gt, thr, max_range)
            o = score_scan(dets[m["bin"]], gt, thr, max_range)
            rows.append(dict(scene=m["scene"], scan=m["scan"], frame=frame, offset=tuple(float(v) for v in m["offset"]),
                             thr=thr, n_gt=r["n_gt"], real_recall=r["recall"], render_recall=o["recall"],
                             real_precision=r["precision"], render_precision=o["precision"],
                             real_tp=r["tp_rec"], render_tp=o["tp_rec"], real_n_det=r["n_det"], render_n_det=o["n_det"]))
    return rows, sorted(missing), gt_cache


def summarize(rows):
    out = {}
    for thr in sorted({r["thr"] for r in rows}):
        for off in sorted({r["offset"] for r in rows}):
            sel = [r for r in rows if r["thr"] == thr and r["offset"] == off]
            sc = [r["scene"] for r in sel]
            d = [r["render_recall"] - r["real_recall"] for r in sel]
            dp = [r["render_precision"] - r["real_precision"] for r in sel]
            n_gt = sum(r["n_gt"] for r in sel)
            out[f"thr{thr}_{off}"] = dict(
                thr=thr, offset=off, n_scans=len(sel), n_scenes=len(set(sc)), n_gt=n_gt,
                real_recall=sum(r["real_tp"] for r in sel) / n_gt, render_recall=sum(r["render_tp"] for r in sel) / n_gt,
                recall_diff=cluster_bootstrap(d, sc), recall_diff_scan_ci=scan_bootstrap(d)[1:],
                real_precision=float(np.nanmean([r["real_precision"] for r in sel])),
                render_precision=float(np.nanmean([r["render_precision"] for r in sel])),
                precision_diff=cluster_bootstrap(dp, sc))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("detections")
    ap.add_argument("pandaset_root")
    ap.add_argument("out_dir")
    ap.add_argument("--max-range", type=float, default=50.0)
    ap.add_argument("--min-points", type=int, default=5)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, missing, _ = run(a.run_dir, a.detections, a.pandaset_root, a.max_range, a.min_points)
    if not rows:
        raise SystemExit(f"no scored scans; scenes without PandaSet files: {missing}")
    s = summarize(rows)
    scenes = sorted({r["scene"] for r in rows})
    L = ["# Detector vs PandaSet ground truth: real sweep and rendered sweeps", "",
         f"Scenes: {', '.join(scenes)} ({len(scenes)}). Skipped (no PandaSet files): {', '.join(missing) or 'none'}. "
         f"GT: detectable classes, centre <= {a.max_range:g} m, >= {a.min_points} real points inside; class-agnostic, "
         f"{PROTOCOL['match_radius_m']} m centre match. Recall is pooled over scans. Difference = render - real, "
         "mean over scans, 95% CI by scene bootstrap (wide and unstable with few scenes; scan-level CI also shown).", "",
         "| offset (m) | thr | scans | GT objects | recall real | recall render | recall diff [scene CI] | scan CI | precision real | precision render |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in s.values():
        m, lo, hi = v["recall_diff"]
        L.append(f"| {v['offset']} | {v['thr']} | {v['n_scans']} | {v['n_gt']} | {v['real_recall']:.3f} | {v['render_recall']:.3f} | "
                 f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] | [{v['recall_diff_scan_ci'][0]:+.3f}, {v['recall_diff_scan_ci'][1]:+.3f}] | "
                 f"{v['real_precision']:.3f} | {v['render_precision']:.3f} |")
    md = "\n".join(L) + "\n"
    open(out / "gt_summary.md", "w").write(md)
    json.dump(jsonable(rows), open(out / "gt_rows.json", "w"), indent=1)
    json.dump(jsonable(dict(protocol=PROTOCOL, max_range=a.max_range, min_points=a.min_points, scenes=scenes,
                            skipped=missing, summary=s)), open(out / "gt_summary.json", "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
