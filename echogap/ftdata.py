"""Training data for the detector fine-tuning study (variants A, B1, B2).

  A   real Pandar64 sweeps of the held-out frames of the training scenes
  B1  SplatAD renders of the same frames, at the recorded sensor pose
  B2  B1 plus renders with the sensor moved sideways (FT_OFFSETS)
Every variant is tested on REAL sweeps of scenes it never saw (scene folds), so no frame of a test
scene reaches training, neither real nor rendered.

Frames: the lidar frame of EchoGap (z up). The car drives along -y (checked on all 10 scenes, within
2 deg), so a sideways move is along x: +x is to the LEFT of the driving direction.
Renders from `echogap-render` are written in the ORIGINAL lidar frame (points + shift). For training,
the builder moves every sweep and its boxes into the frame of the sensor that produced it (subtract
the shift), so the detector always sees the sensor at the origin, as it does at test time.

Boxes are written in mmdet3d LiDAR format: x, y, z_bottom, dx (length, along heading), dy (width),
dz (height), yaw (from +x, counter-clockwise). PandaSet dimensions.y is the length (local y axis),
so the heading is R @ [0, 1, 0].

  echogap-ft build  <pandaset_root> <render_dir> <out_dir> [--scenes ...] [--offsets ...]
  echogap-ft infos  <out_dir> [--folds 5]        one train pkl per (variant, fold) + folds.json"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from echogap.gt import DETECTABLE, cuboids, eval_frames, points_in_boxes
from echogap.prep import sweep_in_frame
from echogap.submission import SCENES

# nuScenes class order of the CenterPoint head (task order: car | truck, constr. | bus, trailer | barrier |
# motorcycle, bicycle | pedestrian, cone). Label indices must follow this order.
CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone")
VEHICLE_IDS = (0, 1, 2, 3, 4)
# "Other Vehicle - Uncommon" is excluded: the class audit found the detector reads it as cones, not cars.
TRAIN_MAP = {k: CLASSES.index(v) for k, v in DETECTABLE.items() if k != "Other Vehicle - Uncommon"}
FT_OFFSETS = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (-2.0, 0.0, 0.0))
VARIANTS = ("A", "B1", "B2")
MIN_TRAIN_POINTS = 1  # a box is a training target if the sweep that is trained on has >= 1 point in it


def off_key(off):
    return "dx{:g}_dy{:g}_dz{:g}".format(*off)


def boxes_mm(ctr, dims, R):
    """PandaSet cuboids (centre, dims xyz = width/length/height, rotation) -> mmdet3d LiDAR [N, 7]."""
    if len(ctr) == 0:
        return np.zeros((0, 7))
    head = R[:, :, 1]                                   # local y axis = length direction
    yaw = np.arctan2(head[:, 1], head[:, 0])
    return np.c_[ctr[:, 0], ctr[:, 1], ctr[:, 2] - dims[:, 2] / 2, dims[:, 1], dims[:, 0], dims[:, 2], yaw]


def in_box_mm(points, box):
    """Boolean mask of points inside one mmdet3d LiDAR box (bottom-centre origin)."""
    x, y, zb, dx, dy, dz, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    px, py = points[:, 0] - x, points[:, 1] - y
    u, v = c * px + s * py, -s * px + c * py
    return (np.abs(u) <= dx / 2) & (np.abs(v) <= dy / 2) & (points[:, 2] >= zb) & (points[:, 2] <= zb + dz)


def labelled_boxes(seq_dir, frame, sweep, shift=(0.0, 0.0, 0.0), min_points=MIN_TRAIN_POINTS):
    """Training targets of one sweep: boxes of TRAIN_MAP classes in the sensor frame, with >= min_points
    points of THIS sweep inside. `sweep` must already be in the sensor frame (shift subtracted)."""
    ctr, dims, R, lab = cuboids(seq_dir, frame)
    keep = np.isin(lab, list(TRAIN_MAP))
    ctr, dims, R, lab = ctr[keep] - np.asarray(shift), dims[keep], R[keep], lab[keep]
    n = points_in_boxes(sweep[:, :3], ctr, dims, R) if len(ctr) else np.zeros(0, int)
    ok = n >= min_points
    return boxes_mm(ctr[ok], dims[ok], R[ok]), np.array([TRAIN_MAP[x] for x in lab[ok]], int), n[ok]


def _sample(bin_path, boxes, labels, idx):
    return dict(sample_idx=idx, lidar_points=dict(lidar_path=str(bin_path), num_pts_feats=5),
                instances=[dict(bbox_3d=[float(v) for v in b], bbox_label_3d=int(lb)) for b, lb in zip(boxes, labels)])


def build(pandaset_root, render_dir, out, scenes=SCENES, offsets=FT_OFFSETS, max_scans=40):
    """Write sensor-frame sweeps + labels for every scene: real (A) and renders at each offset (B1, B2).
    Frames = the 40 held-out frames per scene (the views SplatAD did not train on)."""
    out = Path(out)
    frames = eval_frames()[:max_scans]
    index = {}
    for scene in scenes:
        seq = Path(pandaset_root) / scene
        (out / "bins" / scene).mkdir(parents=True, exist_ok=True)
        man = json.load(open(Path(render_dir) / f"manifest_{scene}.json")) if render_dir else []
        rend = {(m["scan"], tuple(float(v) for v in m["offset"])): Path(m["bin"]) for m in man if m["kind"] == "render"}
        ent = {"real": [], **{off_key(o): [] for o in offsets}}
        missing = []
        for si, frame in enumerate(frames):
            frame = int(frame)
            real = sweep_in_frame(seq, frame, frame)
            boxes, labels, _ = labelled_boxes(seq, frame, real)
            p = out / "bins" / scene / f"f{frame:02d}_real.bin"
            real.tofile(p)
            ent["real"].append(dict(frame=frame, scan=si, bin=str(p), boxes=boxes.tolist(), labels=labels.tolist()))
            for off in offsets:
                src = rend.get((si, off))
                if src is None:
                    missing.append((si, off))
                    continue
                sw = np.fromfile(_local(src, render_dir), np.float32).reshape(-1, 5).copy()
                sw = sw[np.isfinite(sw).all(1)]
                sw[:, :3] -= np.asarray(off, np.float32)           # original lidar frame -> moved sensor frame
                b, lb, _ = labelled_boxes(seq, frame, sw, shift=off)
                q = out / "bins" / scene / f"f{frame:02d}_{off_key(off)}.bin"
                sw.astype(np.float32).tofile(q)
                ent[off_key(off)].append(dict(frame=frame, scan=si, bin=str(q), boxes=b.tolist(), labels=lb.tolist()))
        index[scene] = ent
        n_box = sum(len(e["labels"]) for e in ent["real"])
        print(f"scene {scene}: {len(ent['real'])} real sweeps ({n_box} boxes); renders per offset: "
              + ", ".join(f"{k}={len(v)}" for k, v in ent.items() if k != "real")
              + (f"; MISSING {len(missing)} renders" if missing else ""))
    meta = dict(scenes=list(scenes), offsets=[list(o) for o in offsets], frames=[int(f) for f in frames],
                classes=CLASSES, min_train_points=MIN_TRAIN_POINTS)
    json.dump(dict(meta=meta, index=index), open(out / "index.json", "w"))
    return index


def _local(p, render_dir):
    """Manifest paths are absolute on the machine that rendered; fall back to the file name in render_dir."""
    p = Path(p)
    return p if p.exists() else Path(render_dir) / p.name


def folds(scenes, k=5):
    scenes = list(scenes)
    size = len(scenes) // k
    return [dict(fold=i, test=scenes[i * size:(i + 1) * size],
                 train=scenes[:i * size] + scenes[(i + 1) * size:]) for i in range(k)]


def variant_samples(ent, variant, offsets):
    if variant == "A":
        keys = ["real"]
    elif variant == "B1":
        keys = [off_key((0.0, 0.0, 0.0))]
    elif variant == "B2":
        keys = [off_key(o) for o in offsets]
    else:
        raise ValueError(variant)
    return [s for k in keys for s in ent[k]]


def write_infos(out, k=5):
    out = Path(out)
    data = json.load(open(out / "index.json"))
    meta, index = data["meta"], data["index"]
    offsets = [tuple(o) for o in meta["offsets"]]
    fl = folds(meta["scenes"], k)
    (out / "infos").mkdir(exist_ok=True)
    for f in fl:
        for v in VARIANTS:
            smp = [s for sc in f["train"] for s in variant_samples(index[sc], v, offsets)]
            dl = [_sample(s["bin"], s["boxes"], s["labels"], i) for i, s in enumerate(smp)]
            info = dict(metainfo=dict(classes=CLASSES, dataset="echogap-ft", info_version="1.1"), data_list=dl)
            p = out / "infos" / f"train_{v}_fold{f['fold']}.pkl"
            pickle.dump(info, open(p, "wb"))
            nb = sum(len(s["instances"]) for s in dl)
            print(f"fold {f['fold']} {v:2s}: {len(dl):5d} sweeps, {nb:6d} boxes -> {p.name}")
    json.dump(fl, open(out / "folds.json", "w"), indent=1)
    return fl


def main(argv=None):
    ap = argparse.ArgumentParser(prog="echogap-ft")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pandaset_root"), b.add_argument("render_dir"), b.add_argument("out")
    b.add_argument("--scenes", nargs="+", default=list(SCENES))
    b.add_argument("--offsets", nargs="+", default=[",".join(f"{v:g}" for v in o) for o in FT_OFFSETS])
    b.add_argument("--max-scans", type=int, default=40)
    i = sub.add_parser("infos")
    i.add_argument("out"), i.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        offs = [tuple(float(v) for v in o.split(",")) for o in a.offsets]
        build(a.pandaset_root, a.render_dir, a.out, a.scenes, offs, a.max_scans)
    else:
        write_infos(a.out, a.folds)


if __name__ == "__main__":
    main()
