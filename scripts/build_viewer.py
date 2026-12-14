"""Build a self-contained 3D viewer (one HTML file) for real vs rendered lidar of one scene.
Usage: python scripts/build_viewer.py <sweeps_dir> <detections.json> <pandaset_root> <scene> <out.html> [--scans 0 1]

Per scan it embeds: the real sweep, the rendered sweep at each sensor pose (points in the original
lidar frame), each rendered point's distance to the nearest real point, the PandaSet boxes used by
echogap-gt (status per pose: kept / lost / gained / missed on both) and the detector's boxes at score >= 0.5.
Points are stored as int16 centimetres, so positions are exact to 1 cm."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from echogap.diagnose import found, load_bin
from echogap.gt import cuboids, eval_frames, points_in_boxes

OFFSETS = [(0, 0, 0), (0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 0, 1)]
CROP_M = 80.0


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def pack(pts, ref_tree=None):
    pts = pts[np.all(np.abs(pts[:, :3]) < CROP_M, axis=1)]
    xyz = np.round(pts[:, :3] * 100).astype(np.int16)
    inten = np.clip(pts[:, 3], 0, 255).astype(np.uint8)
    d = {"n": len(pts), "xyz": b64(xyz), "i": b64(inten)}
    if ref_tree is not None:
        dist = ref_tree.query(pts[:, :3])[0]
        d["d"] = b64(np.clip(dist * 100, 0, 255).astype(np.uint8))  # cm, capped at 255
    return d


def det_boxes(entry, thr=0.5):
    out = []
    for b, s in zip(entry["boxes"], entry["scores"]):
        if s >= thr:
            x, y, z, dx, dy, dz, yaw = b[:7]  # mmdet3d LiDAR boxes: z is the box bottom
            out.append([round(v, 3) for v in (x, y, z + dz / 2, dx, dy, dz, yaw)] + [round(s, 2)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps_dir"), ap.add_argument("detections"), ap.add_argument("pandaset_root")
    ap.add_argument("scene"), ap.add_argument("out")
    ap.add_argument("--scans", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    dets = json.load(open(a.detections))
    by_name = {Path(k).name: k for k in dets}
    seq = Path(a.pandaset_root) / a.scene
    frames = eval_frames()
    scans = []
    for si in a.scans:
        stem = f"{a.scene}_s{si:02d}"
        real = load_bin(Path(a.sweeps_dir) / f"{stem}_real.bin")
        tree = cKDTree(real[:, :3])
        ctr, dims, R, labels = cuboids(seq, int(frames[si]))
        n_real = points_in_boxes(real[:, :3], ctr, dims, R)
        rng = np.linalg.norm(ctr[:, :2], axis=1)
        keep = (rng <= 50) & (n_real >= 5)  # the echogap-gt set
        ctr, dims, R, labels, rng = ctr[keep], dims[keep], R[keep], labels[keep], rng[keep]
        det_real = dets[by_name[f"{stem}_real.bin"]]
        f_real, s_real = found(det_real, ctr, 0.5)
        poses = []
        for off in OFFSETS:
            name = f"{stem}_dx{off[0]:g}_dy{off[1]:g}_dz{off[2]:g}.bin"
            rend = load_bin(Path(a.sweeps_dir) / name)
            det_r = dets[by_name[name]]
            f_r, s_r = found(det_r, ctr, 0.5)
            status = np.where(f_real & f_r, "kept", np.where(f_real, "lost", np.where(f_r, "gained", "missed")))
            poses.append(dict(offset=off, points=pack(rend, tree), dets=det_boxes(det_r), status=status.tolist(),
                              score=np.round(s_r, 2).tolist()))
        boxes = [dict(c=np.round(ctr[i], 3).tolist(), d=np.round(dims[i], 3).tolist(), R=np.round(R[i], 5).tolist(),
                      label=str(labels[i]), range=round(float(rng[i]), 1), score_real=round(float(s_real[i]), 2))
                 for i in range(len(ctr))]
        scans.append(dict(scan=si, frame=int(frames[si]), real=pack(real), real_dets=det_boxes(det_real), boxes=boxes, poses=poses))
        print(f"scan {si}: {len(real)} real points, {len(boxes)} GT objects, lost at true pose: "
              f"{sum(s == 'lost' for s in poses[0]['status'])}")
    data = dict(scene=a.scene, scans=scans)
    html = Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
    Path(a.out).write_text(html.replace("/*__DATA__*/null", json.dumps(data)), encoding="utf-8")
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
