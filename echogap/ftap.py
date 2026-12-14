"""Score the fine-tuning study on REAL test sweeps (and, secondary, on SplatAD renders of the test scenes).

Two metrics per detector, both against PandaSet labels:
  1. EchoGap GT recall / precision: class-agnostic, 2 m BEV centre match, score >= 0.5, labels of
     detectable classes within 50 m with >= 5 real points (same as echogap-gt).
  2. UniSim-style vehicle AP: BEV IoU at 0.1/0.3/0.5/0.7/0.8, mAP = their mean (UniSim appendix A4.5).
     Vehicles = car, truck, construction vehicle, bus, trailer. Region: within 50 m all around (UniSim used
     x 0..80 m forward, y +-40 m with PIXOR; CenterPoint here covers +-51.2 m, so the range differs).
     Labelled vehicles in the region with < 5 real points are 'ignore': a detection on them is neither
     TP nor FP. AP = area under the all-point interpolated precision-recall curve.
Confidence intervals resample whole scenes (each scene is a test scene in exactly one fold).

  echogap-ft-score <ft_dir> <pandaset_root> <out_dir> --det NAME=det.json [NAME=det.json ...]"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from echogap.ftdata import VEHICLE_IDS, boxes_mm
from echogap.gt import cuboids, gt_for_scan, DETECTABLE
from echogap.metrics import match

IOU_THRESHOLDS = (0.1, 0.3, 0.5, 0.7, 0.8)
MAX_RANGE, MIN_POINTS, SCORE_THR, N_BOOT = 50.0, 5, 0.5, 2000
VEHICLE_LABELS = {k for k, v in DETECTABLE.items() if v in ("car", "truck", "construction_vehicle", "bus", "trailer")
                  and k != "Other Vehicle - Uncommon"}


# ---------- BEV IoU of rotated boxes (convex polygon clipping, no extra dependency) ----------
def bev_corners(box):
    x, y, _, dx, dy, _, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    loc = np.array([[dx, dy], [-dx, dy], [-dx, -dy], [dx, -dy]]) / 2
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]      # counter-clockwise


def _clip(subject, clipper):
    out = subject
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not len(inp):
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if sp * sq < 0:
                t = sp / (sp - sq)
                out.append(p + t * (q - p))
    return np.array(out)


def _area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def bev_iou(a, b):
    pa, pb = bev_corners(a), bev_corners(b)
    if np.linalg.norm(a[:2] - b[:2]) > (np.hypot(a[3], a[4]) + np.hypot(b[3], b[4])) / 2:
        return 0.0
    inter = _area(_clip(pa, pb))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union > 0 else 0.0


# ---------- AP ----------
def iou_matrix(dets, gts):
    """BEV IoU for every (detection, label) pair; exact polygon IoU only for pairs whose centres are close."""
    m = np.zeros((len(dets), len(gts)))
    if not len(dets) or not len(gts):
        return m
    d = np.linalg.norm(dets[:, None, :2] - gts[None, :, :2], axis=2)
    reach = (np.hypot(dets[:, 3], dets[:, 4])[:, None] + np.hypot(gts[:, 3], gts[:, 4])[None, :]) / 2
    for i, j in zip(*np.nonzero(d <= reach)):
        m[i, j] = bev_iou(dets[i], gts[j])
    return m


def frame_ap_records(scores, iou, iou_ign, thr):
    """Greedy match of one frame at IoU thr, highest score first. Returns (scores, tp flags, n_gt)
    of the counted detections; a detection that only overlaps an ignored label is dropped."""
    used = np.zeros(iou.shape[1], bool)
    rec_s, rec_tp = [], []
    for i in np.argsort(-scores):
        cand = np.where(used, -1.0, iou[i]) if iou.shape[1] else np.zeros(0)
        j = int(np.argmax(cand)) if len(cand) else -1
        if j >= 0 and cand[j] >= thr:
            used[j] = True
            rec_s.append(scores[i]); rec_tp.append(True)
        elif iou_ign.shape[1] and iou_ign[i].max() >= thr:
            continue
        else:
            rec_s.append(scores[i]); rec_tp.append(False)
    return rec_s, rec_tp, iou.shape[1]


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return np.nan
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, bool)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.r_[0.0, rec, 1.0]
    mpre = np.r_[0.0, prec, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


# ---------- per-frame evaluation ----------
def vehicle_gt(seq, frame):
    """Labelled vehicles within MAX_RANGE: (counted boxes, ignored boxes) in mmdet3d format."""
    from echogap.gt import real_points, points_in_boxes
    ctr, dims, R, lab = cuboids(seq, frame)
    veh = np.isin(lab, list(VEHICLE_LABELS)) & (np.linalg.norm(ctr[:, :2], axis=1) <= MAX_RANGE)
    n = points_in_boxes(real_points(seq, frame), ctr[veh], dims[veh], R[veh])
    b = boxes_mm(ctr[veh], dims[veh], R[veh])
    return b[n >= MIN_POINTS], b[n < MIN_POINTS]


def eval_frame(entry, seq, frame, cache):
    key = (str(seq), frame)
    if key not in cache:
        cache[key] = dict(gt=gt_for_scan(seq, frame, MAX_RANGE, MIN_POINTS), veh=vehicle_gt(seq, frame))
    g = cache[key]
    boxes = np.asarray(entry["boxes"], float).reshape(-1, 9)
    scores, labels = np.asarray(entry["scores"], float), np.asarray(entry["labels"], int)
    # 1. EchoGap GT recall / precision (class-agnostic, 2 m)
    sel = scores >= SCORE_THR
    b5 = boxes[sel]
    in_rng = np.linalg.norm(b5[:, :2], axis=1) <= MAX_RANGE if len(b5) else np.zeros(0, bool)
    gr = g["gt"]
    rec_set = (gr["ctr"][gr["recall_set"]], np.zeros(int(gr["recall_set"].sum()), int))
    pre_set = (gr["ctr"][gr["precision_set"]], np.zeros(int(gr["precision_set"].sum()), int))
    tp_rec = len(match(rec_set, (b5, np.zeros(len(b5), int)), 2.0))
    tp_pre = len(match(pre_set, (b5[in_rng], np.zeros(int(in_rng.sum()), int)), 2.0))
    out = dict(n_gt=len(rec_set[0]), tp_rec=tp_rec, n_det=int(in_rng.sum()), tp_pre=tp_pre, ap={})
    # 2. vehicle AP records per IoU threshold (all scores; AP sweeps the score)
    veh = np.isin(labels, VEHICLE_IDS) & (np.linalg.norm(boxes[:, :2], axis=1) <= MAX_RANGE) if len(boxes) else np.zeros(0, bool)
    gts, ign = g["veh"]
    iou, iou_ign = iou_matrix(boxes[veh], gts), iou_matrix(boxes[veh], ign)
    for t in IOU_THRESHOLDS:
        out["ap"][t] = frame_ap_records(scores[veh], iou, iou_ign, t)
    return out


def summarize(per_scene, rng):
    """per_scene: scene -> list of frame results. Pooled point estimate + scene-bootstrap draws."""
    scenes = sorted(per_scene)
    S = {}
    for sc in scenes:
        fr = per_scene[sc]
        S[sc] = dict(n=np.array([sum(f[k] for f in fr) for k in ("n_gt", "tp_rec", "n_det", "tp_pre")]),
                     ap={t: (np.array([x for f in fr for x in f["ap"][t][0]], float),
                             np.array([x for f in fr for x in f["ap"][t][1]], bool),
                             sum(f["ap"][t][2] for f in fr)) for t in IOU_THRESHOLDS})

    def pooled(sel):
        n = sum(S[s]["n"] for s in sel)
        res = dict(recall=n[1] / max(n[0], 1), precision=n[3] / max(n[2], 1))
        for t in IOU_THRESHOLDS:
            res[f"AP@{t}"] = average_precision(np.concatenate([S[s]["ap"][t][0] for s in sel]),
                                               np.concatenate([S[s]["ap"][t][1] for s in sel]),
                                               sum(S[s]["ap"][t][2] for s in sel))
        res["mAP"] = float(np.mean([res[f"AP@{t}"] for t in IOU_THRESHOLDS]))
        return res

    point = pooled(scenes)
    draws = [pooled(list(rng.choice(scenes, len(scenes)))) for _ in range(N_BOOT)]
    return point, draws


def main(argv=None):
    ap = argparse.ArgumentParser(prog="echogap-ft-score")
    ap.add_argument("ft_dir"), ap.add_argument("pandaset_root"), ap.add_argument("out")
    ap.add_argument("--det", nargs="+", required=True, help="NAME=detections.json; NAME = A|B1|B2|base, optionally with "
                    "a ':render' suffix for the render test set. Several files per NAME (one per fold) are merged.")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(Path(a.ft_dir) / "index.json"))["index"]
    by_bin = {}
    for scene, ent in index.items():
        for kind, lst in ent.items():
            for s in lst:
                by_bin[Path(s["bin"]).name] = (scene, s["frame"], kind)
    dets = defaultdict(dict)
    for spec in a.det:
        name, path = spec.split("=", 1)
        for k, v in json.load(open(path)).items():
            dets[name][Path(k).name] = v
    cache, results, draws = {}, {}, {}
    for name, d in dets.items():
        per_scene = defaultdict(list)
        for binname, entry in d.items():
            if binname not in by_bin:
                continue
            scene, frame, _ = by_bin[binname]
            per_scene[scene].append(eval_frame(entry, Path(a.pandaset_root) / scene, frame, cache))
        rng = np.random.default_rng(0)
        results[name], draws[name] = summarize(per_scene, rng)
        results[name]["n_scenes"], results[name]["n_frames"] = len(per_scene), sum(len(v) for v in per_scene.values())
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in results[name].items()})
    # paired differences on the same scene draws (same rng seed -> same scene resamples per name)
    diffs = {}
    for x, y in [("B1", "A"), ("B2", "A"), ("B2", "B1"), ("A", "base"), ("B1", "base")]:
        if x in draws and y in draws:
            for m in ("recall", "mAP", "AP@0.7"):
                d = np.array([dx[m] - dy[m] for dx, dy in zip(draws[x], draws[y])])
                diffs[f"{x}-{y} {m}"] = [results[x][m] - results[y][m], *np.nanpercentile(d, [2.5, 97.5])]
    for k, v in diffs.items():
        print(f"{k:22s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    json.dump(dict(protocol=dict(iou=IOU_THRESHOLDS, max_range=MAX_RANGE, min_points=MIN_POINTS, score_thr=SCORE_THR,
                                 n_boot=N_BOOT), results=results, paired=diffs), open(out / "ft_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
