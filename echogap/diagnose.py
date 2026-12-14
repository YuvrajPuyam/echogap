"""EchoGap sensor diagnosis without a detector run: compare real and rendered sweeps point by point
on ground-truth objects, and link what changed to whether the detector kept or lost each object.
Usage: echogap-diagnose <sweeps_dir> <detections.json> <pandaset_root> <out_dir> [--thr 0.5]

Needs the real and rendered .bin sweeps on disk (x, y, z, intensity 0-255, t) and PandaSet files
for the scenes being diagnosed. For every GT object (detectable class, <= 50 m, >= 5 real points)
and every rendered pose it records: points inside the box (real vs render), mean intensity of those
points, and whether the detector found the object (class-agnostic, 2 m match) on each sweep.
'Lost' = found on the real sweep, not on the render. 'Kept' = found on both."""
import argparse
import json
from pathlib import Path

import numpy as np

from echogap.aggregate import jsonable, manifest_from_names
from echogap.gt import cuboids, eval_frames
from echogap.metrics import PROTOCOL, match, select

RANGE_BINS = [(0, 20), (20, 40), (40, 50)]
VALID_MAX_M = 500.0  # real sweeps include 'missing' rays at 2 km; they are not returns


def load_bin(p):
    a = np.fromfile(p, np.float32).reshape(-1, 5)
    return a[np.linalg.norm(a[:, :3], axis=1) < VALID_MAX_M]


def box_stats(pts, ctr, dims, R):
    """Per box: number of points inside and their mean intensity (NaN if none)."""
    n = np.zeros(len(ctr), int)
    inten = np.full(len(ctr), np.nan)
    for i in range(len(ctr)):
        local = (pts[:, :3] - ctr[i]) @ R[i]
        m = np.all(np.abs(local) <= dims[i] / 2, axis=1)
        n[i] = int(m.sum())
        if n[i]:
            inten[i] = float(pts[m, 3].mean())
    return n, inten


def found(det_entry, ctr, thr):
    """Per GT box: detected at score >= thr (one-to-one match, as in scoring), and the highest score of
    any detection (score >= 0.05) whose BEV centre is within the match radius (no assignment)."""
    b, l, _ = select(det_entry, thr, "any")
    pairs = match((ctr, np.zeros(len(ctr), int)), (b, l), PROTOCOL["match_radius_m"])
    f = np.zeros(len(ctr), bool)
    f[[i for i, _, _ in pairs]] = True
    b2, _, s2 = select(det_entry, 0.05, "any")
    best = np.zeros(len(ctr))
    if len(b2) and len(ctr):
        d = np.linalg.norm(ctr[:, None, :2] - b2[None, :, :2], axis=-1)
        best = np.where(d <= PROTOCOL["match_radius_m"], s2[None, :], 0.0).max(axis=1)
    return f, best


def position_error(real_pts, rend_pts, ctr, dims, R, pad=0.3):
    """Per box (padded by `pad` m): median distance from each rendered point to the nearest real point,
    and from each real point to the nearest rendered point (a two-sided chamfer, as medians)."""
    from scipy.spatial import cKDTree
    out = np.full((len(ctr), 2), np.nan)
    for i in range(len(ctr)):
        half = dims[i] / 2 + pad
        mr = np.all(np.abs((real_pts[:, :3] - ctr[i]) @ R[i]) <= half, axis=1)
        mo = np.all(np.abs((rend_pts[:, :3] - ctr[i]) @ R[i]) <= half, axis=1)
        if mr.sum() >= 3 and mo.sum() >= 3:
            a, b = real_pts[mr, :3], rend_pts[mo, :3]
            out[i] = [np.median(cKDTree(a).query(b)[0]), np.median(cKDTree(b).query(a)[0])]
    return out


def range_profile(pts, edges=(0, 10, 20, 30, 40, 50, 60, 80)):
    r = np.linalg.norm(pts[:, :2], axis=1)
    cnt = np.histogram(r, bins=edges)[0]
    inten = [float(pts[(r >= a) & (r < b), 3].mean()) if ((r >= a) & (r < b)).any() else np.nan for a, b in zip(edges[:-1], edges[1:])]
    return cnt.tolist(), inten


def run(sweeps_dir, det_path, pandaset_root, thr=0.5, min_points=5, max_range=50.0):
    dets = json.load(open(det_path))
    by_name = {Path(k).name: k for k in dets}
    man = manifest_from_names([str(p) for p in Path(sweeps_dir).glob("*.bin")])
    frames = eval_frames()
    real = {(m["scene"], m["scan"]): m["bin"] for m in man if m["kind"] == "real"}
    objs, profiles = [], []
    for m in man:
        if m["kind"] != "render":
            continue
        key = (m["scene"], m["scan"])
        seq = Path(pandaset_root) / m["scene"]
        frame = int(frames[m["scan"]])
        if key not in real or not (seq / f"annotations/cuboids/{frame:02d}.pkl.gz").exists():
            continue
        dr, do = by_name.get(Path(real[key]).name), by_name.get(Path(m["bin"]).name)
        if dr is None or do is None:
            continue
        ctr, dims, R, labels = cuboids(seq, frame)
        rp, op = load_bin(real[key]), load_bin(m["bin"])
        n_r, i_r = box_stats(rp, ctr, dims, R)
        n_o, i_o = box_stats(op, ctr, dims, R)
        rng = np.linalg.norm(ctr[:, :2], axis=1)
        keep = (rng <= max_range) & (n_r >= min_points)
        (f_r, s_r), (f_o, s_o) = found(dets[dr], ctr, thr), found(dets[do], ctr, thr)
        perr = position_error(rp, op, ctr, dims, R)
        off = tuple(float(v) for v in m["offset"])
        for i in np.flatnonzero(keep):
            objs.append(dict(scene=m["scene"], scan=m["scan"], offset=off, label=str(labels[i]), range=float(rng[i]),
                             n_real=int(n_r[i]), n_render=int(n_o[i]), int_real=float(i_r[i]), int_render=float(i_o[i]),
                             found_real=bool(f_r[i]), found_render=bool(f_o[i]), score_real=float(s_r[i]),
                             score_render=float(s_o[i]), err_render_to_real_m=float(perr[i, 0]),
                             err_real_to_render_m=float(perr[i, 1])))
        cr, ir = range_profile(rp)
        co, io_ = range_profile(op)
        profiles.append(dict(scene=m["scene"], scan=m["scan"], offset=off, n_real=len(rp), n_render=len(op),
                             count_real=cr, count_render=co, int_real=ir, int_render=io_))
    return objs, profiles


def _med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def report(objs, profiles, thr):
    offs = sorted({o["offset"] for o in objs})
    L = ["# Sensor diagnosis: real vs rendered points on ground-truth objects", "",
         f"Scenes: {', '.join(sorted({o['scene'] for o in objs}))}. Objects: detectable GT, <= 50 m, >= 5 real points. "
         f"Detection: class-agnostic, score >= {thr}, 2 m match. Point ratio = render points / real points in the box.", "",
         "## Whole sweep", "",
         "| offset (m) | points real | points render | render / real |", "|---|---|---|---|"]
    for off in offs:
        P = [p for p in profiles if p["offset"] == off]
        a, b = sum(p["n_real"] for p in P), sum(p["n_render"] for p in P)
        L.append(f"| {off} | {a} | {b} | {b / a:.3f} |")
    edges = (0, 10, 20, 30, 40, 50, 60, 80)
    L += ["", "## By range, true pose (all points)", "", "| range (m) | count render / real | mean intensity real | mean intensity render |", "|---|---|---|---|"]
    P = [p for p in profiles if p["offset"] == (0.0, 0.0, 0.0)]
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        cr, co = sum(p["count_real"][j] for p in P), sum(p["count_render"][j] for p in P)
        L.append(f"| {a}-{b} | {co / cr if cr else float('nan'):.3f} | {np.nanmean([p['int_real'][j] for p in P]):.1f} | "
                 f"{np.nanmean([p['int_render'][j] for p in P]):.1f} |")
    L += ["", "## On objects, by sensor pose", "",
          "| offset (m) | objects | median point ratio | objects with < 5 render points | median intensity real | median intensity render |",
          "|---|---|---|---|---|---|"]
    for off in offs:
        O = [o for o in objs if o["offset"] == off]
        ratio = [o["n_render"] / o["n_real"] for o in O]
        L.append(f"| {off} | {len(O)} | {_med(ratio):.2f} | {np.mean([o['n_render'] < 5 for o in O]):.0%} | "
                 f"{_med([o['int_real'] for o in O]):.1f} | {_med([o['int_render'] for o in O]):.1f} |")
    L += ["", "## Lost vs kept objects, true pose", "",
          "Lost = detected on the real sweep, missed on the render. Kept = detected on both.", "",
          "| group | objects | median range (m) | median real points | median point ratio | median intensity real | median intensity render | median intensity ratio | median best score real | median best score render | median point error render->real (cm) | median point error real->render (cm) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    O = [o for o in objs if o["offset"] == (0.0, 0.0, 0.0)]
    for name, sel in [("kept", [o for o in O if o["found_real"] and o["found_render"]]),
                      ("lost", [o for o in O if o["found_real"] and not o["found_render"]]),
                      ("gained (render only)", [o for o in O if not o["found_real"] and o["found_render"]])]:
        if not sel:
            continue
        L.append(f"| {name} | {len(sel)} | {_med([o['range'] for o in sel]):.1f} | {_med([o['n_real'] for o in sel]):.0f} | "
                 f"{_med([o['n_render'] / o['n_real'] for o in sel]):.2f} | {_med([o['int_real'] for o in sel]):.1f} | "
                 f"{_med([o['int_render'] for o in sel]):.1f} | {_med([o['int_render'] / o['int_real'] for o in sel if o['int_real'] > 0]):.2f} | "
                 f"{_med([o['score_real'] for o in sel]):.2f} | {_med([o['score_render'] for o in sel]):.2f} | "
                 f"{100 * _med([o['err_render_to_real_m'] for o in sel]):.1f} | {100 * _med([o['err_real_to_render_m'] for o in sel]):.1f} |")
    L += ["", "## Lost share by range, true pose", "", "| range (m) | detected on real | lost on render | lost share |", "|---|---|---|---|"]
    for a, b in RANGE_BINS:
        S = [o for o in O if a <= o["range"] < b and o["found_real"]]
        lost = sum(not o["found_render"] for o in S)
        L.append(f"| {a}-{b} | {len(S)} | {lost} | {lost / len(S) if S else float('nan'):.0%} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweeps_dir")
    ap.add_argument("detections")
    ap.add_argument("pandaset_root")
    ap.add_argument("out_dir")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    objs, profiles = run(a.sweeps_dir, a.detections, a.pandaset_root, a.thr)
    if not objs:
        raise SystemExit("nothing to diagnose: need real + rendered .bin files and PandaSet files for the same scene")
    md = report(objs, profiles, a.thr)
    open(out / "diagnosis.md", "w").write(md)
    json.dump(jsonable(dict(objects=objs, profiles=profiles)), open(out / "diagnosis.json", "w"))
    print(md)


if __name__ == "__main__":
    main()
