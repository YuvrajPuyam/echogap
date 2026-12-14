"""Paired comparisons with scene-level bootstrap CIs.
Usage:
  echogap-compare <rows_A.json> <rows_B.json> --out <dir> [--names A B]   two methods, same scans and poses
  echogap-compare <rows.json> --within --out <dir> [--names NAME]          each pose vs the true pose, one method

Inputs are agreement_rows.json files from echogap-aggregate. F1 is recomputed from the match counts
with the metrics.prf conventions, so rows written by older versions are scored the same way.
For each (threshold, match mode, offset) it reports the mean per-scan F1 difference (A - B) with a
95% CI from a bootstrap over scenes, and in how many scenes A beats B."""
import argparse
import json
from pathlib import Path

import numpy as np

from echogap.aggregate import jsonable
from echogap.metrics import PROTOCOL, cluster_bootstrap, prf


def _key(r):
    return (r["scene"], int(r["scan"]), tuple(float(v) for v in r["offset"]), float(r["thr"]), r["mode"])


def _f1(r):
    return prf(r["n_real"], r["n_render"], r["matched"])[2]


def paired(rows_a, rows_b):
    a = {_key(r): _f1(r) for r in rows_a}
    b = {_key(r): _f1(r) for r in rows_b}
    common = sorted(set(a) & set(b))
    out = {}
    for thr, mode, off in sorted({(k[3], k[4], k[2]) for k in common}):
        ks = [k for k in common if k[3] == thr and k[4] == mode and k[2] == off]
        fa = np.array([a[k] for k in ks], float)
        fb = np.array([b[k] for k in ks], float)
        ok = np.isfinite(fa) & np.isfinite(fb)
        scenes = np.array([k[0] for k in ks])[ok]
        d = (fa - fb)[ok]
        mean, lo, hi = cluster_bootstrap(d, scenes)
        per_scene = {s: float(d[scenes == s].mean()) for s in np.unique(scenes)}
        out[f"thr{thr}_{mode}_{off}"] = dict(
            thr=thr, mode=mode, offset=off, n_pairs=int(ok.sum()), n_scenes=len(per_scene),
            f1_a=float(fa[ok].mean()), f1_b=float(fb[ok].mean()), diff=mean, diff_lo=lo, diff_hi=hi,
            scenes_a_better=int(sum(v > 0 for v in per_scene.values())), per_scene_diff=per_scene)
    return out, len(set(a) ^ set(b))


def within(rows, base=(0.0, 0.0, 0.0)):
    """Each displaced pose against the true pose of the same scan: difference = F1(pose) - F1(true pose)."""
    off = lambda r: tuple(float(v) for v in r["offset"])
    moved = [r for r in rows if off(r) != base]
    ref = [dict(r, offset=o) for o in sorted({off(r) for r in moved}) for r in rows if off(r) == base]
    return paired(moved, ref)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+", help="one rows file with --within, else two")
    ap.add_argument("--out", required=True)
    ap.add_argument("--within", action="store_true", help="compare each sensor pose with the true pose")
    ap.add_argument("--names", nargs="+", default=None)
    x = ap.parse_args(argv)
    out = Path(x.out)
    out.mkdir(parents=True, exist_ok=True)
    if x.within:
        if len(x.rows) != 1:
            ap.error("--within takes one rows file")
        res, n_unpaired = within(json.load(open(x.rows[0])))
        name = (x.names or ["method"])[0]
        na, nb, title, stem = "pose", "true pose", f"Displacement effect, {name}: each pose vs the true pose", "within"
    else:
        if len(x.rows) != 2:
            ap.error("give two rows files, or one with --within")
        res, n_unpaired = paired(json.load(open(x.rows[0])), json.load(open(x.rows[1])))
        na, nb = (x.names or ["A", "B"])[:2]
        title, stem = f"Paired comparison: {na} vs {nb}", "paired"
    L = [f"# {title}", "",
         f"Difference = mean over paired scans of F1({na}) - F1({nb}). 95% CI: bootstrap over scenes "
         f"({PROTOCOL['n_boot']} resamples). Rows present in only one side: {n_unpaired}.", "",
         f"| offset (m) | thr | match | pairs | F1 {na} | F1 {nb} | difference [scene CI] | scenes where {na} is better |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        L.append(f"| {r['offset']} | {r['thr']} | {r['mode']} | {r['n_pairs']} | {r['f1_a']:.3f} | {r['f1_b']:.3f} | "
                 f"{r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {r['scenes_a_better']} / {r['n_scenes']} |")
    md = "\n".join(L) + "\n"
    open(out / f"{stem}.md", "w").write(md)
    json.dump(jsonable(dict(names=[na, nb], unpaired_rows=n_unpaired, results=res)), open(out / f"{stem}.json", "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
