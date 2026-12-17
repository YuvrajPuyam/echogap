"""EchoGap stage C: detection agreement per (scene, scan, offset) from manifests + detections, then
aggregate per offset with scene-level bootstrap CIs, a confidence-drop check, and the
agreement-vs-displacement curve.
Usage: echogap-aggregate <run_dir> <detections.json> <out_dir> [--title TEXT]

If <run_dir> has no manifest_*.json for a scene, its entries are derived from the sweep file names
({scene}_s{scan}_real.bin and {scene}_s{scan}_dx{dx}_dy{dy}_dz{dz}.bin)."""
import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from echogap.metrics import PROTOCOL, agree, cluster_bootstrap, lenient, scan_bootstrap, select

_NAME = re.compile(r"(?P<scene>\d+)_s(?P<scan>\d+)_(?:(?P<real>real)|dx(?P<dx>-?[\d.]+)_dy(?P<dy>-?[\d.]+)_dz(?P<dz>-?[\d.]+))\.bin$")


def manifest_from_names(paths):
    out = []
    for p in paths:
        m = _NAME.search(Path(p).name)
        if not m:
            continue
        e = dict(scene=m["scene"], scan=int(m["scan"]), bin=p)
        if m["real"]:
            e.update(kind="real", offset=[0.0, 0.0, 0.0])
        else:
            e.update(kind="render", offset=[float(m["dx"]), float(m["dy"]), float(m["dz"])])
        out.append(e)
    return out


def load_manifest(run_dir, dets):
    manifest = []
    for m in sorted(glob.glob(str(Path(run_dir) / "manifest_*.json"))):
        manifest += json.load(open(m))
    have = {e["bin"] for e in manifest}
    # Detections whose sweep is in no manifest: derive the entry from the file name.
    manifest += [e for e in manifest_from_names(list(dets)) if e["bin"] not in have]
    return manifest


def score_rows(manifest, dets):
    real_by = {(m["scene"], m["scan"]): m["bin"] for m in manifest if m["kind"] == "real"}
    thr_hi, thr_lo = max(PROTOCOL["score_thresholds"]), PROTOCOL["lenient_threshold"]
    rows, lenient_rows = [], []
    for m in manifest:
        if m["kind"] != "render":
            continue
        rb = real_by.get((m["scene"], m["scan"]))
        if rb not in dets or m["bin"] not in dets:
            continue
        key = dict(scene=m["scene"], scan=m["scan"], offset=tuple(float(v) for v in m["offset"]))
        for thr in PROTOCOL["score_thresholds"]:
            for mode in PROTOCOL["modes"]:
                r = agree(select(dets[rb], thr, mode), select(dets[m["bin"]], thr, mode))
                rows.append(dict(**key, thr=thr, mode=mode, **r))
        for mode in PROTOCOL["modes"]:
            lenient_rows.append(dict(**key, thr=thr_hi, thr_lo=thr_lo, mode=mode,
                                     **lenient(dets[rb], dets[m["bin"]], mode, thr_hi, thr_lo)))
    return rows, lenient_rows


def summarize(rows):
    summary = {}
    for thr in PROTOCOL["score_thresholds"]:
        for mode in PROTOCOL["modes"]:
            for off in sorted({r["offset"] for r in rows}):
                sel = [r for r in rows if r["thr"] == thr and r["mode"] == mode and r["offset"] == off]
                f1 = [r["f1"] for r in sel]
                scene = [r["scene"] for r in sel]
                mean, lo, hi = cluster_bootstrap(f1, scene)
                _, slo, shi = scan_bootstrap(f1)
                n_real, n_rend, tp = (sum(r[k] for r in sel) for k in ("n_real", "n_render", "matched"))
                summary[f"thr{thr}_{mode}_{off}"] = dict(
                    offset=off, thr=thr, mode=mode, n_scans=len(sel), n_scenes=len(set(scene)),
                    n_excluded=int(np.sum(~np.isfinite(np.asarray(f1, float)))),
                    f1=mean, f1_lo=lo, f1_hi=hi, f1_scan_lo=slo, f1_scan_hi=shi,
                    recall=float(np.nanmean([r["recall"] for r in sel])),
                    precision=float(np.nanmean([r["precision"] for r in sel])),
                    recall_pooled=tp / n_real if n_real else float("nan"),
                    precision_pooled=tp / n_rend if n_rend else float("nan"),
                    f1_pooled=(2 * tp / (n_real + n_rend)) if (n_real + n_rend) else float("nan"))
    return summary


def summarize_lenient(lrows, summary):
    out = {}
    for mode in PROTOCOL["modes"]:
        for off in sorted({r["offset"] for r in lrows}):
            sel = [r for r in lrows if r["mode"] == mode and r["offset"] == off]
            n_real = sum(r["n_real"] for r in sel)
            n_rend = sum(r["n_render"] for r in sel)
            ds = np.concatenate([np.asarray(r["dscore"], float) for r in sel])
            strict = summary[f"thr{sel[0]['thr']}_{mode}_{off}"]
            rec_l = sum(r["matched_rec"] for r in sel) / n_real if n_real else float("nan")
            rs = strict["recall_pooled"]
            out[f"{mode}_{off}"] = dict(
                offset=off, mode=mode, thr=sel[0]["thr"], thr_lo=sel[0]["thr_lo"],
                recall_strict=rs, recall_lenient=rec_l,
                recovered=(rec_l - rs) / (1 - rs) if rs < 1 else float("nan"),
                precision_strict=strict["precision_pooled"],
                precision_lenient=sum(r["matched_prec"] for r in sel) / n_rend if n_rend else float("nan"),
                median_dscore=float(np.median(ds)) if len(ds) else float("nan"),
                frac_pairs_render_lower=float(np.mean(ds < 0)) if len(ds) else float("nan"))
    return out


def write_markdown(summary, lsum, out, title):
    L = [f"# {title}", "", f"Protocol v{PROTOCOL['version']}: match radius {PROTOCOL['match_radius_m']} m (gated before "
         f"assignment). 95% CIs: bootstrap over **scenes** ({PROTOCOL['n_boot']} resamples, seed {PROTOCOL['boot_seed']}); "
         "the scan-level CI (v0.2 method) is shown for comparison. Mean F1 is the mean of per-scan F1; pooled F1 sums "
         "matches and detections over all scans.", "",
         "| offset (m) | thr | match | scans (excl.) | scenes | mean F1 [scene CI] | scan CI | pooled F1 | recall | precision |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary.values():
        L.append(f"| {s['offset']} | {s['thr']} | {s['mode']} | {s['n_scans']} ({s['n_excluded']}) | {s['n_scenes']} | "
                 f"{s['f1']:.3f} [{s['f1_lo']:.3f}, {s['f1_hi']:.3f}] | [{s['f1_scan_lo']:.3f}, {s['f1_scan_hi']:.3f}] | "
                 f"{s['f1_pooled']:.3f} | {s['recall']:.3f} | {s['precision']:.3f} |")
    if lsum:
        any_l = next(iter(lsum.values()))
        L += ["", f"## Confidence-drop check (strict: both sides >= {any_l['thr']}; lenient: other side >= {any_l['thr_lo']})", "",
              "Pooled over scans. 'Recovered' = share of strict misses that the render still detects at the lower score.", "",
              "| offset (m) | match | recall strict | recall lenient | recovered | precision strict | precision lenient | median score change (render - real) | matched pairs with lower render score |",
              "|---|---|---|---|---|---|---|---|---|"]
        for l in lsum.values():
            L.append(f"| {l['offset']} | {l['mode']} | {l['recall_strict']:.3f} | {l['recall_lenient']:.3f} | {l['recovered']:.0%} | "
                     f"{l['precision_strict']:.3f} | {l['precision_lenient']:.3f} | {l['median_dscore']:+.3f} | "
                     f"{l['frac_pairs_render_lower']:.0%} |")
    md = "\n".join(L) + "\n"
    open(out / "summary.md", "w").write(md)
    return md


def plot(summary, out, title):
    fig, ax = plt.subplots(figsize=(7, 5))
    offs = sorted({s["offset"] for s in summary.values()})
    axis = 0 if any(o[0] for o in offs) else 1
    for thr in PROTOCOL["score_thresholds"]:
        for mode in PROTOCOL["modes"]:
            pts = [(o[axis], summary[f"thr{thr}_{mode}_{o}"]) for o in offs if o[1-axis] == 0 and o[2] == 0]
            if not pts:
                continue
            xs, ys = [p[0] for p in pts], [p[1]["f1"] for p in pts]
            lo, hi = [p[1]["f1_lo"] for p in pts], [p[1]["f1_hi"] for p in pts]
            ax.errorbar(xs, ys, yerr=[np.subtract(ys, lo), np.subtract(hi, ys)], marker="o", capsize=3, label=f"thr {thr}, {mode}")
    ax.set_xlabel("Lidar x offset (m, positive left)" if axis == 0 else "Lidar y offset (m, positive backward)")
    ax.set_ylabel("detection agreement F1 (real vs rendered)")
    ax.set_title(title + "\n95% CI: scene-level bootstrap", fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "agreement_vs_displacement.png", dpi=120)
    plt.close(fig)


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("detections")
    ap.add_argument("out_dir")
    ap.add_argument("--title", default="EchoGap: real-vs-rendered detection agreement vs sensor displacement")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dets = json.load(open(a.detections))
    rows, lrows = score_rows(load_manifest(a.run_dir, dets), dets)
    if not rows:
        raise SystemExit("no (real, render) pairs found: check the manifests and detection keys")
    summary = summarize(rows)
    lsum = summarize_lenient(lrows, summary)
    json.dump(jsonable(rows), open(out / "agreement_rows.json", "w"), indent=1)
    json.dump(jsonable(dict(protocol=PROTOCOL, summary=summary, confidence_check=lsum)), open(out / "summary.json", "w"), indent=1)
    print(write_markdown(summary, lsum, out, a.title))
    plot(summary, out, a.title)
    print("AGGREGATE_OK")


if __name__ == "__main__":
    main()
