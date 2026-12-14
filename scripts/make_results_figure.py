"""Main-result figure for the README (static PNG, light background).
Usage: python scripts/make_results_figure.py <recall_gap_pooled.json> <agreement summary.json> <out.png> [--geom-ref 0.906]

a: ground-truth recall per sensor pose. Real sweep = reference line (the same real sweep for every pose);
   re-simulated = dots. Error bars are the 95% CI of the PAIRED pooled difference (re-simulated - real),
   resampling whole scenes, drawn around the re-simulated value. Independent CIs on the two absolute
   values overlap because scenes differ a lot; the paired gap is what the test is about.
b: detection agreement F1 (re-simulated vs real detections) per pose, scene-level 95% CI, with the
   geometry-only reference (real sweep + SplatAD's measured range noise + ray drop, scored against the
   untouched sweep; a lower bound under the gated scorer).
Poses: the car drives along -y of the lidar frame, so the y offsets move the sensor BACK along the
driving direction (behind the recorded position), not sideways. +z is up."""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REF = "#6b6b6b"      # real sweep: reference, neutral ink
SERIES = "#257de0"   # re-simulated (SplatAD)
POSES = [((0.0, 0.0, 0.0), "Recorded"), ((0.0, 1.0, 0.0), "+1 m"), ((0.0, 2.0, 0.0), "+2 m"),
         ((0.0, 3.0, 0.0), "+3 m"), ((0.0, 0.0, 1.0), "+1 m")]
X = [0, 1, 2, 3, 4.7]  # gap before the vertical move


def style(ax, ylabel):
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="y", length=0, colors=INK2, labelsize=9)
    ax.tick_params(axis="x", length=0, colors=INK, labelsize=9.5, pad=6)
    ax.set_xticks(X, [p[1] for p in POSES])
    ax.set_xlim(-0.6, 5.3)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    # group labels under the ticks
    ax.text(1.5, -0.14, "Moved Back Along The Path", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK2)
    ax.text(4.7, -0.14, "Moved Up", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK2)
    ax.axvline(3.85, color=GRID, lw=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"), ap.add_argument("agreement"), ap.add_argument("out")
    ap.add_argument("--geom-ref", type=float, default=0.906)
    a = ap.parse_args()
    gt = json.load(open(a.gt))["poses"]
    ag = json.load(open(a.agreement))["summary"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, (pa, pb) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=200)
    fig.patch.set_facecolor("white")

    # a: GT recall
    real = gt[str(POSES[0][0])]["real"]
    style(pa, "Ground-Truth Recall")
    pa.axhline(real, color=REF, lw=2)
    pa.text(5.3, real + 0.02, f"Real Sweep  {real:.2f}", ha="right", va="bottom", fontsize=9.5, color=INK)
    ys, lo, hi = [], [], []
    for (off, _), x in zip(POSES, X):
        e = gt[str(off)]
        d, (dlo, dhi) = e["gap"], e["gap_ci"]
        y = e["render"]
        ys.append(y); lo.append(y - (d - dlo)); hi.append(y + (dhi - d))
    pa.errorbar(X, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]], fmt="o", ms=7,
                color=SERIES, ecolor=SERIES, elinewidth=1.5, capsize=0, mec="white", mew=1, zorder=3)
    pa.text(X[0] - 0.35, lo[0] - 0.025, f"Re-Simulated  {ys[0]:.2f}", ha="left", va="top", fontsize=9.5, color=INK)
    pa.set_title("a   Labelled Objects Found By The Detector", loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)

    # b: agreement F1
    style(pb, "Detection Agreement F1")
    pb.axhline(a.geom_ref, color=REF, lw=1.2, ls=(0, (4, 3)))
    pb.text(5.3, a.geom_ref + 0.02, f"Geometry-Only Reference  ≥ {a.geom_ref:.2f}", ha="right", va="bottom", fontsize=9.5, color=INK)
    f, flo, fhi = [], [], []
    for off, _ in POSES:
        e = ag[f"thr0.5_any_{off}"]
        f.append(e["f1"]); flo.append(e["f1_lo"]); fhi.append(e["f1_hi"])
    pb.errorbar(X, f, yerr=[[v - l for v, l in zip(f, flo)], [h - v for v, h in zip(f, fhi)]], fmt="o", ms=7,
                color=SERIES, ecolor=SERIES, elinewidth=1.5, capsize=0, mec="white", mew=1, zorder=3)
    pb.text(X[0] - 0.35, flo[0] - 0.025, f"Re-Simulated  {f[0]:.2f}", ha="left", va="top", fontsize=9.5, color=INK)
    pb.set_title("b   Agreement With Detections On The Real Sweep", loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)

    fig.text(0.012, 0.015, "SplatAD, 10 PandaSet scenes, 100 held-out scans per pose, CenterPoint at score ≥ 0.5. "
             "Error bars: 95% CI, resampling scenes (a: of the paired difference to the real sweep).",
             fontsize=8, color=INK2, ha="left")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.2, wspace=0.22)
    fig.savefig(a.out, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
