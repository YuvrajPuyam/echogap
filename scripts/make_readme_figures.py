"""README figures for the Results, Detection Disparity and How It Works sections (static PNGs, light background).
Usage: python scripts/make_readme_figures.py <repo_root> <out_dir>

Every number is read from a result file in the repo; nothing is typed in. Sources:
  pose_effect.png      results/v0.3/run1_splatad/within.json            (v0.3 scorer)
  two_methods.png      results/v0.3/splatad_vs_neurad_v02matching/paired.json (v0.2 matching, both sides)
  noise_floor.png      results/run1/noise_floor.json (v0.2), run1_splatad/summary.json (v0.3), paired.json
  fidelity.png         results/run1/extras.json rank_correlation        (v0.2 per-scene F1)
  confidence.png       results/v0.3/run1_splatad/summary.json confidence_check (v0.3)
  range.png            results/run1/extras.json per_range                (v0.2)
  disparity_range.png  results/v0.3/diagnosis_028/diagnosis.md          (scene 028)
  poses.png            drawing of the sensor poses (benchmark: jobs config OFFSETS; fine-tuning: FT_OFFSETS)
Agreement figures use score >= 0.5, class-agnostic matching, 2 m, as the main result.
Poses: the car drives along -y of the lidar frame, so +y offsets move the sensor BACK along the path; +x is
to the left of the driving direction; +z is up."""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bdbdbd"
BLUE, ORANGE, AQUA, REF = "#257de0", "#f47230", "#00b894", "#8a8a8a"
LIGHT_BLUE = "#84b9f3"
MOVED = [("(0.0, 1.0, 0.0)", "1 m\nBack"), ("(0.0, 2.0, 0.0)", "2 m\nBack"),
         ("(0.0, 3.0, 0.0)", "3 m\nBack"), ("(0.0, 0.0, 1.0)", "1 m\nUp")]
ALL = [("(0.0, 0.0, 0.0)", "Recorded\n")] + MOVED


def base(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    if grid_axis:
        getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=11, color=INK, fontweight="bold", pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / name)


def pose_effect(root, out):
    r = json.load(open(root / "results/v0.3/run1_splatad/within.json"))["results"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    base(ax)
    for i, (k, lab) in enumerate(MOVED):
        c = r[f"thr0.5_any_{k}"]
        per = list(c["per_scene_diff"].values())
        x = i + (0.5 if i == 3 else 0)
        ax.scatter([x - 0.18] * len(per), per, s=12, color=REF, alpha=0.7, lw=0, zorder=2)
        ax.errorbar(x + 0.05, c["diff"], yerr=[[c["diff"] - c["diff_lo"]], [c["diff_hi"] - c["diff"]]],
                    fmt="o", ms=7, color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0, zorder=3)
        worse = sum(d < 0 for d in per)
        ax.text(x + 0.17, c["diff"], f"{c['diff']:+.3f}\nworse in {worse}/10", va="center", fontsize=8, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks([0, 1, 2, 3.5], [m[1] for m in MOVED], fontsize=9.5, color=INK)
    ax.set_xlim(-0.5, 4.2)
    ax.set_ylabel("Change In Agreement F1\nVs Recorded Pose", fontsize=9.5, color=INK)
    title(ax, "Pose Effect, Paired By Scan", "Blue: mean with 95% scene CI. Grey: one dot per scene. SplatAD, v0.3 scorer.")
    save(fig, out, "pose_effect.png")


def two_methods(root, out):
    r = json.load(open(root / "results/v0.3/splatad_vs_neurad_v02matching/paired.json"))["results"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=200, gridspec_kw={"wspace": 0.35})
    xs = [0, 1, 2, 3, 4.5]
    for ax in (a, b):
        base(ax)
        ax.set_xticks(xs, [p[1] for p in ALL], fontsize=8.5, color=INK)
    sa = [r[f"thr0.5_any_{k}"]["f1_a"] for k, _ in ALL]
    nr = [r[f"thr0.5_any_{k}"]["f1_b"] for k, _ in ALL]
    for vals, col, name in ((sa, BLUE, "SplatAD"), (nr, ORANGE, "NeuRAD")):
        a.plot(xs[:4], vals[:4], color=col, lw=2, marker="o", ms=6)
        a.plot([xs[4]], [vals[4]], color=col, marker="o", ms=6)
        a.text(xs[3], vals[3] + 0.05, name, color=INK, fontsize=9, ha="center")
    a.set_ylim(0, 1)
    a.set_xlim(-0.4, 5.6)
    a.set_ylabel("Agreement F1", fontsize=9.5, color=INK)
    title(a, "a  Agreement F1 By Pose")
    for x, (k, _) in zip(xs, ALL):
        c = r[f"thr0.5_any_{k}"]
        per = list(c["per_scene_diff"].values())
        b.scatter([x - 0.18] * len(per), per, s=12, color=REF, alpha=0.7, lw=0, zorder=2)
        b.errorbar(x + 0.05, c["diff"], yerr=[[c["diff"] - c["diff_lo"]], [c["diff_hi"] - c["diff"]]],
                   fmt="o", ms=7, color=BLUE, elinewidth=2, capsize=0, zorder=3)
        b.text(x + 0.17, c["diff"] + 0.012, f"{c['scenes_a_better']}/10", fontsize=8, color=INK)
    b.axhline(0, color=INK2, lw=1)
    b.set_xlim(-0.5, 5.4)
    b.set_ylabel("SplatAD Minus NeuRAD (F1)", fontsize=9.5, color=INK)
    title(b, "b  Paired Difference", "Mean, 95% scene CI, scenes where SplatAD is better.")
    fig.text(0.01, -0.04, "Both methods scored with v0.2 matching (no 2 m gate before assignment), so the comparison is like for like.",
             fontsize=8, color=INK2)
    save(fig, out, "two_methods.png")


def noise_floor(root, out):
    nf = json.load(open(root / "results/run1/noise_floor.json"))
    sm = json.load(open(root / "results/v0.3/run1_splatad/summary.json"))["summary"]["thr0.5_any_(0.0, 0.0, 0.0)"]
    pr = json.load(open(root / "results/v0.3/splatad_vs_neurad_v02matching/paired.json"))["results"]["thr0.5_any_(0.0, 0.0, 0.0)"]
    rows = [("Real Sweep + 1.2 cm Range Noise", nf["floorA_noise1.2cm|thr0.5|any"]["mean_f1"], nf["floorA_noise1.2cm|thr0.5|any"]["ci"], REF),
            ("Real Sweep + Noise + 6.5% Point Drop", nf["floorB_noise+6.5pct_drop|thr0.5|any"]["mean_f1"], nf["floorB_noise+6.5pct_drop|thr0.5|any"]["ci"], REF),
            ("SplatAD, Recorded Pose", sm["f1"], [sm["f1_lo"], sm["f1_hi"]], BLUE),
            ("NeuRAD, Recorded Pose (v0.2 Matching)", pr["f1_b"], None, ORANGE)]
    fig, ax = plt.subplots(figsize=(7.6, 2.9), dpi=200)
    base(ax, "x")
    for i, (lab, v, ci, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.55, color=col, zorder=2)
        if ci:
            ax.plot(ci, [y, y], color=INK, lw=1.2, zorder=3)
        ax.text((ci[1] if ci else v) + 0.02, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=9, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Agreement F1 Vs Detections On The Untouched Real Sweep", fontsize=9, color=INK)
    gap = rows[1][1] - rows[2][1]
    ax.annotate("", xy=(rows[2][1], 1.58), xytext=(rows[1][1], 1.58),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    ax.text((rows[1][1] + rows[2][1]) / 2, 1.5, f"{gap:.2f} Not Explained By Geometry", ha="center", va="top", fontsize=8.5, color=INK2)
    title(ax, "Geometry-Only Reference", "Grey: the real sweep with SplatAD's measured range error and point loss. Floor runs use the v0.2 scorer (a lower bound under v0.3).")
    save(fig, out, "noise_floor.png")


def fidelity(root, out):
    rc = json.load(open(root / "results/run1/extras.json"))["rank_correlation"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    base(ax, None)
    ax.grid(True, color=GRID, lw=0.8)
    xs = [s["median_range_err_cm"] for s in rc["per_scene"]]
    ys = [s["f1_true_pose"] for s in rc["per_scene"]]
    ax.scatter(xs, ys, s=46, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    nudge = {"016": (0.05, 0.012), "123": (0.05, -0.028), "063": (-0.05, 0), "084": (-0.05, 0)}
    for s, x, y in zip(rc["per_scene"], xs, ys):
        dx, dy = nudge.get(s["scene"], (0.05, 0))
        ax.text(x + dx, y + dy, s["scene"], fontsize=8, color=INK2, va="center", ha="right" if dx < 0 else "left")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0.3, 0.85)
    ax.set_xlabel("Median Range Error Of The Re-Simulated Sweep (cm)", fontsize=9.5, color=INK)
    ax.set_ylabel("Agreement F1, Recorded Pose", fontsize=9.5, color=INK)
    ax.text(0.98, 0.95, f"Spearman ρ = {rc['spearman_rangeerr_vs_f1']:.2f}, p = {rc['p']:.3f}\n"
            f"Kendall τ = {rc['kendall']:.2f}, n = {rc['n_scenes']} scenes",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
    title(ax, "Rendering Fidelity Vs Agreement, Per Scene", "SplatAD, v0.2 scorer.")
    save(fig, out, "fidelity.png")


def confidence(root, out):
    cc = json.load(open(root / "results/v0.3/run1_splatad/summary.json"))["confidence_check"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=200, gridspec_kw={"wspace": 0.3})
    xs = [0, 1, 2, 3, 4.5]
    for ax in (a, b):
        base(ax)
        ax.set_xticks(xs, [p[1] for p in ALL], fontsize=8.5, color=INK)
        ax.set_xlim(-0.5, 5.2)
    lower = [cc[f"any_{k}"]["frac_pairs_render_lower"] for k, _ in ALL]
    a.scatter(xs, lower, s=46, color=BLUE, zorder=3)
    for x, v, (k, _) in zip(xs, lower, ALL):
        a.text(x, v + 0.04, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    a.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    a.text(5.15, 0.52, "No Systematic Shift", ha="right", fontsize=8, color=INK2)
    a.set_ylim(0, 1)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.set_ylabel("Matched Pairs With A Lower\nRe-Simulated Score", fontsize=9.5, color=INK)
    title(a, "a  Scores Drop On Matched Objects")
    strict = [cc[f"any_{k}"]["recall_strict"] for k, _ in ALL]
    len_ = [cc[f"any_{k}"]["recall_lenient"] for k, _ in ALL]
    for x, s_, l_ in zip(xs, strict, len_):
        b.plot([x, x], [s_, l_], color=GRID, lw=3, zorder=1)
    b.scatter(xs, strict, s=46, color=BLUE, zorder=3)
    b.scatter(xs, len_, s=46, color=ORANGE, zorder=3)
    b.text(xs[-1] + 0.2, strict[-1], "Both ≥ 0.5", fontsize=8.5, color=INK, va="center")
    b.text(xs[-1] + 0.2, len_[-1], "Re-Simulated ≥ 0.3", fontsize=8.5, color=INK, va="center")
    b.set_xlim(-0.5, 6.2)
    b.set_ylim(0, 1)
    b.set_ylabel("Recall Of Real-Sweep Detections", fontsize=9.5, color=INK)
    title(b, "b  Lowering The Threshold Recovers Some Misses")
    fig.text(0.01, -0.04, "Real-sweep detections at score ≥ 0.5 are the reference. SplatAD, class-agnostic, v0.3 scorer.", fontsize=8, color=INK2)
    save(fig, out, "confidence.png")


def by_range(root, out):
    pr = json.load(open(root / "results/run1/extras.json"))["per_range"]
    bins = [[0, 20], [20, 40], [40, 80]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    base(ax)
    xs = [0, 1, 2]
    ends = []
    for off, lab, col in (([0.0, 0.0, 0.0], "Recorded", BLUE), ([0.0, 3.0, 0.0], "3 m Back", ORANGE),
                          ([0.0, 0.0, 1.0], "1 m Up", AQUA)):
        ys = [next(r["f1"] for r in pr if r["offset"] == off and r["range_m"] == b) for b in bins]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6)
        ends.append([ys[-1], f"{lab} {ys[-1]:.2f}"])
    ends.sort(key=lambda e: -e[0])
    for i in range(1, len(ends)):  # keep end labels at least 0.045 apart
        ends[i].append(min(ends[i][0], (ends[i - 1][2] if len(ends[i - 1]) > 2 else ends[i - 1][0]) - 0.045))
    for e in ends:
        ax.text(2.08, e[2] if len(e) > 2 else e[0], e[1], color=INK, fontsize=8.5, va="center")
    ax.set_xticks(xs, ["0 To 20 m", "20 To 40 m", "40 To 80 m"], fontsize=9, color=INK)
    ax.set_xlim(-0.2, 2.75)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Range Of The Real-Sweep Detection", fontsize=9.5, color=INK)
    ax.set_ylabel("Agreement F1", fontsize=9.5, color=INK)
    title(ax, "Agreement By Object Range", "SplatAD, v0.2 scorer.")
    save(fig, out, "range.png")


def disparity_range(root, out):
    md = (root / "results/v0.3/diagnosis_028/diagnosis.md").read_text(encoding="utf-8")
    sec = md.split("## Lost share by range")[1]
    rows = re.findall(r"\|\s*(\d+)-(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", sec)
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
    base(ax, "x")
    for i, (lo, hi, det, lost) in enumerate(rows):
        det, lost = int(det), int(lost)
        y = len(rows) - 1 - i
        ax.barh(y, det - lost, height=0.55, color=LIGHT_BLUE, zorder=2)
        ax.barh(y, lost, left=det - lost + 0, height=0.55, color=ORANGE, zorder=2)
        ax.text(det + 1.5, y, f"{lost}/{det} disparities ({lost / det:.0%})", va="center", fontsize=8.5, color=INK)
    ax.barh(-5, 0, color=LIGHT_BLUE, label="Matched")
    ax.barh(-5, 0, color=ORANGE, label="Disparity")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(range(len(rows))[::-1], [f"{lo} To {hi} m" for lo, hi, _, _ in rows], fontsize=9, color=INK)
    ax.set_xlim(0, 135)
    ax.set_xlabel("Labelled Objects Detected On The Real Sweep", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK)
    title(ax, "Disparities By Range", "Scene 028, recorded pose, score ≥ 0.5.")
    save(fig, out, "disparity_range.png")


def poses(root, out):
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=200)
    ax.set_aspect("equal")
    ax.axis("off")
    # page: up = driving direction (-y of the lidar frame), left = +x of the lidar frame
    ax.add_patch(Rectangle((-0.95, -2.6), 1.9, 4.6, facecolor="#f2f2f2", edgecolor=AXIS, lw=1, zorder=1))
    ax.add_patch(FancyArrowPatch((-3.6, -1.5), (-3.6, 1.8), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.4))
    ax.text(-3.85, 0.15, "Driving Direction", rotation=90, ha="center", va="center", fontsize=9, color=INK2)
    for d in (1, 2, 3):  # benchmark: +y = back along the path
        ax.scatter(0, -d, s=60, color=BLUE, zorder=3, edgecolor="white", lw=1.2)
        ax.text(0.25, -d, f"{d} m Back", fontsize=8.5, color=INK, va="center")
    for dx in (-2, -1, 1, 2):  # fine-tuning: +x = left, so page x = -dx keeps left on the left
        ax.scatter(-dx, 0, s=60, marker="D", color=ORANGE, zorder=3, edgecolor="white", lw=1.2)
        ax.text(-dx, 0.42, f"{abs(dx)} m {'Left' if dx > 0 else 'Right'}", fontsize=8, color=INK, ha="center")
    ax.scatter(0, 0, s=90, color=INK, zorder=4)
    ax.text(0, 1.7, "Car", ha="center", fontsize=9, color=INK2)
    ax.text(0.25, -0.38, "Recorded Pose\n(+ 1 m Up)", fontsize=8.5, color=INK, va="top")
    ax.set_xlim(-4.3, 3.6)
    ax.set_ylim(-3.6, 2.4)
    ax.scatter([], [], s=60, color=BLUE, label="Benchmark Poses: Moved Back Along The Path, And 1 m Up")
    ax.scatter([], [], s=60, marker="D", color=ORANGE, label="Fine-Tuning Renders: Moved Sideways")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, -0.08), labelcolor=INK)
    ax.set_title("Sensor Poses, Top View", loc="left", fontsize=11, color=INK, fontweight="bold")
    save(fig, out, "poses.png")


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for f in (pose_effect, two_methods, noise_floor, fidelity, confidence, by_range, disparity_range, poses):
        f(root, out)


if __name__ == "__main__":
    main()
