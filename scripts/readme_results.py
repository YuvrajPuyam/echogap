"""Rebuild the four README figures from saved scores. Optionally verify the raw error distributions."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.make_readme_figures import BLUE, GRID, INK, INK2, ORANGE, REF, base, title


def read(path):
    return json.loads(path.read_text())


def compare(fixed, labels):
    # Resample scenes in pairs. Keep the three noise trials together within each scan.
    reference = {(r["scene"], r["scan"]): r for r in labels if not any(r["offset"])}
    groups = {}
    seen = set()
    for row in fixed["rows"]:
        key = row["scene"], row["scan"]
        clean = reference[key]
        if key in seen or (row["visible"], row["clean_tp"]) != (clean["n_gt"], clean["real_tp"]):
            raise ValueError(key)
        seen.add(key)
        if [t["seed"] for t in row["trials"]] != fixed["seeds"]:
            raise ValueError(key)
        noisy = np.mean([t["label_tp"] for t in row["trials"]])
        groups.setdefault(key[0], np.zeros(4))[:] += [row["visible"], row["clean_tp"], noisy, clean["render_tp"]]
    if seen != reference.keys() or len(seen) != 100 or len(groups) != 10:
        raise ValueError("Expected 100 paired scans from 10 scenes")
    counts = np.array([groups[s] for s in sorted(groups)])
    rule = fixed["protocol"]
    draws = np.random.default_rng(rule["boot_seed"]).integers(0, len(groups), (rule["n_boot"], len(groups)))
    n, clean, noise, render = counts[draws].sum(1).T
    total, a, b, c = counts.sum(0)
    def ci(values):
        return np.percentile(values, [2.5, 97.5]).tolist()
    return [ci(hits/n) for hits in (clean, noise, render)], dict(real=a/total, noise=b/total, splatad=c/total, loss_ratio=(a-b)/(a-c),
                noise_minus_splatad=(b-c)/total, noise_minus_splatad_ci95=ci((noise-render)/n),
                real_minus_splatad_ci95=ci((clean-render)/n), real_minus_noise_ci95=ci((clean-noise)/n))


def tails(source, scans):
    expected = {f"{r['scene']}_s{r['scan']:02d}": r for r in scans}
    p95 = {}
    with tarfile.open(source / "rays-backup.tgz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            if name.suffix != ".npz":
                continue
            if name.stem in p95:
                raise ValueError(name)
            with np.load(io.BytesIO(archive.extractfile(member).read())) as data:
                shared = data["returned"] & (data["drop_prob"] < .5)
                error = np.abs(data["pred_m"] - data["gt_m"])[shared]
                np.testing.assert_allclose(np.median(error), expected[name.stem]["shared_absolute_median_m"])
                p95[name.stem] = float(np.percentile(error, 95))
    checks = read(source / "checks.json")
    trials = {(f"{r['scene']}_s{r['scan']:02d}", r["seed"]) for r in checks}
    if p95.keys() != expected.keys() or len(checks) != 300 or trials != {(s, i) for s in expected for i in range(3)}:
        raise ValueError("Unexpected source scans")
    return dict(splatad_median_scan_p95_shared_m=np.median(list(p95.values())),
                noise_median_trial_p95_m=np.median([r["p95_abs_m"] for r in checks]))


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=180)
    fig.subplots_adjust(left=.075, right=.985, top=.81, bottom=.225, wspace=.27)
    for ax in axes:
        base(ax)
        ax.tick_params(axis="x", colors=INK, pad=7)
    return fig, axes


def finish(fig, folder, name, note):
    fig.text(.014, .031, note, color=INK2, fontsize=8.6)
    fig.savefig(folder / name, facecolor="white")
    plt.close(fig)


def estimate(ax, x, avg, low, high, label, scene_scores=None, color=BLUE):
    if scene_scores is not None:
        points = np.asarray(list(scene_scores))
        ax.scatter(np.full(len(points), x-.18), points, s=15, color=REF, alpha=.68, lw=0, zorder=2)
    ax.errorbar(x, avg, yerr=[[avg-low], [high-avg]], fmt="o", color=color, elinewidth=1.9,
                ms=7.5, mec="white", mew=.85, zorder=3)
    ax.annotate(label, (x, avg), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=9, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=.4))


def detection(root, recall, fixed, intervals):
    fig, (a, b) = panels()
    title(a, "a   Labelled Objects Found", "Recall against PandaSet labels at the recorded pose")
    title(b, "b   Agreement With Real Detections", "F1 against CenterPoint on the original scan")
    for ax, ylabel in [(a, "Recall"), (b, "Agreement F1")]:
        ax.set_xticks([0, 1, 2], ["Real", "Real + noise", "SplatAD"])
        ax.set_xlim(-.36, 2.61)
        ax.set_ylabel(ylabel, fontsize=10, color=INK)
    a.set_ylim(0, .70)
    a.set_yticks(np.arange(7) / 10, [f"{t}%" for t in range(0, 70, 10)])
    b.set_ylim(0, 1.10)
    b.set_yticks(np.arange(6) / 5)
    for x, key in enumerate(["real", "noise", "splatad"]):
        value = recall[key]
        color = INK2 if x == 0 else BLUE
        estimate(a, x, value, *intervals[x], f"{value:.1%}", color=color)
        if x == 0:
            b.plot(0, 1, "o", color=INK2, ms=6.5)
            b.annotate("1.000", (0, 1), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        else:
            score = fixed["agreement_f1"]["fixed" if x == 1 else "recorded"]
            estimate(b, x, score["mean"], *score["ci95"], f"{score['mean']:.3f}")
    target = 100 * fixed["calibration"]["target_m"]
    finish(fig, root, "recall.png",
           f"{fixed['scan_count']} scans in {fixed['scene_count']} scenes. Noise has {target:.2f} cm median absolute range error. Bars show 95% confidence intervals from resampling scenes.")


def earlier(root, file):
    rows = read(root.parent / "v0.3" / file)["results"].values()
    selected = {tuple(r["offset"]): r for r in rows if r["mode"] == "any" and r["thr"] == .5}
    if not all(r["n_pairs"] == 100 and r["n_scenes"] == 10 for r in selected.values()):
        raise ValueError(file)
    return selected


def displacement(root, scores):
    old = earlier(root, "run1_splatad/within.json")
    scans = read(root / "agreement_rows.json")
    scenes = sorted({r["scene"] for r in scans})
    fig, (a, b) = panels()
    baseline = scores["recorded"]["mean_ci"][0]
    reference = old[(0, 1, 0)]["f1_b"]
    title(a, "a   Sideways", f"Left and right averaged. Recorded F1 = {baseline:.3f}")
    title(b, "b   Backward and Upward", f"Earlier SplatAD models. Recorded F1 = {reference:.3f}")
    labels_a, labels_b = [], []
    for i in (1, 2, 3):
        row = scores[f"both_{i}m"]
        diffs = [np.mean([(r["f1"][f"left_{i}m"] + r["f1"][f"right_{i}m"])/2 - r["f1"]["recorded"]
                          for r in scans if r["scene"] == scene]) for scene in scenes]
        delta, low, high = row["delta_ci"]
        np.testing.assert_allclose(np.mean(diffs), delta)
        estimate(a, i-1, delta, low, high, f"{delta:+.3f}", diffs)
        labels_a.append(f"{i} m\nF1 {row['mean_ci'][0]:.3f}")
    for index, offset in enumerate([(0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 0, 1)]):
        row = old[offset]
        np.testing.assert_allclose(row["f1_b"], reference)
        estimate(b, index, row["diff"], row["diff_lo"], row["diff_hi"], f"{row['diff']:+.3f}",
                 row["per_scene_diff"].values())
        move = "1 m up" if index == 3 else f"{index+1} m back"
        labels_b.append(f"{move}\nF1 {row['f1_a']:.3f}")
    low = min(a.get_ylim()[0], b.get_ylim()[0])
    high = max(a.get_ylim()[1], b.get_ylim()[1])
    for ax, labels in [(a, labels_a), (b, labels_b)]:
        ax.set_ylim(low, high)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlim(-.48, len(labels)-.25)
        ax.set_xticks(range(len(labels)), labels)
    a.set_ylabel("Change in agreement F1", fontsize=10, color=INK)
    b.axvline(2.5, color=GRID, lw=.8)
    finish(fig, root, "displacement.png",
           "Each move is paired with its own recorded pose. Grey dots show individual scenes. Blue dots show means with 95% confidence intervals.")


def methods(root):
    pairs = earlier(root, "splatad_vs_neurad_v02matching/paired.json")
    rows = [pairs[k] for k in [(0, 0, 0), (0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 0, 1)]]
    fig, (a, b) = panels()
    title(a, "a   Agreement F1 by Pose", "Same detector and scans for both methods")
    title(b, "b   Paired Difference", "Number of scenes with higher SplatAD agreement")
    for ax in (a, b):
        ax.set_xticks(range(5), ["Recorded", "1 m\nback", "2 m\nback", "3 m\nback", "1 m\nup"])
        ax.axvline(3.5, color=GRID, lw=.8)
    for key, color, label, dy in [("f1_a", BLUE, "SplatAD", 12), ("f1_b", ORANGE, "NeuRAD", -16)]:
        vals = [r[key] for r in rows]
        a.plot(range(4), vals[:4], color=color, lw=2, marker="o", ms=6)
        a.plot(4, vals[4], "o", color=color, ms=6)
        a.annotate(label, (1, vals[1]), xytext=(0, dy), textcoords="offset points",
                   ha="center", va="center", color=INK, fontsize=9.5)
    a.set_xlim(-.55, 4.55)
    a.set_ylim(0, 1)
    a.set_ylabel("Agreement F1", fontsize=10, color=INK)
    b.set_xlim(-.5, 4.8)
    b.set_ylabel("SplatAD minus NeuRAD (F1)", fontsize=10, color=INK)
    b.axhline(0, color=INK2, lw=1)
    for index, r in enumerate(rows):
        estimate(b, index, r["diff"], r["diff_lo"], r["diff_hi"],
                 f"{r['scenes_a_better']}/{r['n_scenes']}", r["per_scene_diff"].values())
    finish(fig, root, "methods.png",
           "Both methods use v0.2 matching. Grey dots show individual scenes. Blue dots in panel b show means with 95% confidence intervals.")


def fidelity(root, summary):
    rank = summary["correlations"]["median_scan_shared_m"]
    fig, ax = plt.subplots(figsize=(8, 4.25), dpi=190)
    fig.subplots_adjust(left=.095, right=.965, top=.802, bottom=.155)
    base(ax)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    title(ax, "Rendering Fidelity vs Agreement by Scene", "SplatAD at the recorded pose, v0.3 matching")
    ax.set_xlim(4, 15.5)
    ax.set_ylim(.34, .845)
    ax.set_xlabel("Median absolute range error on shared returns (cm)", fontsize=10, color=INK, labelpad=7)
    ax.set_ylabel("Agreement F1", fontsize=10, color=INK)
    ax.text(.975, .955, f"Spearman ρ = {rank['rho']:.3f}\n{rank['n']} scenes",
            transform=ax.transAxes, color=INK, fontsize=9.5, ha="right", va="top")
    positions = {"016": (-9, 2), "123": (-9, -3), "053": (6, 12), "106": (-9, -5),
                 "001": (8, 3), "158": (8, 1), "011": (8, -8)}
    for scene, row in summary["per_scene"].items():
        x, y = 100 * row["median_scan_shared_m"], row["recorded_f1"]
        ax.plot(x, y, "o", color=BLUE, markeredgecolor="white", ms=7.5)
        dx, dy = positions.get(scene, (8, 0))
        ax.annotate(scene, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK2,
                    fontsize=9, va="center", ha="right" if dx < 0 else "left")
    fig.savefig(root / "range_agreement.png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, help="Raw ray archive and noise measurements")
    args = parser.parse_args()
    root = args.root
    fixed = read(root / "fixed_111mm.json")
    scans = read(root / "scan_metrics.json")["scans"]
    summary = read(root / "summary.json")
    recorded = read(root / "gt_summary.json")["recorded"]
    intervals, recall = compare(fixed, read(root / "gt_rows.json"))
    np.testing.assert_allclose([recall["real"], recall["noise"], recall["splatad"]],
                               [fixed["label_recall"]["clean"], fixed["label_recall"]["fixed"], recorded["render_recall"]])
    np.testing.assert_allclose(recall["real_minus_noise_ci95"], -np.array(fixed["label_recall"]["delta_ci95"])[::-1])
    np.testing.assert_allclose(recall["real_minus_splatad_ci95"], -np.array(recorded["pooled_gap_ci"])[::-1])
    result = dict(recall=recall, mean_scan_median_squared_m2=np.mean([s["model_median_squared_m2"] for s in scans]))
    if args.source:
        result.update(tails(args.source, scans))
        (root / "readme_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    detection(root, recall, fixed, intervals)
    displacement(root, summary["agreement"])
    methods(root)
    fidelity(root, summary)


if __name__ == "__main__":
    main()
