"""Plot calibrated control and actual sideways offsets from the same SplatAD run."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    data = json.loads((root / "summary.json").read_text())
    scores = data["agreement"]
    ink, muted, blue, orange = "#182437", "#526376", "#1262af", "#bd5216"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.25), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.067, right=.975, bottom=.25, top=.79, wspace=.32)
    for ax in (a, b):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=muted)
        ax.set_axisbelow(True)
    fig.text(.067, .91, "Detector agreement on 100 PandaSet scans", color=ink, fontsize=15, weight="bold")
    a.set_title("Recorded pose", loc="left", weight="bold", fontsize=11, color=ink, pad=10)
    a.set_xlim(0, 1)
    a.set_ylim(-.55, 2.55)
    a.grid(axis="x", color="#e3e9ef")
    a.set_yticks([])
    a.set_xlabel("Agreement F1", color=muted)
    for y, (key, label) in enumerate([("recorded", "SplatAD"), ("drop", "Real + noise + point loss"),
                                       ("noise", "Real + noise")]):
        v, lo, hi = scores[key]["mean_ci"]
        color = blue if key == "recorded" else "#43776d"
        a.barh(y, v, height=.55, color=color)
        a.text(.025, y, label, va="center", color="white", fontsize=9)
        a.plot([lo, hi], [y, y], color=ink, lw=2)
        a.text(hi+.018, y, f"{v:.3f}", va="center", color=ink, weight="bold", fontsize=9)
    b.set_title("Change from the recorded pose", loc="left", weight="bold", fontsize=11, color=ink, pad=10)
    b.grid(axis="y", color="#e3e9ef")
    b.axhline(0, lw=1, color=muted)
    for name, color, shift, marker in (("left", blue, -.045, "o"), ("right", orange, .045, "s")):
        x = np.arange(1, 4)
        v, lo, hi = np.array([scores[f"{name}_{i}m"]["delta_ci"] for i in x]).T
        b.errorbar(x+shift, v, yerr=[v-lo, hi-v], color=color, lw=1.8, marker=marker, capsize=3,
                   label=name.title(), markersize=6)
    b.set_xticks([1, 2, 3], ["1 m", "2 m", "3 m"])
    b.set_xlim(.65, 3.35)
    b.set_ylabel("Paired change in F1", color=muted)
    b.set_xlabel("Sideways displacement", color=muted)
    b.legend(loc="best", frameon=False, ncol=2, fontsize=9)
    fig.text(.067, .045, "SplatAD on H100   /   CenterPoint score ≥ 0.5   /   v0.3 matching   /   95% intervals resample 10 scenes", fontsize=9, color=muted)
    fig.savefig(root / "experiment.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
