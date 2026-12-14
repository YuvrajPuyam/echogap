"""EchoGap scoring primitives: detection agreement, its edge cases, and the bootstraps.

Conventions (frozen in PROTOCOL below; change the version if any of them changes):
- Matching: Hungarian on BEV center distance, per class (or class-agnostic). Pairs farther than
  the match radius are gated out *before* the assignment, so a valid close match is never traded
  for a lower total cost over pairs that would be rejected anyway.
- Empty sides: real has detections and the render has none -> recall 0, precision undefined, F1 0.
  Render has detections and real has none -> precision 0, recall undefined, F1 0. Both empty ->
  F1 undefined (NaN); such scans are excluded from F1 means and counted in the summary.
- Uncertainty: the scene is the resampling unit (scans of one scene share the map, actors and
  reconstruction). Scan-level CIs are kept only for comparison with v0.2 numbers.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

PROTOCOL = dict(version="0.3", match_radius_m=2.0, score_thresholds=(0.3, 0.5), lenient_threshold=0.3,
                modes=("class", "any"), n_boot=2000, boot_seed=0, resample_unit="scene")

_BIG = 1e6


def select(entry, thr, mode):
    """Boxes, labels and scores of one detection entry at score >= thr. mode 'any' merges classes."""
    b = np.asarray(entry["boxes"], float)
    if b.size == 0:
        b = np.zeros((0, 3))
    s = np.asarray(entry["scores"], float)
    l = np.asarray(entry["labels"], int)
    m = s >= thr
    if mode == "any":
        l = np.zeros_like(l)
    return b[m], l[m], s[m]


def match(ref, oth, radius):
    """Gated Hungarian matching. ref/oth = (boxes, labels[, scores]). Returns a list of (i_ref, i_oth, dist)."""
    rb, rl = ref[0], ref[1]
    ob, ol = oth[0], oth[1]
    pairs = []
    for cls in np.unique(np.concatenate([rl, ol])):
        ri_all, oi_all = np.flatnonzero(rl == cls), np.flatnonzero(ol == cls)
        if not len(ri_all) or not len(oi_all):
            continue
        d = np.linalg.norm(rb[ri_all, None, :2] - ob[None, oi_all, :2], axis=-1)
        cost = np.where(d <= radius, d, _BIG)
        ri, oi = linear_sum_assignment(cost)
        for a, b in zip(ri, oi):
            if d[a, b] <= radius:
                pairs.append((int(ri_all[a]), int(oi_all[b]), float(d[a, b])))
    return pairs


def prf(n_ref, n_oth, matched):
    """Precision, recall, F1 with the empty-side conventions in the module docstring."""
    rec = matched / n_ref if n_ref else np.nan
    prec = matched / n_oth if n_oth else np.nan
    if n_ref == 0 and n_oth == 0:
        f1 = np.nan
    elif n_ref == 0 or n_oth == 0 or matched == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def agree(ref, oth, radius=PROTOCOL["match_radius_m"]):
    """Agreement of `oth` (rendered) against `ref` (real). Both are (boxes, labels[, scores])."""
    tp = len(match(ref, oth, radius))
    prec, rec, f1 = prf(len(ref[0]), len(oth[0]), tp)
    return dict(n_real=len(ref[0]), n_render=len(oth[0]), matched=tp, recall=rec, precision=prec, f1=f1)


def lenient(real_entry, rend_entry, mode, thr, thr_lo, radius=PROTOCOL["match_radius_m"]):
    """Confidence-drop check. A real detection at >= thr that the render only finds at a lower
    score counts as a miss under the strict rule. Here the other side may be as low as thr_lo:
      recall_lenient    = real@thr matched by render@thr_lo, over real@thr
      precision_lenient = render@thr matched by real@thr_lo, over render@thr
    Also returns the score change (render - real) of the pairs matched for recall_lenient."""
    r_hi, r_lo = select(real_entry, thr, mode), select(real_entry, thr_lo, mode)
    o_hi, o_lo = select(rend_entry, thr, mode), select(rend_entry, thr_lo, mode)
    rec_pairs = match(r_hi, o_lo, radius)
    prec_pairs = match(o_hi, r_lo, radius)
    dscore = [float(o_lo[2][j] - r_hi[2][i]) for i, j, _ in rec_pairs]
    return dict(n_real=len(r_hi[0]), n_render=len(o_hi[0]), matched_rec=len(rec_pairs),
                matched_prec=len(prec_pairs), dscore=dscore)


def _clean(x):
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def scan_bootstrap(values, n=PROTOCOL["n_boot"], seed=PROTOCOL["boot_seed"]):
    """Mean and 95% CI, resampling scans as if independent. Kept bit-for-bit as in v0.2 so the old
    numbers reproduce; use cluster_bootstrap for reported CIs."""
    x = _clean(values)
    if not len(x):
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return (float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def cluster_bootstrap(values, groups, n=PROTOCOL["n_boot"], seed=PROTOCOL["boot_seed"]):
    """Mean over scans and 95% CI, resampling whole groups (scenes) with replacement.
    The point estimate is the plain mean over all valid scans, as before; only the CI changes."""
    v = np.asarray(values, float)
    g = np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if not len(v):
        return (np.nan, np.nan, np.nan)
    keys = np.unique(g)
    sums = np.array([v[g == k].sum() for k in keys])
    cnts = np.array([(g == k).sum() for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return (float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
