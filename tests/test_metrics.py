"""Unit tests for the EchoGap scorer. Run: python -m pytest tests"""
import json

import numpy as np
import pytest

from echogap.aggregate import manifest_from_names, score_rows, summarize, summarize_lenient
from echogap.compare import paired
from echogap.metrics import agree, cluster_bootstrap, lenient, match, prf, scan_bootstrap, select


def boxes(xy, labels=None):
    xy = np.asarray(xy, float).reshape(-1, 2)
    b = np.zeros((len(xy), 9))
    b[:, :2] = xy
    return b, np.zeros(len(xy), int) if labels is None else np.asarray(labels, int)


def entry(xy, scores, labels=None):
    b, l = boxes(xy, labels)
    return dict(boxes=b.tolist(), scores=list(scores), labels=l.tolist())


# --- empty sides (the v0.2 NaN bug) -------------------------------------------------------------

def test_render_empty_real_not_is_f1_zero():
    r = agree(boxes([[0, 0], [5, 0], [9, 0]]), boxes(np.zeros((0, 2))))
    assert r["recall"] == 0 and np.isnan(r["precision"]) and r["f1"] == 0.0


def test_real_empty_render_not_is_f1_zero():
    r = agree(boxes(np.zeros((0, 2))), boxes([[0, 0], [5, 0]]))
    assert r["precision"] == 0 and np.isnan(r["recall"]) and r["f1"] == 0.0


def test_both_empty_is_nan_and_excluded():
    assert np.isnan(prf(0, 0, 0)[2])
    rows = [dict(scene="a", scan=0, offset=(0.0, 0.0, 0.0), thr=0.5, mode="any", n_real=0, n_render=0, matched=0,
                 recall=np.nan, precision=np.nan, f1=np.nan),
            dict(scene="a", scan=1, offset=(0.0, 0.0, 0.0), thr=0.5, mode="any", n_real=2, n_render=2, matched=1,
                 recall=0.5, precision=0.5, f1=0.5)]
    s = summarize([dict(r, thr=t, mode=m) for r in rows for t in (0.3, 0.5) for m in ("class", "any")])
    k = "thr0.5_any_(0.0, 0.0, 0.0)"
    assert s[k]["n_scans"] == 2 and s[k]["n_excluded"] == 1 and s[k]["f1"] == pytest.approx(0.5)


def test_perfect_and_disjoint():
    assert agree(boxes([[0, 0], [10, 0]]), boxes([[0.5, 0], [10, 0.5]]))["f1"] == 1.0
    assert agree(boxes([[0, 0]]), boxes([[50, 0]]))["f1"] == 0.0


# --- gating before assignment -------------------------------------------------------------------

def test_gate_keeps_the_valid_close_match():
    # Ungated Hungarian prefers r1-o2 + r2-o1 (2.5 + 2.5 = 5.0, both > 2 m, so 0 matches)
    # over r1-o1 + r2-o2 (0.5 + 5.5 = 6.0, one valid match). Gating must give 1 match.
    ref = boxes([[0, 0], [3, 0]])
    oth = boxes([[0.5, 0], [-2.5, 0]])
    assert len(match(ref, oth, 2.0)) == 1


def test_gate_never_has_fewer_matches_than_ungated():
    # With pairs > radius priced at _BIG, the assignment maximizes the number of valid pairs first,
    # so it can never find fewer than the v0.2 (ungated) matching. This makes old F1 values a lower
    # bound for gated F1 on the same detections (used for the noise floor, whose detections are lost).
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(0)
    for _ in range(500):
        r = rng.uniform(-6, 6, (rng.integers(0, 8), 2))
        o = rng.uniform(-6, 6, (rng.integers(0, 8), 2))
        ungated = 0
        if len(r) and len(o):
            d = np.linalg.norm(r[:, None] - o[None], axis=-1)
            i, j = linear_sum_assignment(d)
            ungated = int((d[i, j] <= 2.0).sum())
        assert len(match(boxes(r), boxes(o), 2.0)) >= ungated


def test_classes_match_separately():
    ref = boxes([[0, 0], [10, 0]], labels=[0, 1])
    oth = boxes([[0, 0], [10, 0]], labels=[1, 0])
    assert agree(ref, oth)["matched"] == 0
    r_any = select(entry([[0, 0], [10, 0]], [0.9, 0.9], [0, 1]), 0.5, "any")
    o_any = select(entry([[0, 0], [10, 0]], [0.9, 0.9], [1, 0]), 0.5, "any")
    assert agree(r_any, o_any)["matched"] == 2


# --- confidence-drop check ----------------------------------------------------------------------

def test_lenient_recovers_a_low_score_render_detection():
    real = entry([[0, 0], [10, 0]], [0.8, 0.7])
    rend = entry([[0.2, 0], [10.1, 0]], [0.6, 0.4])  # second object only at 0.4
    strict = agree(select(real, 0.5, "any"), select(rend, 0.5, "any"))
    assert strict["recall"] == 0.5
    l = lenient(real, rend, "any", 0.5, 0.3)
    assert l["matched_rec"] == 2 and sorted(l["dscore"]) == pytest.approx([-0.3, -0.2])


# --- bootstraps ---------------------------------------------------------------------------------

def test_scan_bootstrap_matches_v02_implementation():
    x = np.random.default_rng(1).random(37)
    rng = np.random.default_rng(0)
    means = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    old = (x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5))
    assert scan_bootstrap(x) == pytest.approx(old)


def test_cluster_ci_is_wider_when_scans_cluster_by_scene():
    rng = np.random.default_rng(0)
    scene_level = rng.normal(0.6, 0.1, 10)
    v = np.concatenate([s + rng.normal(0, 0.01, 10) for s in scene_level])
    g = np.repeat(np.arange(10), 10)
    _, slo, shi = scan_bootstrap(v)
    _, clo, chi = cluster_bootstrap(v, g)
    assert (chi - clo) > 2 * (shi - slo)


def test_cluster_bootstrap_ignores_nan_and_keeps_point_estimate():
    m, lo, hi = cluster_bootstrap([0.2, np.nan, 0.4, 0.6], ["a", "a", "b", "b"])
    assert m == pytest.approx(0.4) and lo <= m <= hi


# --- end to end on synthetic detections ---------------------------------------------------------

def _synthetic(n_scenes=3, n_scans=4):
    dets, rng = {}, np.random.default_rng(0)
    for s in range(n_scenes):
        for k in range(n_scans):
            xy = rng.uniform(-40, 40, (8, 2))
            dets[f"/x/{s:03d}_s{k:02d}_real.bin"] = entry(xy, [0.9] * 8)
            for dy in (0, 3):
                keep = 6 if dy == 0 else 5
                dets[f"/x/{s:03d}_s{k:02d}_dx0_dy{dy}_dz0.bin"] = entry(xy[:keep] + 0.1, [0.9] * keep)
    return dets


def test_manifest_from_names_and_end_to_end():
    dets = _synthetic()
    man = manifest_from_names(list(dets))
    assert sum(e["kind"] == "real" for e in man) == 12 and sum(e["kind"] == "render" for e in man) == 24
    rows, lrows = score_rows(man, dets)
    s = summarize(rows)
    k0, k3 = "thr0.5_any_(0.0, 0.0, 0.0)", "thr0.5_any_(0.0, 3.0, 0.0)"
    assert s[k0]["f1"] == pytest.approx(2 * 6 / 14) and s[k3]["f1"] == pytest.approx(2 * 5 / 13)
    assert s[k0]["n_scenes"] == 3 and s[k0]["n_excluded"] == 0
    l = summarize_lenient(lrows, s)
    assert l["any_(0.0, 0.0, 0.0)"]["recall_strict"] == pytest.approx(6 / 8)


def test_paired_identical_is_zero_and_detects_a_shift():
    dets = _synthetic()
    rows, _ = score_rows(manifest_from_names(list(dets)), dets)
    rows = json.loads(json.dumps(rows))  # as read back from agreement_rows.json
    res, n_unpaired = paired(rows, rows)
    assert n_unpaired == 0 and all(r["diff"] == 0 for r in res.values())
    worse = [dict(r, matched=max(0, r["matched"] - 1)) for r in rows]
    res, _ = paired(rows, worse)
    r = res["thr0.5_any_(0.0, 0.0, 0.0)"]
    assert r["diff"] > 0 and r["scenes_a_better"] == 3


def test_within_compares_each_pose_with_true_pose():
    from echogap.compare import within
    dets = _synthetic()
    rows, _ = score_rows(manifest_from_names(list(dets)), dets)
    res, n_unpaired = within(json.loads(json.dumps(rows)))
    assert n_unpaired == 0
    r = res["thr0.5_any_(0.0, 3.0, 0.0)"]
    assert r["diff"] == pytest.approx(2 * 5 / 13 - 2 * 6 / 14) and r["scenes_a_better"] == 0
