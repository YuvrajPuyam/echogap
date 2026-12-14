"""Tests for the ground-truth anchor (no PandaSet files needed)."""
import numpy as np
import pytest

from echogap.gt import eval_frames, points_in_boxes, score_scan


def test_eval_frames_match_neurad_linspace_split():
    ev = eval_frames()
    assert len(ev) == 40 and ev[:10].tolist() == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19] and ev[-2:].tolist() == [77, 78]


def test_points_in_rotated_box():
    yaw = np.pi / 4
    R = np.array([[[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]])
    ctr, dims = np.array([[10.0, 0, 0]]), np.array([[4.0, 1.0, 2.0]])  # long axis along the box x axis
    along = ctr[0] + 1.8 * R[0][:, 0]   # inside: 1.8 m along the long axis
    across = ctr[0] + 1.8 * R[0][:, 1]  # outside: 1.8 m along the short axis (half-width 0.5)
    assert points_in_boxes(np.stack([along, across]), ctr, dims, R).tolist() == [1]


def _gt(ctrs, rec_mask, pre_mask):
    return dict(ctr=np.asarray(ctrs, float), recall_set=np.asarray(rec_mask), precision_set=np.asarray(pre_mask))


def _det(xy, scores):
    b = np.zeros((len(xy), 9))
    if len(xy):
        b[:, :2] = xy
    return dict(boxes=b.tolist(), scores=list(scores), labels=[0] * len(xy))


def test_score_scan_recall_uses_visible_set_and_precision_uses_range():
    gt = _gt([[5, 0, 0], [20, 0, 0], [30, 0, 0]], [True, True, False], [True, True, True])
    det = _det([[5.5, 0], [30.2, 0], [70, 0]], [0.9, 0.9, 0.9])  # hits gt0, hits invisible gt2, one beyond range
    r = score_scan(det, gt, 0.5, 50.0)
    assert r["n_gt"] == 2 and r["recall"] == pytest.approx(0.5)
    assert r["n_det"] == 2 and r["precision"] == pytest.approx(1.0)


def test_diagnose_box_stats_and_position_error():
    from echogap.diagnose import box_stats, position_error
    R = np.eye(3)[None]
    ctr, dims = np.array([[0.0, 0, 0]]), np.array([[2.0, 2.0, 2.0]])
    pts = np.array([[0, 0, 0, 10], [0.5, 0, 0, 30], [5, 0, 0, 99]], float)
    n, inten = box_stats(pts, ctr, dims, R)
    assert n.tolist() == [2] and inten[0] == pytest.approx(20)
    real = np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0]], float)
    rend = real + [0.02, 0, 0, 0]
    assert position_error(real, rend, ctr, dims, R)[0] == pytest.approx([0.02, 0.02])
