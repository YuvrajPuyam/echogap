import numpy as np

from echogap.ftap import average_precision, bev_iou, frame_ap_records, iou_matrix
from echogap.ftdata import CLASSES, TRAIN_MAP, boxes_mm, folds, in_box_mm, variant_samples
from echogap.gt import points_in_boxes


def test_bev_iou():
    a = np.array([0, 0, 0, 4, 2, 1.5, 0.0])
    assert bev_iou(a, a) == 1.0
    assert abs(bev_iou(a, a + [2, 0, 0, 0, 0, 0, 0]) - 1 / 3) < 1e-9
    assert abs(bev_iou(a, a + [0, 0, 0, 0, 0, 0, np.pi / 2]) - 1 / 3) < 1e-9
    assert bev_iou(a, a + [10, 0, 0, 0, 0, 0, 0]) == 0.0


def test_average_precision():
    assert average_precision([0.9, 0.8], [True, True], 2) == 1.0
    assert average_precision([0.9, 0.8], [True, False], 2) == 0.5
    assert np.isnan(average_precision([], [], 0))


def test_ignored_label_is_not_fp():
    det = np.array([[0, 0, 0, 4, 2, 1.5, 0.0]])
    s, tp, n = frame_ap_records(np.array([0.9]), iou_matrix(det, np.zeros((0, 7))), iou_matrix(det, det), 0.5)
    assert (s, tp, n) == ([], [], 0)


def test_box_conversion_upright():
    rng = np.random.default_rng(0)
    yaw = 0.7
    R = np.array([[[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]])
    ctr, dims = np.array([[3.0, -5.0, 0.5]]), np.array([[1.9, 4.5, 1.6]])   # PandaSet: width, length, height
    pts = rng.uniform(-6, 6, (20000, 3)) + [3, -5, 0.5]
    b = boxes_mm(ctr, dims, R)[0]
    assert abs(b[3] - 4.5) < 1e-9 and abs(b[4] - 1.9) < 1e-9                   # dx = length, dy = width
    assert abs(b[2] - (0.5 - 0.8)) < 1e-9                                        # bottom centre
    assert points_in_boxes(pts, ctr, dims, R)[0] == in_box_mm(pts, b).sum()


def test_folds_and_variants():
    fl = folds([f"s{i}" for i in range(10)], 5)
    assert all(len(f["test"]) == 2 and not set(f["test"]) & set(f["train"]) for f in fl)
    assert sorted(s for f in fl for s in f["test"]) == sorted(f"s{i}" for i in range(10))
    ent = {"real": [1], "dx0_dy0_dz0": [2], "dx1_dy0_dz0": [3]}
    offs = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    assert variant_samples(ent, "A", offs) == [1]
    assert variant_samples(ent, "B1", offs) == [2]
    assert variant_samples(ent, "B2", offs) == [2, 3]


def test_class_map():
    assert CLASSES[TRAIN_MAP["Car"]] == "car" and CLASSES[TRAIN_MAP["Pedestrian"]] == "pedestrian"
    assert "Other Vehicle - Uncommon" not in TRAIN_MAP
