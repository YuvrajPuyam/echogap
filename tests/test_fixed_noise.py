"""Check the fixed 11.10 cm experiment with small known examples."""
import numpy as np
import pytest

from scripts.fixed_noise import check, perturb
from scripts.score_fixed_noise import calibration, summarize, recall_summary, SCENES


def test_fixed_range_only():
    real = np.tile(np.array([3., -4., 1., 217., 0.], dtype="<f4"), (10001, 1))
    a = perturb(real, 0, "001", 2)
    assert np.array_equal(real[:, 3:], a[:, 3:])
    assert np.array_equal(a, perturb(real, 0, "001", 2))
    assert not np.array_equal(a, perturb(real, 1, "001", 2))
    delta = np.linalg.norm(a[:, :3], axis=1) - np.sqrt(26)
    assert np.median(abs(delta)) == pytest.approx(.111, abs=1e-6)
    assert np.std(delta) == pytest.approx(.165, abs=.005)
    assert np.allclose(a[:, 0] * 4, -3 * a[:, 1])
    assert check(real, a)["n"] == len(real)
    for bad in (a[:-1], real, a[:, [0, 1, 2, 4, 3]], a[:, [1, 0, 2, 3, 4]]):
        with pytest.raises(ValueError):
            check(real, bad)


def test_unequal_scan_sizes():
    groups = [np.array([.111, -.111, .111]), np.array([-.111, .111])]
    checks = [dict(n=len(g), median_abs_m=.111, mean_m=g.mean(), std_m=g.std(), max_off_ray_m=0.)
              for g in groups]
    pooled = calibration(checks)
    assert pooled["pooled_signed_std_m"] == pytest.approx(np.concatenate(groups).std())
    assert pooled["point_trials"] == 5


def test_paired_scores_and_pooled_recall():
    rows = [dict(scene=s, visible=i+3, clean_tp=3, recorded_f1=.4, variable_f1=.7,
                 trials=[dict(f1=x/4, label_tp=x) for x in (1, 2, 3)])
            for i, s in enumerate(SCENES)]
    score = summarize(rows)
    assert score["fixed"]["mean"] == .5
    assert score["fixed_minus_recorded"]["ci95"] == pytest.approx([.1, .1])
    assert score["fixed_minus_variable"]["mean"] == pytest.approx(-.2)
    recall = recall_summary(rows)
    assert recall["clean"] == pytest.approx(30/75)
    assert recall["fixed"] == pytest.approx(20/75)
    assert recall["fixed_tp_by_seed"] == [10, 20, 30]
