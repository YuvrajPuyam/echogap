"""Range and random control checks need no trained model."""
import numpy as np
import pytest

from scripts.prepare_fidelity import controls, measure


def test_ray_population_and_units():
    # Three real returns, two shared, one false return and one correct drop.
    data = dict(gt_m=np.array([1., 2., 4., 2000., 2000.]),
                pred_m=np.array([1.1, 2.3, 5., 2., 9.]),
                gt_intensity=np.zeros(5), pred_intensity=np.full(5, 0.2),
                returned=np.array([True, True, True, False, False]),
                drop_prob=np.array([0., 0.1, 0.5, 0.1, 1.]))
    row, absolute, shared = measure(data)
    assert np.allclose(absolute, [0.1, 0.3, 1.])
    assert np.allclose(shared, [0.1, 0.3])
    assert row["absolute_median_m"] == pytest.approx(0.3)
    assert row["shared_absolute_median_m"] == pytest.approx(0.2)
    assert row["model_median_squared_m2"] == pytest.approx(0.09)
    assert row["model_mean_squared_relative"] == pytest.approx((.1**2 + .15**2 + .25**2) / 3)
    assert row["threshold_ties"] == 1
    assert row["ray_accuracy"] == .6
    assert row["intensity_rmse"] == pytest.approx(.2)
    assert row["false_returns"] == row["missed_returns"] == 1
    assert row["drop_given_return"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        measure(dict(data, drop_prob=np.ones(5)))


def test_control_matches_median_and_miss_probability():
    real = np.tile(np.array([3., 4., 0., 217., 0.], dtype=np.float32), (100000, 1))
    row = dict(shared_absolute_median_m=.12, drop_given_return=.02)
    a, b, checks = controls(real, row, 0, "001", 3)
    assert np.allclose(a[:, 0] * 4, a[:, 1] * 3)
    assert np.all(a[:, 3] == 217) and np.all(b[:, 3] == 217)
    assert checks["realized_median_m"] == pytest.approx(.12, abs=.002)
    assert checks["realized_drop"] == pytest.approx(.02, abs=.002)
    assert np.array_equal(a, controls(real, row, 0, "001", 3)[0])
    assert not np.array_equal(a, controls(real, row, 1, "001", 3)[0])
    assert np.all(real[:, 0] == 3)


def test_sides_and_seed_averaging_are_paired():
    from scripts.score_fidelity import score_scans, summarize
    from echogap.submission import SCENES, SIDEWAYS, sweep_name
    from scripts.prepare_fidelity import SEEDS
    def entry(x):
        return dict(boxes=[[x, 0, 0]], scores=[.8], labels=[0])
    data = {"001_s00_real.bin": entry(0)}
    for o in SIDEWAYS:
        data[sweep_name("001", 0, o)] = entry(3 if o[0] > 0 else 0)
    for seed in SEEDS:
        data[f"001_s00_noise{seed}.bin"] = entry(0)
        data[f"001_s00_drop{seed}.bin"] = entry(3 if seed == 0 else 0)
    trial = score_scans(data, [dict(scene="001", scan=0)])[0]
    assert trial["f1"]["drop"] == pytest.approx(2/3)
    assert trial["f1"]["left_3m"] == 0 and trial["f1"]["right_3m"] == 1
    ray = dict(gt_returns=10, shared_returns=9, missed_returns=1, false_returns=0,
               valid_rays=11, threshold_ties=0, drop_given_return=.1, intensity_rmse=.1,
               controls=[dict(realized_drop=.1, realized_median_m=.12)])
    scans = [dict(**ray, scene=s, scan=k, absolute_median_m=i+1, shared_absolute_median_m=i+1,
                  model_median_squared_m2=(i+1)**2, ray_accuracy=1-i/100)
             for i, s in enumerate(SCENES) for k in range(10)]
    scored = [dict(f1=dict(trial["f1"], recorded=i/100)) for i in range(100)]
    results = summarize(scored, dict(scans=scans, pooled_absolute_median_m=1., pooled_shared_absolute_median_m=1.))
    assert results["agreement"]["both_3m"]["mean_ci"] == (.5, .5, .5)
    assert results["agreement"]["left_3m"]["scenes_lower"] == 10
    assert results["agreement"]["right_3m"]["delta_ci"][0] == pytest.approx(.505)
    assert results["correlations"]["median_scan_absolute_m"]["rho"] == pytest.approx(1)


def test_recovered_legacy_values_have_distinct_ranks():
    import json
    from pathlib import Path
    from scipy.stats import spearmanr
    corrected = Path(__file__).resolve().parents[1] / "results/corrected"
    values = json.loads((corrected / "legacy_inputs.json").read_text())["scene_median_squared_m2"]
    assert values["016"] < values["123"]
    result = json.loads((corrected / "legacy_correlation.json").read_text())
    for version in ["v0.2", "v0.3"]:
        y = result[version]["scene_f1"]
        rho, _ = spearmanr([values[s] for s in y], list(y.values()))
        assert rho == pytest.approx(result[version]["rho"])
        assert round(rho, 3) == -.855
