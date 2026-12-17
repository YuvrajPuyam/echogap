"""Tests for the submission validator (synthetic sweeps, no PandaSet needed)."""
import json

import numpy as np

from echogap.submission import sweep_name, validate


def test_sideways_queries_keep_the_lidar_frame(monkeypatch):
    from echogap import submission
    monkeypatch.setattr(submission, "lidar_to_world", lambda *args: np.eye(4))
    q = submission.make_queries(".", ["028"], 1, submission.SIDEWAYS)["queries"]
    assert {tuple(r["offset_lidar_m"]) for r in q} == {(x, 0, 0) for x in range(-3, 4)}
    assert len({r["file"] for r in q}) == 7
    assert all(r["lidar_to_world"] == np.eye(4).tolist() for r in q)
    assert submission.OFFSETS[3] == (0, 3, 0)


def _queries():
    return dict(format_version="1", queries=[dict(scene="028", scan=0, frame=1, offset_lidar_m=[0, 0, 0],
                                                 file=sweep_name("028", 0, (0.0, 0.0, 0.0)))])


def _sweep(ground_z=-1.8, n=20_000, intensity=50.0):
    rng = np.random.default_rng(0)
    r, a = rng.uniform(5, 30, n), rng.uniform(0, 2 * np.pi, n)
    pts = np.c_[r * np.cos(a), r * np.sin(a), np.full(n, ground_z), np.full(n, intensity), np.zeros(n)]
    return pts.astype(np.float32)


def _write(tmp_path, sweep, **man):
    m = dict(method="test", format_version="1", beam_pattern="real", uses_gt_actor_boxes=False)
    m.update(man)
    json.dump(m, open(tmp_path / "submission.json", "w"))
    sweep.tofile(tmp_path / _queries()["queries"][0]["file"])


def test_valid_submission_passes(tmp_path):
    _write(tmp_path, _sweep())
    assert validate(tmp_path, _queries())[0] == []


def test_wrong_frame_is_caught(tmp_path):
    _write(tmp_path, _sweep(ground_z=+0.5))  # e.g. points left in a world or shifted frame
    assert any("ground" in e for e in validate(tmp_path, _queries())[0])


def test_bad_manifest_and_missing_file(tmp_path):
    json.dump(dict(method="x"), open(tmp_path / "submission.json", "w"))
    errors, _ = validate(tmp_path, _queries())
    assert any("beam_pattern" in e for e in errors) and any("missing sweep" in e for e in errors)


def test_intensity_scale_warning(tmp_path):
    _write(tmp_path, _sweep(intensity=0.5))
    errors, warnings = validate(tmp_path, _queries())
    assert errors == [] and any("0-255" in w for w in warnings)


def test_floor_noise_is_along_the_ray_and_drop_rate_holds():
    from echogap.prep import floor
    rng = np.random.default_rng(0)
    real = _sweep(n=50_000)
    a, b = floor(real, 0.012, 0.065, rng)
    dr = np.linalg.norm(a[:, :3], axis=1) - np.linalg.norm(real[:, :3], axis=1)
    cos = np.sum(a[:, :3] * real[:, :3], 1) / np.linalg.norm(a[:, :3], axis=1) / np.linalg.norm(real[:, :3], axis=1)
    assert abs(dr.std() - 0.012) < 0.001 and np.all(cos > 1 - 1e-6)
    assert abs(len(b) / len(real) - 0.935) < 0.005


def test_swap_exchanges_only_the_named_channel():
    from echogap.prep import swap
    real = _sweep(n=2000, intensity=10.0)
    rend = real.copy()
    rend[:, :3] += 0.01
    rend[:, 3] = 90.0
    a, b = swap(real, rend)
    assert np.allclose(a[:, :3], real[:, :3]) and np.all(a[:, 3] == 90)
    assert np.allclose(b[:, :3], rend[:, :3]) and np.all(b[:, 3] == 10)


def test_nearest_train_frame():
    from echogap.prep import nearest_train_frame
    assert [nearest_train_frame(f) for f in (1, 3, 77, 78)] == [0, 2, 76, 79]
