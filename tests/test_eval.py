"""The common evaluator: episode metrics and statistics."""

import json

import pytest

from dapm_bench.eval.metrics import episode_metrics
from dapm_bench.eval.stats import macro_by_area, mcnemar_exact, wilson


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _seen(t, px):
    return {"t": t, "conn": 1, "op": "observe", "cams": ["left_wrist"], "key": {"applies": True,
                                                                             "px": {"left_wrist": px}, "points": {}}}


def _trace(t, left, right, stages, key=(0.3, 0.0, 0.8), events=()):
    return {"t": t, "ee": {"left": list(left), "right": list(right)}, "grip": {"left": 1.0, "right": 1.0},
            "stages": stages, "key": {"target": list(key)}, "events": list(events)}


@pytest.fixture
def episode(tmp_path):
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 40.0, "time_limit_s": 600.0,
                                                  "sim_time_end": 40.5})
    _lines(tmp_path / "server" / "events.jsonl", [_seen(0.5, 3), _seen(1.0, 500), _seen(30.0, 200)])
    s0 = {"revealed": False, "grasped": False, "placed": False}
    _lines(tmp_path / "server" / "trace.jsonl", [
        _trace(0.0, (-0.3, -0.3, 0.9), (0.3, -0.3, 0.9), s0),
        _trace(1.0, (-0.3, -0.2, 0.9), (0.3, -0.3, 0.9), {**s0, "revealed": True}),      # only left moves
        _trace(2.0, (-0.3, -0.1, 0.9), (0.3, -0.1, 0.9), {**s0, "revealed": True}),      # both move
        _trace(3.0, (-0.3, -0.1, 0.9), (0.3, -0.02, 0.82), {**s0, "revealed": True},     # right reaches the target
               events=[{"kind": "pulled"}]),
        _trace(20.0, (-0.3, -0.1, 0.9), (0.3, -0.02, 0.82), {"revealed": True, "grasped": True, "placed": False}),
        _trace(40.0, (-0.3, -0.1, 0.9), (0.3, -0.02, 0.82), {"revealed": True, "grasped": True, "placed": True})])
    return tmp_path


def test_primary_metrics(episode):
    m = episode_metrics(episode, oracle_time_s=20.0)
    assert m["S"] == 1 and m["IS"] == 1 and m["SP"] == 1.0
    assert m["STE"] == pytest.approx(0.5)                   # oracle 20 s, this one 40 s
    assert m["T_IA"] == 1.0 and m["N_img"] == 3 and m["N_img_IA"] == 2


def test_diagnostics(episode):
    m = episode_metrics(episode, oracle_time_s=20.0)
    assert m["L_arm"]["left"] == pytest.approx(0.2) and m["L_arm"]["right"] > 0.2
    assert m["kappa"] == pytest.approx(1 / 3)               # both moved in 1 of the 3 intervals with motion
    assert m["L_PA"] == pytest.approx(2.0)                  # seen at 1, a gripper within 5 cm at 3
    assert m["F_grasp"] == pytest.approx(19.0)              # grasped at 20, last seen at 1 (30 is after)
    assert m["R"] == pytest.approx(27.0)                    # change at 3, seen again at 30


def test_a_success_never_informed_is_a_guess(tmp_path):
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0, "time_limit_s": 600.0})
    _lines(tmp_path / "server" / "events.jsonl", [_seen(5.0, 3), _seen(10.0, 500)])
    m = episode_metrics(tmp_path)
    assert m["S"] == 1 and m["IS"] == 0 and m["STE"] == 0.0


def test_without_key_information_informed_equals_success(tmp_path):
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0, "time_limit_s": 600.0})
    _lines(tmp_path / "server" / "events.jsonl", [{"t": 3.0, "conn": 1, "op": "observe", "key": {"applies": False}}])
    m = episode_metrics(tmp_path)
    assert m["IS"] == 1 and m["T_IA"] is None and m["SP"] is None


def test_success_without_any_image_is_not_informed(tmp_path):
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0, "time_limit_s": 600.0,
                                                  "key_applies": True})
    _lines(tmp_path / "server" / "events.jsonl", [{"t": 1.0, "conn": 1, "op": "act"}])
    m = episode_metrics(tmp_path, oracle_time_s=4.0)
    assert m["S"] == 1 and m["IS"] == 0 and m["STE"] == 0.0 and m["applies"] is True


def test_task_without_key_information_counts_success(tmp_path):
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0, "time_limit_s": 600.0,
                                                  "key_applies": False})
    _lines(tmp_path / "server" / "events.jsonl", [{"t": 1.0, "conn": 1, "op": "act"}])
    m = episode_metrics(tmp_path)
    assert m["IS"] == m["S"] == 1 and m["applies"] is False


def test_old_logs_without_key_applies_fall_back(tmp_path):
    """Logs from before the server recorded it: judged from the images' own records, as before."""
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0, "time_limit_s": 600.0})
    _lines(tmp_path / "server" / "events.jsonl", [_seen(5.0, 3)])
    assert episode_metrics(tmp_path)["IS"] == 0
    _lines(tmp_path / "server" / "events.jsonl", [{"t": 3.0, "conn": 1, "op": "observe", "key": {"applies": False}}])
    assert episode_metrics(tmp_path)["IS"] == 1


def test_wilson_interval():
    lo, hi = wilson(7, 10)
    assert 0.39 < lo < 0.40 and 0.89 < hi < 0.90
    assert wilson(0, 0) == (None, None)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(8, 0) == pytest.approx(2 * 0.5 ** 8)


def test_area_macro_average_weighs_tasks_equally():
    rows = [{"task": "a", "IS": 1}, {"task": "a", "IS": 1}, {"task": "a", "IS": 1}, {"task": "a", "IS": 1},
            {"task": "b", "IS": 0}]
    out = macro_by_area(rows, "IS", areas={"a": "P1", "b": "P1"})
    assert out["P1"]["mean"] == pytest.approx(0.5) and out["P1"]["tasks"] == 2
