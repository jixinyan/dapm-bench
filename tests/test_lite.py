import json

import pytest

from dapm_bench.eval.lite import area_summary, lite_results, main
from dapm_bench.tasks import V1


def _job(root, task, tier, seed, method, success, key_t=1.0, t_succ=5.0):
    d = root / f"{task}_{tier}_s{seed}_{method}" / "server"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps(
        {"success": success, "success_time_s": t_succ if success else None, "time_limit_s": 600}))
    events = [{"op": "observe", "t": key_t, "cams": ["head"], "key": {"applies": True, "px": {"x": 500}}}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (d / "trace.jsonl").write_text("")


def test_rows_have_metrics_per_method(tmp_path):
    _job(tmp_path, "pen_into_cup", "easy", 0, "hexashell", True)
    _job(tmp_path, "pen_into_cup", "hard", 1, "oracle", False)
    (tmp_path / "summary.md").write_text("not a job")
    rows = lite_results(tmp_path)
    assert len(rows) == 2
    by = {r["method"]: r for r in rows}
    assert set(by) == {"hexashell", "oracle"}
    r = by["hexashell"]
    assert (r["task"], r["tier"], r["seed"]) == ("pen_into_cup", "easy", 0)
    assert r["S"] == 1 and r["IS"] == 1 and r["T_succ"] == 5.0 and r["T_IA"] == 1.0 and r["N_img"] == 1
    assert {"SP"} <= set(r)
    assert by["oracle"]["S"] == 0 and by["oracle"]["IS"] == 0


def test_area_summary_macro_and_wilson():
    tasks = [t for t, a in V1.items() if a == "perceive_to_act"][:2]
    rows = [{"task": tasks[0], "method": "m", "IS": 1}, {"task": tasks[1], "method": "m", "IS": 0}]
    out = area_summary(rows)
    assert len(out) == 1
    a = out[0]
    assert a["method"] == "m" and a["area"] == "perceive_to_act" and a["n"] == 2
    assert a["IS_rate"] == pytest.approx(0.5)
    assert 0.0 <= a["ci_low"] <= 0.5 <= a["ci_high"] <= 1.0


def test_cli_writes_rows_and_areas(tmp_path):
    _job(tmp_path, "pen_into_cup", "easy", 0, "hexashell", True)
    out = tmp_path / "res.json"
    main([str(tmp_path), "--out", str(out)])
    data = json.loads(out.read_text())
    assert set(data) == {"rows", "areas"} and len(data["rows"]) == 1


def test_job_without_server_result_is_an_error_row_not_dropped(tmp_path):
    _job(tmp_path, "pen_into_cup", "easy", 0, "hexashell", True)
    (tmp_path / "pen_into_cup_easy_s1_hexashell").mkdir()
    d = tmp_path / "pen_into_cup_hard_s0_oracle" / "server"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"success": False, "error": "Traceback\nboom"}))
    rows = {(r["tier"], r["seed"]): r for r in lite_results(tmp_path)}
    assert len(rows) == 3
    bad = rows[("easy", 1)]
    assert bad["S"] is None and bad["IS"] is None and "result.json" in bad["error"]
    assert rows[("hard", 0)]["IS"] is None and "Traceback" in rows[("hard", 0)]["error"]
    assert "error" not in rows[("easy", 0)] or rows[("easy", 0)]["error"] is None


def test_area_summary_counts_errors_separately():
    t = [t for t, a in V1.items() if a == "perceive_to_act"][:2]
    rows = [{"task": t[0], "method": "m", "IS": 1}, {"task": t[1], "method": "m", "IS": 0},
            {"task": t[1], "method": "m", "IS": None, "S": None, "error": "no server result.json"}]
    a = area_summary(rows)[0]
    assert a["n"] == 2 and a["n_errors"] == 1 and a["IS_rate"] == pytest.approx(0.5)
    only_err = area_summary([rows[2]])
    assert only_err[0]["n"] == 0 and only_err[0]["n_errors"] == 1 and only_err[0]["IS_rate"] is None
