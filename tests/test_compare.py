"""The comparison's summary table (experiments/compare.py), from per-episode rows."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


import json


def load():
    spec = importlib.util.spec_from_file_location("compare", ROOT / "experiments" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(method, success, t=None, wall=100.0, replies=10, messages=None, lagged=False):
    return {"task": "find_in_bins", "tier": "easy", "seed": 0, "method": method, "success": success,
            "success_time_s": t, "wall_s": wall, "replies": replies, "messages": messages, "lagged": lagged}


def test_summarize_counts_and_medians():
    compare = load()
    rows = [row("hexashell", True, t=40.0, wall=90.0, replies=8),
            row("hexashell", False, t=None, wall=600.0, replies=30, lagged=True),
            row("pair", True, t=20.0, wall=50.0, replies=6, messages=4),
            row("pair", True, t=30.0, wall=70.0, replies=10, messages=6)]
    table = compare.summarize(rows)
    lines = {line.split("|")[3].strip(): [c.strip() for c in line.split("|")[1:-1]]
             for line in table.splitlines() if line.startswith("| find_in_bins")}
    assert lines["hexashell"][3] == "1/2"
    assert lines["hexashell"][4] == "40.0"            # success time: successful episodes only
    assert lines["hexashell"][5] == "345.0"           # wall: all episodes
    assert lines["hexashell"][7] == "—"               # messages: the pair's only
    assert lines["hexashell"][8] == "1"               # lagged episodes
    assert lines["pair"][3] == "2/2" and lines["pair"][4] == "25.0" and lines["pair"][7] == "5.0"


def test_summary_csv_has_one_line_per_group():
    compare = load()
    rows = [row("hexashell", True, t=40.0), row("pair", False)]
    csv = compare.summary_csv(rows).strip().splitlines()
    assert csv[0].startswith("task,tier,method,")
    assert len(csv) == 3


def test_jobs_take_the_first_dev_seeds(tmp_path):
    compare = load()
    seeds = {"find_in_bins": {"easy": {"dev": [3, 5, 9]}, "hard": {"dev": [1]}}}
    jobs = compare.make_jobs(["find_in_bins"], ["easy", "hard"], 2, ["hexashell", "pair"], seeds)
    assert [(j["tier"], j["seed"], j["method"]) for j in jobs] == [
        ("easy", 3, "hexashell"), ("easy", 3, "pair"), ("easy", 5, "hexashell"), ("easy", 5, "pair"),
        ("hard", 1, "hexashell"), ("hard", 1, "pair")]


def test_errored_jobs_are_rerun_and_kept_out_of_success_counts():
    compare = load()
    rows = [row("hexashell", True, t=10.0), row("hexashell", False), {**row("hexashell", False), "error": "boom"}]
    line = [c.strip() for c in compare.summarize(rows).splitlines()[2].split("|")[1:-1]]
    assert line[3] == "1/2" and line[9] == "1"           # success over clean runs; one error
    assert compare.done_names([{**r, "seed": i} for i, r in enumerate(rows)]) == {
        "find_in_bins_easy_s0_hexashell", "find_in_bins_easy_s1_hexashell"}


def test_recorded_episodes_are_reported_apart():
    compare = load()
    rows = [row("pair", True, t=10.0), {**row("pair", False), "record_hz": 1.0}]
    table = compare.summarize(rows)
    main, _, recorded = table.partition("Recorded")
    assert "| 1/1 |" in main and "| 0/1 |" in recorded


def _write(path, data):
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_collect_a_hexashell_record(tmp_path):
    compare = load()
    server = {"success": True, "success_time_s": 30.0, "wall_s": 50.0, "lagged": False, "sim_time_end": 30.5,
              "frozen_s": 9.0}
    single = tmp_path / "single"
    _write(single / "server" / "result.json", server)
    _write(single / "agent" / "find_in_bins_s0-1" / "result.json",
           {"turns": 6, "end": "episode_over", "gateway_lost_s": 2.0,
            "tokens": {"prompt": 1000, "completion": 200, "cached": 0, "reasoning": 50}})
    r = compare.collect(single)
    assert r["replies"] == 6 and r["tokens"] == 1200 and r["gateway_lost_s"] == 2.0 and r["frozen_s"] == 9.0
    assert r["ends"] == {"single": "episode_over"}



def test_an_agent_reports_its_own_numbers_in_metrics_json(tmp_path):
    """Any agent may write agent/metrics.json (replies, messages, tokens, ...): its fields join the row, its errors
    the row's error; the server's verdict stays the server's."""
    compare = load()
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 30.0, "wall_s": 50.0})
    _write(tmp_path / "agent" / "metrics.json", {"replies": 11, "messages": 1, "handovers": 2, "tokens": 400,
                                                  "success": False, "errors": ["agent error: perception"]})
    r = compare.collect(tmp_path, agent_records=False)
    assert r["replies"] == 11 and r["messages"] == 1 and r["handovers"] == 2 and r["tokens"] == 400
    assert r["success"] is True and r["error"] == "agent error: perception"


def test_an_agent_that_errored_marks_the_row(tmp_path):
    compare = load()
    _write(tmp_path / "server" / "result.json", {"success": False})
    _write(tmp_path / "agent" / "x-1" / "result.json", {"turns": 0, "end": "error", "tokens": {}})
    assert "agent error" in compare.collect(tmp_path)["error"]


def test_a_job_folder_starts_empty(tmp_path):
    compare = load()
    old = tmp_path / "job" / "server" / "result.json"
    _write(old, {"success": True})
    compare.fresh_dir(tmp_path / "job")
    assert not old.exists() and (tmp_path / "job").is_dir()


def test_oracle_jobs_get_the_shared_helpers_then_the_tasks_cells(tmp_path):
    compare = load()
    oracles = tmp_path / "oracles"
    oracles.mkdir()
    (oracles / "_common.py").write_text("# %%\ndef O():\n    return 1\n")
    (oracles / "find_in_bins.py").write_text("# %%\nprint(O())\n")
    path = compare.oracle_script("find_in_bins", tmp_path / "job", oracles)
    text = path.read_text()
    assert text.index("def O()") < text.index("print(O())") and text.count("# %%") == 2
    assert "oracle" in compare.BUILTIN


def test_a_success_counts_as_informed_only_if_the_key_was_seen_before(tmp_path):
    compare = load()
    events = [{"t": 5.0, "conn": 1, "op": "observe", "key": {"px": {"head": 10}, "points": {}}},
              {"t": 12.0, "conn": 2, "op": "observe", "key": {"px": {"left_wrist": 300}, "points": {}}},
              {"t": 20.0, "conn": 2, "op": "observe", "key": {"px": {}, "points": {"head": [True]}}}]
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 30.0})
    (tmp_path / "server" / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    r = compare.collect(tmp_path)
    assert r["key_seen_s"] == 12.0 and r["informed"] is True

    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0})
    r = compare.collect(tmp_path)
    assert r["key_seen_s"] == 12.0 and r["informed"] is False       # solved before it was ever seen: a guess


def _args(tmp_path):
    from types import SimpleNamespace

    return SimpleNamespace(out=str(tmp_path), rtf=1.0, record_hz=0.0, config="benches.yml", set=["k=v"])


@pytest.mark.parametrize("method, server_flag", [("oracle", "--oracle"), ("oracle_frozen", "--oracle-frozen")])
def test_both_oracles_run_the_same_script_and_only_the_server_flag_differs(tmp_path, monkeypatch, method,
                                                                           server_flag):
    compare = load()
    monkeypatch.setenv("ROBOTWIN_PY", "/robotwin/python")
    assert method in compare.BUILTIN and method in compare.ORACLE_METHODS
    job = {"task": "pen_into_cup", "tier": "easy", "seed": 1, "method": method}
    server, client = compare.commands(job, tmp_path / "job", Path("/tmp/s.sock"), _args(tmp_path))
    assert server[:3] == ["/robotwin/python", "-m", "dapm_bench.sim.server"]
    assert server_flag in server and not {"--oracle", "--oracle-frozen"} - {server_flag} & set(server)
    assert client[2] == "dapm_bench.harness.run_single" and "--oracle" in client and "--paused" not in client
    script = tmp_path / "job" / "oracle_script.py"
    assert f"script={script}" in client and f"max_turns={compare.ORACLE_TURNS}" in client
    assert "def O():" in script.read_text() and script.read_text().endswith(
        (ROOT / "dapm_bench" / "oracles" / "pen_into_cup.py").read_text())
    assert client[-2:] == ["--set", "k=v"]


def test_an_agent_method_gets_no_oracle(tmp_path, monkeypatch):
    compare = load()
    monkeypatch.setenv("ROBOTWIN_PY", "/robotwin/python")
    args = _args(tmp_path)
    args.agent = ["mine=python mine.py --socket {socket}"]
    for method in ("hexashell", "mine", "hexashell_paused"):
        job = {"task": "pen_into_cup", "tier": "easy", "seed": 1, "method": method}
        server, client = compare.commands(job, tmp_path / method, Path("/tmp/s.sock"), args)
        assert not any(a.startswith("--oracle") for a in server + client)
        assert not any("script=" in a for a in client)
        assert ("paused" in server) == (method == "hexashell_paused")


def test_the_row_says_which_oracle_ran(tmp_path):
    compare = load()
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 30.0, "oracle_mode": "frozen"})
    _write(tmp_path / "agent" / "x-1" / "result.json", {"turns": 6, "end": "finished", "tokens": {}})
    r = compare.collect(tmp_path)
    assert r["success"] is True and r["oracle_mode"] == "frozen" and "error" not in r


def test_cards_come_from_the_environment_less_the_avoided_ones(monkeypatch):
    monkeypatch.delenv("DAPM_GPUS", raising=False)
    assert load().DEFAULT_GPUS == "0"
    monkeypatch.setenv("DAPM_GPUS", "1,3")
    compare = load()
    assert compare.DEFAULT_GPUS == "1,3"
    monkeypatch.setenv("DAPM_GPUS_AVOID", "2,5")
    assert compare.parse_gpus("1-5") == ["1", "3", "4"]


def test_a_custom_agent_runs_the_given_command_on_the_job_socket(tmp_path, monkeypatch):
    """--methods custom: any agent, started from --agent-cmd with the job's socket, task, seed, tier and folder."""
    compare = load()
    monkeypatch.setenv("ROBOTWIN_PY", "/robotwin/python")
    args = _args(tmp_path)
    args.agent_cmd = "python my_agent.py --socket {socket} --task {task} --seed {seed} --tier {tier} --out '{out}'"
    job = {"task": "shell_game", "tier": "hard", "seed": 7, "method": "custom"}
    server, client = compare.commands(job, tmp_path / "job dir", Path("/tmp/s.sock"), args)
    assert server[:3] == ["/robotwin/python", "-m", "dapm_bench.sim.server"] and "--tier" in server
    assert client == ["python", "my_agent.py", "--socket", "/tmp/s.sock", "--task", "shell_game", "--seed", "7",
                      "--tier", "hard", "--out", str(tmp_path / "job dir" / "agent")]
    args.agent_cmd = None
    with pytest.raises(ValueError, match="--agent-cmd"):
        compare.commands(job, tmp_path / "job", Path("/tmp/s.sock"), args)


def test_agents_are_named_on_the_command_line(tmp_path, monkeypatch):
    """--agent NAME=CMD names an agent that --methods can then list, as often as there are agents; the benchmark
    builds in only HexaShell (the single-agent baseline, through the harness) and the scripted oracles."""
    compare = load()
    monkeypatch.setenv("ROBOTWIN_PY", "/robotwin/python")
    args = _args(tmp_path)
    args.agent = ["two=python -m two.run --sock {socket} --out {out}", "three=./three {task} {seed}"]
    job = {"task": "shell_game", "tier": "easy", "seed": 2}
    _, two = compare.commands({**job, "method": "two"}, tmp_path / "a", Path("/tmp/s.sock"), args)
    _, three = compare.commands({**job, "method": "three"}, tmp_path / "b", Path("/tmp/s.sock"), args)
    assert two == ["python", "-m", "two.run", "--sock", "/tmp/s.sock", "--out", str(tmp_path / "a" / "agent")]
    assert three == ["./three", "shell_game", "2"]
    _, base = compare.commands({**job, "method": "hexashell"}, tmp_path / "c", Path("/tmp/s.sock"), args)
    assert base[1:3] == ["-m", "dapm_bench.harness.run_single"]
    with pytest.raises(ValueError, match="--agent"):
        compare.commands({**job, "method": "four"}, tmp_path / "d", Path("/tmp/s.sock"), args)
    assert set(compare.BUILTIN) == {"hexashell", "hexashell_paused", "oracle", "oracle_frozen"}


def test_a_custom_agent_needs_no_hexashell_record(tmp_path):
    compare = load()
    _write(tmp_path / "server" / "result.json", {"success": True, "success_time_s": 8.0})
    assert "error" not in compare.collect(tmp_path, agent_records=False)
    assert compare.collect(tmp_path)["error"] == "no agent record"
