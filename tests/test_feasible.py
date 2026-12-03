"""The feasibility step of seed validation (dapm_bench/validate/feasible.py): bookkeeping only."""

import json

from dapm_bench.validate.feasible import job_report, mark


def test_a_solved_seed_stays_and_a_failed_one_is_rejected():
    rec = {"dev": [0, 3, 5], "rejected": {"1": "unstable"}}
    mark(rec, 0, True, "solved in 41.2 s")
    mark(rec, 3, False, "goto failed left ...")
    assert rec["dev"] == [0, 5]
    assert rec["feasible"] == {"0": "solved in 41.2 s"}
    assert rec["rejected"]["3"].startswith("infeasible: goto failed")
    assert rec["rejected"]["1"] == "unstable"


def test_the_report_has_the_oracles_log_and_the_refused_moves(tmp_path):
    ep = tmp_path / "agent" / "drawer_fetch_s0-1"
    (ep / "workspace").mkdir(parents=True)
    (ep / "workspace" / "oracle.log").write_text("oracle start 0.0\npick_top left [0.1, 0.0, 0.76] holding True\n")
    (ep / "events.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"t": 3.0, "kind": "goto", "arm": "left"},
        {"t": 4.0, "kind": "goto_refused", "arm": "left", "target": [0.1, 0.3, 0.8], "notes": ["out of reach"]}]))
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "result.json").write_text(json.dumps({"success": False, "sim_time_end": 600.0}))
    text = job_report(tmp_path)
    assert "pick_top left" in text and "goto_refused" in text and "out of reach" in text
    assert '"kind": "goto"' not in text


# -- the area deletion oracle (V9): P3-P5 by the frozen oracle, P1/P2 by the start-state check -------------------
import pytest

from dapm_bench.validate import feasible


def test_a_deletion_verdict_is_recorded_beside_the_seed_without_moving_it():
    rec = {"dev": [0, 3], "rejected": {"1": "unstable"}, "feasible": {"0": "solved", "3": "solved"}}
    feasible.mark_deletion(rec, 0, True, "solved at 41.2 s")
    feasible.mark_deletion(rec, 3, False, "done ... low 0.83")
    feasible.mark_deletion(rec, 3, False, "again")                       # a rerun replaces the verdict
    assert rec["deletion"] == {"0": {"ok": True, "why": "solved at 41.2 s"}, "3": {"ok": False, "why": "again"}}
    assert rec["dev"] == [0, 3] and rec["rejected"] == {"1": "unstable"}
    assert rec["feasible"] == {"0": "solved", "3": "solved"}
    feasible.mark_deletion(rec, 5, False, "no server result.json", error="no server result.json")
    assert rec["deletion"]["5"] == {"ok": False, "why": "no server result.json", "error": "no server result.json"}


@pytest.mark.parametrize("oks, rate, passed", [([False] * 5, 0.0, True), ([True] + [False] * 4, 0.2, True),
                                               ([True, False, False], 1 / 3, False), ([True] * 3, 1.0, False)])
def test_the_deletion_check_passes_when_the_frozen_oracle_solves_at_most_a_fifth(oks, rate, passed):
    entries = {str(i): {"ok": ok, "why": ""} for i, ok in enumerate(oks)}
    v = feasible.deletion_verdict(entries)
    assert v["runs"] == len(oks) and v["solved"] == sum(oks)
    assert v["rate"] == pytest.approx(rate) and v["pass"] is passed and feasible.DELETION_MAX_RATE == 0.2


def test_runs_that_errored_say_nothing_about_deletion():
    entries = {"0": {"ok": False, "why": "", "error": "client timeout"}, "1": {"ok": False, "why": ""}}
    v = feasible.deletion_verdict(entries)
    assert v["runs"] == 1 and v["errors"] == 1 and v["pass"] is True
    v = feasible.deletion_verdict({"0": {"ok": False, "why": "", "error": "x"}})
    assert v["runs"] == 0 and v["rate"] is None and v["pass"] is False        # no evidence is not a pass


@pytest.mark.parametrize("task", ["which_cup_full", "drawer_fetch", "find_in_bins"])
def test_p1_and_p2_tasks_are_left_to_the_start_state_check(task, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(feasible, "_run", lambda *a, **k: pytest.fail("no frozen oracle runs for P1/P2"))
    monkeypatch.setattr(feasible, "SEEDS_DIR", tmp_path)
    v = feasible.deletion(task, "easy", "6", tmp_path)
    assert v["applies"] is False and v["pass"] is None and not list(tmp_path.glob("*.json"))
    out = capsys.readouterr().out
    assert "passive start-state check" in out and "V4" in out and "dapm_bench/validate/seeds.py" in out


def test_a_p1_or_p2_task_without_the_start_state_check_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(feasible, "_run", lambda *a, **k: pytest.fail("no frozen oracle runs for P1/P2"))
    monkeypatch.setattr(feasible, "declared", lambda task, attr, default=None: False)
    with pytest.raises(RuntimeError, match="passive_check = False"):
        feasible.deletion("mug_handle", "easy", "6", tmp_path)


def _job(tmp_path, seed, success, *, frozen_at=0.0, error=None, log="oracle start 0.0\ndone"):
    job = tmp_path / "jobs" / f"s{seed}"
    (job / "server").mkdir(parents=True)
    (job / "server" / "result.json").write_text(json.dumps({"success": success, "success_time_s":
                                                            41.2 if success else None, "oracle_mode": "frozen"}))
    events = [{"t": 0.0, "op": "open"}] + ([{"t": frozen_at, "op": "oracle_frozen"}] if frozen_at is not None else [])
    (job / "server" / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (job / "agent" / "x-1" / "workspace").mkdir(parents=True)
    (job / "agent" / "x-1" / "workspace" / "oracle.log").write_text(log)
    row = {"success": success, **({"error": error} if error else {})}
    return row, job


def test_a_p3_task_runs_the_frozen_oracle_on_its_dev_seeds_and_records_each(tmp_path, monkeypatch, capsys):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    record = {"easy": {"dev": [0, 1, 2], "rejected": {"7": "unstable"}, "feasible": {"0": "solved"}},
              "hard": {"dev": [4]}}
    (seeds / "pen_into_cup.json").write_text(json.dumps(record))
    monkeypatch.setattr(feasible, "SEEDS_DIR", seeds)
    calls = []

    def run(task, tier, seed, gpu, out, method, job_timeout_s):
        calls.append((task, tier, seed, gpu, method))
        if seed == 2:
            return _job(tmp_path, seed, False, frozen_at=None, error="agent error: single")
        return _job(tmp_path, seed, seed == 0, log="oracle start 0.0\nheld False at 0.75")

    monkeypatch.setattr(feasible, "_run", run)
    v = feasible.deletion("pen_into_cup", "easy", "6", tmp_path / "jobs")
    assert calls == [("pen_into_cup", "easy", s, "6", "oracle_frozen") for s in (0, 1, 2)]
    data = json.loads((seeds / "pen_into_cup.json").read_text())
    easy = data["easy"]
    assert easy["dev"] == [0, 1, 2] and easy["rejected"] == {"7": "unstable"} and easy["feasible"] == {"0": "solved"}
    assert data["hard"] == {"dev": [4]}
    assert easy["deletion"]["0"]["ok"] is True and "41.2" in easy["deletion"]["0"]["why"]
    assert easy["deletion"]["1"]["ok"] is False and "held False" in easy["deletion"]["1"]["why"]
    assert "error" not in easy["deletion"]["1"]
    assert easy["deletion"]["2"]["ok"] is False and "error" in easy["deletion"]["2"]     # never froze: no evidence
    assert v["applies"] is True and v["runs"] == 2 and v["solved"] == 1 and v["pass"] is False
    out = capsys.readouterr().out
    assert "1/2" in out and "0.50" in out and "FAIL" in out


def test_the_seed_record_is_read_again_before_each_write(tmp_path, monkeypatch):
    """Builders edit the seed files meanwhile: a verdict must not undo what they wrote during the run."""
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    path = seeds / "pen_into_cup.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1]}}))
    monkeypatch.setattr(feasible, "SEEDS_DIR", seeds)

    def run(task, tier, seed, gpu, out, method, job_timeout_s):
        data = json.loads(path.read_text())
        data["easy"].setdefault("notes", []).append(seed)            # someone else writes during the job
        path.write_text(json.dumps(data))
        return _job(tmp_path, seed, False)

    monkeypatch.setattr(feasible, "_run", run)
    v = feasible.deletion("pen_into_cup", "easy", "6", tmp_path / "jobs")
    easy = json.loads(path.read_text())["easy"]
    assert easy["notes"] == [0, 1] and set(easy["deletion"]) == {"0", "1"} and v["pass"] is True


def test_a_tasks_declarations_are_read_from_its_source_through_its_bases(tmp_path):
    (tmp_path / "base.py").write_text("from typing import ClassVar\nclass BenchTask:\n    name: ClassVar[str] = ''\n"
                                      "    goal: ClassVar[str] = ''\n    passive_check: ClassVar[bool] = True\n")
    (tmp_path / "_mix.py").write_text("class Mixin:\n    passive_check = False\n")
    (tmp_path / "t1.py").write_text(
        "import sapien\nfrom ._mix import Mixin\nfrom .base import BenchTask\n"
        "class Helper:\n    name = 'helper'\n"
        "class t1(Mixin, BenchTask, Base_Task):\n    name = 't1'\n    goal: ClassVar[str] = ('on(item, plate)'\n"
        "                                    ' ∧ released')\n")
    (tmp_path / "t2.py").write_text("from .base import BenchTask\nclass T(BenchTask, Base_Task):\n    name = 't2'\n")
    assert feasible.declared_in_source("t1", "goal", tasks_dir=tmp_path) == "on(item, plate) ∧ released"
    assert feasible.declared_in_source("t1", "passive_check", tasks_dir=tmp_path) is False
    assert feasible.declared_in_source("t2", "goal", tasks_dir=tmp_path) == ""
    assert feasible.declared_in_source("t2", "passive_check", tasks_dir=tmp_path) is True
    assert feasible.declared_in_source("t2", "colour", tasks_dir=tmp_path, default="none") == "none"
    (tmp_path / "t3.py").write_text("class t3:\n    name = 'other'\n")
    with pytest.raises(LookupError, match="name = 't3'"):
        feasible.declared_in_source("t3", "goal", tasks_dir=tmp_path)


def test_the_real_tasks_declarations_are_read_without_robotwin():
    assert feasible.declared("pen_into_cup", "passive_check") is False
    assert feasible.declared("mug_handle", "passive_check") is True        # BenchTask's default


def _oracle_job(root, seed, *, log=True, server_error=None, success=False):
    job = root / f"job_{seed}_{len(list(root.glob('job_*')))}"
    if log:
        (job / "agent" / "ep" / "workspace").mkdir(parents=True)
        (job / "agent" / "ep" / "workspace" / "oracle.log").write_text("placed the item\n")
    (job / "server").mkdir(parents=True, exist_ok=True)
    (job / "server" / "result.json").write_text(json.dumps({"success": success, "error": server_error}))
    return job


def test_infrastructure_failures_are_told_apart_from_oracle_failures(tmp_path):
    assert feasible.infra_failure(_oracle_job(tmp_path, 0, log=False))
    assert feasible.infra_failure(_oracle_job(
        tmp_path, 1, server_error="open failed: RuntimeError: vk::PhysicalDevice::createDeviceUnique: ErrorDeviceLost"))
    assert feasible.infra_failure(_oracle_job(tmp_path, 2)) is None          # the oracle ran and failed


def test_an_infrastructure_failure_is_retried_and_never_rejects_the_seed(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    path = seeds / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1], "rejected": {}}}))
    monkeypatch.setattr(feasible, "SEEDS_DIR", seeds)
    calls = []

    def run_oracle(task, tier, seed, gpu, out):
        calls.append(seed)
        if seed == 0:
            return False, _oracle_job(tmp_path, seed, log=False)              # every attempt dies of infrastructure
        ok = calls.count(1) >= 2                                              # seed 1: infra once, then solved
        return ok, _oracle_job(tmp_path, seed, log=ok)

    monkeypatch.setattr(feasible, "run_oracle", run_oracle)
    monkeypatch.setattr(feasible, "_more_seeds", lambda *a, **k: None)
    feasible.validate("t", "easy", need=1, gpu="2", out=tmp_path / "jobs", max_rounds=1)
    easy = json.loads(path.read_text())["easy"]
    assert calls.count(0) == 1 + feasible.INFRA_RETRIES and calls.count(1) == 2
    assert easy["dev"] == [0, 1] and easy["rejected"] == {}
    assert easy["feasible"] == {"1": "solved"}


def test_a_crashed_seed_search_ends_the_rounds_without_raising(tmp_path, monkeypatch):
    import subprocess

    seeds = tmp_path / "seeds"
    seeds.mkdir()
    (seeds / "t.json").write_text(json.dumps({"easy": {"dev": [], "rejected": {}}}))
    monkeypatch.setattr(feasible, "SEEDS_DIR", seeds)

    def crash(*a, **k):
        raise subprocess.CalledProcessError(134, ["seeds"])

    monkeypatch.setattr(feasible, "_more_seeds", crash)
    record = feasible.validate("t", "easy", need=3, gpu="2", out=tmp_path / "jobs", max_rounds=3)
    assert record["dev"] == []


def test_recheck_runs_the_oracle_again_on_seeds_that_already_have_a_verdict(tmp_path, monkeypatch):
    # after an oracle or predicate change the old verdicts say nothing: --recheck runs every dev seed again
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    path = seeds / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1], "rejected": {},
                                         "feasible": {"0": "solved", "1": "solved"}}}))
    monkeypatch.setattr(feasible, "SEEDS_DIR", seeds)
    calls = []

    def run_oracle(task, tier, seed, gpu, out):
        calls.append(seed)
        return seed == 0, _oracle_job(tmp_path, seed, log=True)              # seed 1 no longer solves

    monkeypatch.setattr(feasible, "run_oracle", run_oracle)
    monkeypatch.setattr(feasible, "_more_seeds", lambda *a, **k: None)
    feasible.validate("t", "easy", need=1, gpu="2", out=tmp_path / "jobs", max_rounds=1)
    assert calls == []                                                        # by default old verdicts stand
    feasible.validate("t", "easy", need=1, gpu="2", out=tmp_path / "jobs", max_rounds=1, recheck=True)
    easy = json.loads(path.read_text())["easy"]
    assert calls == [0, 1]
    assert easy["dev"] == [0] and easy["feasible"] == {"0": "solved"}
    assert easy["rejected"]["1"].startswith("infeasible")


def test_the_cli_passes_recheck_through(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(feasible, "validate", lambda *a, **k: got.update(k) or {"dev": [], "feasible": {}})
    feasible.main(["--task", "t", "--tier", "easy", "--record", "--recheck", "--out", str(tmp_path)])
    assert got.get("recheck") is True


def test_oracle_jobs_run_at_the_validation_pace_from_the_environment(tmp_path, monkeypatch):
    # a scripted oracle calls no model, so validation may run faster than real time (DAPM_VALIDATE_RTF)
    seen = {}

    class Compare:
        ROOT = tmp_path

        @staticmethod
        def run_job(job, gpu, args):
            seen["rtf"] = args.rtf
            return {"success": True}

        @staticmethod
        def job_name(job):
            return "j"

    monkeypatch.setattr(feasible, "_compare", lambda: Compare)
    monkeypatch.delenv("DAPM_VALIDATE_RTF", raising=False)
    feasible.run_oracle("t", "easy", 0, "1", tmp_path)
    assert seen["rtf"] == 1.0
    monkeypatch.setenv("DAPM_VALIDATE_RTF", "3")
    feasible.run_oracle("t", "easy", 0, "1", tmp_path)
    assert seen["rtf"] == 3.0
