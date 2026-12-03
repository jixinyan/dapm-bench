"""The validation driver (dapm_bench/validate/pipeline.py) with the simulator stubbed out."""

import contextlib
import json
import sys
from pathlib import Path

import pytest

from dapm_bench.core import registry
from dapm_bench.validate import feasible, pipeline

FIXTURES = Path(__file__).resolve().parent / "core" / "fixtures"
TRAY = "T94_fixture_tray.plate"


@pytest.fixture
def tmp_seeds(tmp_path, monkeypatch):
    monkeypatch.setenv("DAPM_TEMPLATES_DIR", str(FIXTURES))
    registry.templates.cache_clear()
    monkeypatch.setattr(pipeline, "SEEDS_DIR", tmp_path)
    monkeypatch.setattr(pipeline.gpus, "job_slot", lambda *a, **k: contextlib.nullcontext("3"))
    imported = "dapm_bench.tasks" in sys.modules
    yield tmp_path
    registry.templates.cache_clear()
    if not imported:          # its CAPABILITY was read from the fixture templates: let the next import read the real ones
        sys.modules.pop("dapm_bench.tasks", None)


def read_record(d, task=TRAY):
    return json.loads((Path(d) / f"{task}.json").read_text())


def write_record(d, task, **tier):
    (Path(d) / f"{task}.json").write_text(json.dumps({"easy": tier, "hard": tier}))


def _job(tmp_path, ok, t=88.5):
    job = tmp_path / f"job{ok}{t}"
    (job / "server").mkdir(parents=True, exist_ok=True)
    (job / "server" / "result.json").write_text(json.dumps({"success": ok, "success_time_s": t if ok else None}))
    (job / "server" / "trace.jsonl").write_text(json.dumps({"t": 1.0, "stages": {"disturbed": True}}) + "\n")
    return job


def stub_oracle(monkeypatch, outcomes, tmp_path):
    def run(task, tier, seed, gpu, out, job_timeout_s=1500.0):
        ok, kind = next(outcomes)
        job = _job(tmp_path, ok)
        if kind == "infra":
            (job / "infra").write_text("1")
        return ok, job
    monkeypatch.setattr(feasible, "run_oracle", run)
    monkeypatch.setattr(feasible, "infra_failure", lambda job: "vk::ErrorDeviceLost" if (job / "infra").exists()
                        else None)
    monkeypatch.setattr(feasible, "_why", lambda job: "missed the grasp")


def test_v7_retries_machine_faults_and_never_rejects_for_them(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000, 4000])
    stub_oracle(monkeypatch, iter([(False, "infra"), (False, "infra"), (True, None)]), tmp_seeds)
    pipeline.v7(TRAY, "easy", [3000], gpu="3", out=tmp_seeds)
    rec = read_record(tmp_seeds)["easy"]
    assert rec["feasible"] == {"3000": "solved"} and rec["timing"] == {"3000": 88.5}
    stub_oracle(monkeypatch, iter([(False, "infra")] * 3), tmp_seeds)
    pipeline.v7(TRAY, "easy", [4000], gpu="3", out=tmp_seeds)
    rec = read_record(tmp_seeds)["easy"]
    assert "4000" not in rec.get("feasible", {}) and "4000" not in rec.get("rejected", {}) and 4000 in rec["dev"]


def test_v7_rejects_an_unsolved_seed(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000])
    stub_oracle(monkeypatch, iter([(False, None)]), tmp_seeds)
    pipeline.v7(TRAY, "easy", [3000], gpu="3", out=tmp_seeds)
    rec = read_record(tmp_seeds)["easy"]
    assert rec["dev"] == [] and rec["rejected"]["3000"] == "infeasible: missed the grasp"


def test_run_orders_the_stages(monkeypatch, tmp_seeds):
    calls = []

    def instances(task, tier, need, gpu):
        calls.append(("instances", tier))
        write_record(tmp_seeds, task, dev=[0, 1001, 2002], template_version="0.0.1")
        return 0

    monkeypatch.setattr(pipeline, "instances", instances)
    monkeypatch.setattr(pipeline, "v7", lambda task, tier, seeds, gpu, out: (
        calls.append(("oracle", tuple(seeds))),
        pipeline.update_record(tmp_seeds / f"{task}.json", lambda d: d[tier].setdefault("feasible", {}).update(
            {str(s): "solved" for s in seeds}))))
    monkeypatch.setattr(pipeline, "recheck", lambda task, tier, gpu: calls.append(("recheck", tier)))
    monkeypatch.setattr(feasible, "deletion", lambda task, tier, gpu, out, seeds=None: calls.append(("deletion", tier)))
    monkeypatch.setattr(pipeline, "blind", lambda task, tier, seeds, gpu, out: calls.append(("blind", tuple(seeds))))
    monkeypatch.setattr(pipeline, "write_manifests", lambda area, tier, set_, rec, **k: calls.append(("manifests", tier)))
    pipeline.run(TRAY, tiers=("easy",), need=3, out=tmp_seeds)
    assert [c[0] for c in calls] == ["instances", "oracle", "oracle", "oracle", "deletion", "blind", "manifests"]
    assert calls[-2] == ("blind", (0, 1001, 2002))


def test_status_flags_an_old_template_version(tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], feasible={"0": "solved", "1001": "solved", "2002": "solved"},
                 deletion={s: {"ok": False, "why": "x"} for s in ("0", "1001", "2002")}, template_version="0.0.9")
    row = pipeline.template_status([TRAY])[0]
    assert row["checks"]["version"] is False and not row["ready"] and row["checks"]["deletion"] is True
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], feasible={"0": "solved", "1001": "solved", "2002": "solved"},
                 deletion={s: {"ok": False, "why": "x"} for s in ("0", "1001", "2002")}, template_version="0.0.1")
    row = pipeline.template_status([TRAY])[0]
    assert row["missing"] == ["blind"]                       # P4: no blind-policy runs recorded yet
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], feasible={"0": "solved", "1001": "solved", "2002": "solved"},
                 deletion={s: {"ok": False, "why": "x"} for s in ("0", "1001", "2002")}, template_version="0.0.1",
                 blind={"fixed_pull": {"runs": 3, "solved": 0}})
    assert pipeline.template_status([TRAY])[0]["ready"]


def test_compare_reads_the_demo_task_from_its_own_checkout(tmp_seeds, tmp_path):
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], feasible={"0": "solved", "1001": "solved", "2002": "solved"},
                 deletion={s: {"ok": False, "why": "x"} for s in ("0", "1001", "2002")}, template_version="0.0.1",
                 blind={"fixed_pull": {"runs": 3, "solved": 0}})
    demo_seeds, demo_tasks = tmp_path / "dseeds", tmp_path / "dtasks"
    demo_seeds.mkdir(), demo_tasks.mkdir()
    write_record(demo_seeds, "pull_tray_retrieve", dev=[1, 2, 3], feasible={"1": "solved", "2": "solved", "3": "solved"},
                 deletion={s: {"ok": False, "why": "x"} for s in ("1", "2", "3")})
    (demo_tasks / "pull_tray_retrieve.py").write_text(
        'class pull_tray_retrieve:\n    name = "pull_tray_retrieve"\n    goal = "on(object, plate) ∧ released"\n'
        '    passive_check = False\n')
    rows = pipeline.compare_ports({TRAY: "pull_tray_retrieve"}, demo_seeds_dir=demo_seeds, demo_tasks_dir=demo_tasks)
    assert [r["same"] for r in rows] == [True, True] and rows[0]["demo"]["ready"] and rows[0]["port"]["ready"]


def test_run_revalidates_an_old_record_first(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], template_version="0.0.0")
    calls = []

    def revalidate(task, tier, gpu):
        calls.append("revalidate")
        pipeline.update_record(tmp_seeds / f"{task}.json", lambda d: d[tier].update(template_version="0.0.1"))

    monkeypatch.setattr(pipeline, "revalidate", revalidate)
    monkeypatch.setattr(pipeline, "instances", lambda *a: calls.append("instances") or 0)
    monkeypatch.setattr(pipeline, "v7", lambda task, tier, seeds, gpu, out: (
        calls.append("oracle"),
        pipeline.update_record(tmp_seeds / f"{task}.json", lambda d: d[tier].setdefault("feasible", {}).update(
            {str(s): "solved" for s in seeds}))))
    monkeypatch.setattr(feasible, "deletion", lambda *a, **k: calls.append("deletion"))
    monkeypatch.setattr(pipeline, "blind", lambda *a: calls.append("blind"))
    monkeypatch.setattr(pipeline, "write_manifests", lambda *a, **k: calls.append("manifests"))
    pipeline.run(TRAY, tiers=("easy",), need=3, out=tmp_seeds)
    assert calls == ["revalidate", "oracle", "oracle", "oracle", "deletion", "blind", "manifests"]


def test_a_verdict_under_an_older_oracle_is_rerun(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000, 4000], feasible={"3000": "solved", "4000": "solved"},
                 oracle_sha={"3000": "old", "4000": pipeline.oracle_sha(TRAY)}, template_version="0.0.1")
    seen = []
    monkeypatch.setattr(pipeline, "instances", lambda *a: 0)
    monkeypatch.setattr(pipeline, "v7", lambda task, tier, seeds, gpu, out: seen.extend(seeds))
    monkeypatch.setattr(feasible, "deletion", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "blind", lambda *a: None)
    monkeypatch.setattr(pipeline, "write_manifests", lambda *a, **k: None)
    pipeline.run(TRAY, tiers=("easy",), need=2, out=tmp_seeds, max_rounds=1)
    assert seen == [3000]


def test_a_v7_rerun_under_a_new_oracle_drops_the_seeds_deletion_verdict(monkeypatch, tmp_seeds):
    frozen = {"ok": False, "why": "missed"}
    write_record(tmp_seeds, TRAY, dev=[3000, 4000], feasible={"3000": "solved"},
                 oracle_sha={"3000": "older"}, deletion={"3000": frozen, "4000": frozen})
    stub_oracle(monkeypatch, iter([(True, None), (True, None)]), tmp_seeds)
    pipeline.v7(TRAY, "easy", [3000, 4000], gpu="3", out=tmp_seeds)
    rec = read_record(tmp_seeds)["easy"]
    assert rec["deletion"] == {"4000": frozen}      # 3000's frozen run was the old oracle's; 4000 had no V7 sha


def test_v7_records_the_oracle_it_ran(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000])
    stub_oracle(monkeypatch, iter([(True, None)]), tmp_seeds)
    pipeline.v7(TRAY, "easy", [3000], gpu="3", out=tmp_seeds)
    assert read_record(tmp_seeds)["easy"]["oracle_sha"] == {"3000": pipeline.oracle_sha(TRAY)}


def test_blind_runs_each_policy_on_the_solved_seeds_and_records_its_rate(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000, 4000], feasible={"3000": "solved", "4000": "solved"})
    outcomes, ran = iter([(False, None), (False, "infra"), (True, None)]), []

    def run_blind(task, tier, seed, settings, gpu, out):
        ok, kind = next(outcomes)
        ran.append((seed, settings["policy"]))
        job = _job(tmp_seeds, ok, t=len(ran))
        if kind == "infra":
            (job / "infra").write_text("1")
        return ok, job

    monkeypatch.setattr(pipeline, "run_blind", run_blind)
    monkeypatch.setattr(feasible, "infra_failure", lambda job: "vk::ErrorDeviceLost" if (job / "infra").exists()
                        else None)
    pipeline.blind(TRAY, "easy", [3000, 4000], gpu="3", out=tmp_seeds)
    assert ran == [(3000, "fixed_pull"), (4000, "fixed_pull"), (4000, "fixed_pull")]   # a machine fault: once more
    entry = read_record(tmp_seeds)["easy"]["blind"]["fixed_pull"]
    assert entry["seeds"] == {"3000": False, "4000": True} and (entry["runs"], entry["solved"]) == (2, 1)
    assert entry["oracle_sha"] == pipeline.oracle_sha(TRAY) and entry["settings"] == {"policy": "fixed_pull"}


def test_blind_todo_skips_seeds_with_a_current_verdict(tmp_seeds):
    sha = pipeline.oracle_sha(TRAY)
    rec = {"dev": [1, 2, 3], "feasible": {"1": "solved", "2": "solved", "3": "solved"},
           "blind": {"fixed_pull": {"seeds": {"1": False, "2": True}, "oracle_sha": sha}}}
    assert pipeline.blind_todo(TRAY, "easy", rec) == [3]
    rec["blind"]["fixed_pull"]["oracle_sha"] = "older"
    assert pipeline.blind_todo(TRAY, "easy", rec) == [1, 2, 3]


def test_blind_reruns_only_the_policies_a_seed_lacks(monkeypatch, tmp_seeds):
    sha = pipeline.oracle_sha(TRAY)
    write_record(tmp_seeds, TRAY, dev=[1, 2], feasible={"1": "solved", "2": "solved"},
                 blind={"place_0": {"seeds": {"1": False, "2": True}, "oracle_sha": sha},
                        "place_1": {"seeds": {"1": False}, "oracle_sha": sha}})
    policies = {"place_0": {"policy": "place", "place": 0}, "place_1": {"policy": "place", "place": 1}}
    monkeypatch.setattr(pipeline, "_policies", lambda task, tier: policies)
    ran = []

    def run_blind(task, tier, seed, settings, gpu, out):
        ran.append((seed, settings["place"]))
        return True, _job(tmp_seeds, True, t=len(ran))

    monkeypatch.setattr(pipeline, "run_blind", run_blind)
    pipeline.blind(TRAY, "easy", [1, 2], gpu="3", out=tmp_seeds)
    assert ran == [(2, 1)]                                   # place_0 has both seeds, place_1 lacked seed 2
    entry = read_record(tmp_seeds)["easy"]["blind"]
    assert entry["place_0"]["seeds"] == {"1": False, "2": True}
    assert entry["place_1"]["seeds"] == {"1": False, "2": True} and entry["place_1"]["runs"] == 2


def test_blind_todo_is_empty_when_an_analytic_risk_already_fails_the_check(tmp_seeds, monkeypatch):
    rec = {"dev": [1], "feasible": {"1": "solved"}}
    monkeypatch.setattr(pipeline, "blind_risks", lambda area, tier, variant=None: {"guess_rate": 1 / 3})
    assert pipeline.blind_todo(TRAY, "easy", rec) == []


def _trace(job, **stages):
    (job / "server" / "trace.jsonl").write_text(json.dumps({"t": 1.0, "stages": stages}) + "\n")


def test_v7_rejects_a_p4_solve_that_never_caused_its_change(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[3000, 4000])
    jobs = iter([("disturbed", False), ("disturbed", True)])

    def run(task, tier, seed, gpu, out, job_timeout_s=1500.0):
        job = _job(tmp_seeds, True, t=seed)
        name, value = next(jobs)
        _trace(job, **{name: value, "grasped": True, "placed": True})
        return True, job

    monkeypatch.setattr(feasible, "run_oracle", run)
    monkeypatch.setattr(feasible, "infra_failure", lambda job: None)
    pipeline.v7(TRAY, "easy", [3000, 4000], gpu="3", out=tmp_seeds)
    rec = read_record(tmp_seeds)["easy"]
    assert rec["dev"] == [4000] and rec["feasible"] == {"4000": "solved"}
    assert rec["rejected"]["3000"] == "infeasible: solved without disturbed"   # the pull never moved the tray


def test_run_rejects_earlier_p4_solves_whose_trace_shows_no_change(monkeypatch, tmp_seeds):
    write_record(tmp_seeds, TRAY, dev=[0, 1001, 2002], feasible={"0": "solved", "1001": "solved", "2002": "solved"},
                 template_version="0.0.1", oracle_sha={s: pipeline.oracle_sha(TRAY) for s in ("0", "1001", "2002")})
    for seed, moved in ((0, True), (1001, False), (2002, True)):
        job = pipeline.oracle_job_dir(TRAY, "easy", seed, tmp_seeds)
        (job / "server").mkdir(parents=True)
        _trace(job, disturbed=moved)
    monkeypatch.setattr(pipeline, "instances", lambda *a: 0)
    monkeypatch.setattr(pipeline, "v7", lambda *a: None)
    monkeypatch.setattr(feasible, "deletion", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "blind", lambda *a: None)
    monkeypatch.setattr(pipeline, "write_manifests", lambda *a, **k: None)
    pipeline.run(TRAY, tiers=("easy",), need=2, out=tmp_seeds, max_rounds=1)
    rec = read_record(tmp_seeds)["easy"]
    assert rec["dev"] == [0, 2002] and rec["rejected"]["1001"] == "infeasible: solved without disturbed"


def test_run_hands_the_tiers_unmet_checks_to_the_manifests(monkeypatch, tmp_seeds):
    sha = pipeline.oracle_sha(TRAY)
    seeds = {"3000": "solved", "4000": "solved", "5000": "solved"}
    write_record(tmp_seeds, TRAY, dev=[3000, 4000, 5000], feasible=seeds, template_version="0.0.1",
                 deletion={s: {"ok": s != "5000", "why": ""} for s in seeds},           # frozen solves 2/3
                 blind={"fixed_pull": {"seeds": {s: False for s in seeds}, "runs": 3, "solved": 0, "oracle_sha": sha}})
    for name in ("instances", "v7", "blind"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: 0)
    monkeypatch.setattr(feasible, "deletion", lambda *a, **k: None)
    got = {}
    monkeypatch.setattr(pipeline, "write_manifests", lambda area, tier, set_, rec, unmet=(): got.update({tier: unmet}))
    pipeline.run(TRAY, tiers=("easy",), need=3, out=tmp_seeds)
    assert "deletion" in got["easy"] and "blind" not in got["easy"]


def test_manifests_rewrites_every_tier_from_its_record_without_a_sim(monkeypatch, tmp_seeds):
    sha = pipeline.oracle_sha(TRAY)
    seeds = {"3000": "solved", "4000": "solved", "5000": "solved"}
    write_record(tmp_seeds, TRAY, dev=[3000, 4000, 5000], feasible=seeds, template_version="0.0.1",
                 deletion={s: {"ok": s != "5000", "why": ""} for s in seeds},
                 blind={"fixed_pull": {"seeds": {s: False for s in seeds}, "runs": 3, "solved": 0, "oracle_sha": sha}})

    def no_sim(*a, **k):
        raise AssertionError("manifests must not run the simulator")
    for name in ("instances", "v7", "blind", "recheck", "revalidate"):
        monkeypatch.setattr(pipeline, name, no_sim)
    monkeypatch.setattr(feasible, "deletion", no_sim)
    got = {}
    monkeypatch.setattr(pipeline, "write_manifests", lambda area, tier, set_, rec, unmet=(): got.update({tier: unmet}))
    assert pipeline.main(["manifests", "--tasks", TRAY]) == 0
    assert set(got) == {"easy", "hard"} and "deletion" in got["easy"] and "blind" not in got["easy"]


def test_status_names_a_template_withheld_from_the_release(monkeypatch, tmp_seeds, tmp_path):
    tpl = tmp_path / "templates"
    tpl.mkdir()
    for p in FIXTURES.glob("*.yaml"):
        text = p.read_text()
        (tpl / p.name).write_text(text + 'withheld: "redesign pending"\n' if "T94" in text else text)
    monkeypatch.setenv("DAPM_TEMPLATES_DIR", str(tpl))
    registry.templates.cache_clear()
    row = pipeline.template_status([TRAY])[0]
    assert row["withheld"] == "redesign pending"
    assert "withheld" in pipeline.template_markdown([row])


def test_drop_takes_seeds_out_of_the_dev_set_with_every_verdict(monkeypatch, tmp_seeds):
    seeds = {"3000": "solved", "4000": "solved", "5000": "solved"}
    write_record(tmp_seeds, TRAY, dev=[3000, 4000, 5000], feasible=seeds, timing={s: 80.0 for s in seeds},
                 deletion={s: {"ok": True, "why": ""} for s in seeds}, oracle_sha={s: "x" for s in seeds},
                 blind={"fixed_pull": {"seeds": {s: False for s in seeds}, "runs": 3, "solved": 0}})
    monkeypatch.setattr(pipeline, "rewrite_manifests", lambda task, tiers: None)
    assert pipeline.main(["drop", "--task", TRAY, "--tier", "easy", "--seeds", "4000",
                          "--why", "dressing named by the instruction"]) == 0
    rec = read_record(tmp_seeds)["easy"]
    assert rec["dev"] == [3000, 5000] and rec["rejected"]["4000"] == "dropped: dressing named by the instruction"
    assert all("4000" not in rec[k] for k in ("feasible", "timing", "deletion", "oracle_sha"))
    assert rec["blind"]["fixed_pull"] == {"seeds": {"3000": False, "5000": False}, "runs": 2, "solved": 0}
    assert read_record(tmp_seeds)["hard"]["dev"] == [3000, 4000, 5000]
