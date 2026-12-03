"""recheck (dapm_bench/validate/seeds.py): re-run the start-state check on the current dev seeds, record reasons."""

import json
import sys
import types

from dapm_bench.validate import seeds


class FakeTwin:
    opened: list = []

    def open_task(self, task, seed, tier):
        FakeTwin.opened.append((task, seed, tier))

    def start(self, *a, **k):
        pass

    def close(self):
        pass


def _install(monkeypatch, check):
    FakeTwin.opened = []
    fake = types.SimpleNamespace(RealtimeTwin=FakeTwin, prepare=lambda: None)
    monkeypatch.setitem(sys.modules, "dapm_bench.sim.world", fake)
    monkeypatch.setattr(seeds, "check_episode", check)


def test_recheck_writes_reasons_and_keeps_dev(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1], "rejected": {"5": "unstable"}}}))
    answers = iter([(True, "ok"), (False, "passive:head=97")])
    _install(monkeypatch, lambda world: next(answers))
    out = seeds.recheck("t", "easy", out_path=path)
    assert out == {"0": "ok", "1": "passive:head=97"}
    rec = json.loads(path.read_text())["easy"]
    assert rec["recheck"] == {"0": "ok", "1": "passive:head=97"}
    assert rec["dev"] == [0, 1] and rec["rejected"] == {"5": "unstable"}
    assert [o[1] for o in FakeTwin.opened] == [0, 1]


def test_recheck_keeps_concurrent_writes(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0], "rejected": {}}, "hard": {"dev": [2], "rejected": {}}}))

    def check(world):
        data = json.loads(path.read_text())
        data["easy"]["deletion"] = {"0": {"ok": False, "why": "x"}}
        data["hard"]["feasible"] = {"2": "solved"}
        path.write_text(json.dumps(data))
        return True, "ok"

    _install(monkeypatch, check)
    seeds.recheck("t", "easy", out_path=path)
    data = json.loads(path.read_text())
    assert data["easy"]["deletion"] == {"0": {"ok": False, "why": "x"}}
    assert data["easy"]["recheck"] == {"0": "ok"}
    assert data["hard"]["feasible"] == {"2": "solved"}


def test_validate_merge_keeps_keys_written_during_the_run(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0], "rejected": {}, "feasible": {"0": "solved"}}}))

    class Twin(FakeTwin):
        def open_task(self, task, seed, tier):
            data = json.loads(path.read_text())
            data["easy"]["deletion"] = {"0": {"ok": False, "why": "x"}}
            path.write_text(json.dumps(data))

    fake = types.SimpleNamespace(RealtimeTwin=Twin, prepare=lambda: None)
    monkeypatch.setitem(sys.modules, "dapm_bench.sim.world", fake)
    monkeypatch.setattr(seeds, "check_episode", lambda w: (True, "ok"))
    seeds.validate("t", "easy", start=0, tries=5, need=3, out_path=path, merge=True)
    rec = json.loads(path.read_text())["easy"]
    assert rec["dev"] == [0, 1, 2]
    assert rec["feasible"] == {"0": "solved"} and rec["deletion"] == {"0": {"ok": False, "why": "x"}}


def test_writes_are_atomic(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0], "rejected": {}}}))
    calls = []
    real = seeds.os.replace
    monkeypatch.setattr(seeds.os, "replace", lambda a, b: (calls.append((str(a), str(b))), real(a, b))[1])
    _install(monkeypatch, lambda w: (True, "ok"))
    seeds.recheck("t", "easy", out_path=path)
    seeds.validate("t", "easy", need=2, out_path=path, merge=True)
    assert len(calls) == 2 and all(b == str(path) and a != b for a, b in calls)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.json", "t.json.lock"]   # no temp file left; the lock stays


def test_a_gpu_fault_during_a_recheck_says_nothing_about_the_seed(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1, 2], "rejected": {}}}))

    def check(world):
        seed = FakeTwin.opened[-1][1]
        if seed == 1:
            raise RuntimeError("vk::PhysicalDevice::createDeviceUnique: ErrorInitializationFailed")
        if seed == 2:
            raise RuntimeError("CUDA error: the launch timed out and was terminated")
        return True, "ok"

    _install(monkeypatch, check)
    out = seeds.recheck("t", "easy", out_path=path)
    assert out == {"0": "ok"}                                # seeds 1 and 2 stay unchecked, to be rechecked later
    assert seeds.drop_rechecked("t", "easy", out_path=path) == []
    assert json.loads(path.read_text())["easy"]["dev"] == [0, 1, 2]


class FaultyTwin(FakeTwin):
    faults: set = set()

    def open_task(self, task, seed, tier):
        FakeTwin.opened.append((task, seed, tier))
        if seed in FaultyTwin.faults:
            raise RuntimeError("vk::PhysicalDevice::createDeviceUnique: ErrorDeviceLost")


def _install_faulty(monkeypatch, faults):
    FakeTwin.opened = []
    FaultyTwin.faults = set(faults)
    fake = types.SimpleNamespace(RealtimeTwin=FaultyTwin, prepare=lambda: None)
    monkeypatch.setitem(sys.modules, "dapm_bench.sim.world", fake)
    monkeypatch.setattr(seeds, "check_episode", lambda world: (True, "ok"))


def test_the_seed_search_does_not_reject_seeds_for_a_gpu_fault(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    _install_faulty(monkeypatch, faults={1})
    rec = seeds.validate("t", "easy", start=0, tries=10, need=3, out_path=path)
    assert rec["dev"] == [0, 2, 3] and rec["rejected"] == {}


def test_the_seed_search_stops_on_a_broken_gpu_and_keeps_what_it_found(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    _install_faulty(monkeypatch, faults=set(range(1, 40)))
    rec = seeds.validate("t", "easy", start=0, tries=40, need=3, out_path=path)
    assert rec["dev"] == [0] and rec["rejected"] == {}
    assert len(FakeTwin.opened) == 1 + seeds.MAX_INFRA_IN_A_ROW


class UnStableError(Exception):
    """RoboTwin's own spelling of its stability check's exception."""


class UnstableTwin(FakeTwin):
    def open_task(self, task, seed, tier):
        FakeTwin.opened.append((task, seed, tier))
        if seed == 1:
            raise UnStableError("objects moved after settling")


def test_robotwins_unstable_seeds_are_recorded_as_unstable(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    FakeTwin.opened = []
    monkeypatch.setitem(sys.modules, "dapm_bench.sim.world",
                        types.SimpleNamespace(RealtimeTwin=UnstableTwin, prepare=lambda: None))
    monkeypatch.setattr(seeds, "check_episode", lambda world: (True, "ok"))
    rec = seeds.validate("t", "easy", start=0, tries=5, need=2, out_path=path)
    assert rec["rejected"] == {"1": "unstable"}
    path.write_text(json.dumps({"easy": {"dev": [1], "rejected": {}}}))
    assert seeds.recheck("t", "easy", out_path=path) == {"1": "unstable"}


def test_a_merged_search_counts_only_seeds_it_has_not_tried(tmp_path, monkeypatch):
    """Seeds the record already holds (dev or rejected) are skipped without using up ``tries``: a sweep that
    re-runs ``seeds --merge`` after a first pass rejected seeds 0-39 goes on to 40 and beyond, not stuck."""
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 35],
                                         "rejected": {str(s): "passive:head=99" for s in range(40) if s not in (0, 35)}}}))
    _install(monkeypatch, lambda w: (True, "ok"))
    seeds.validate("t", "easy", tries=40, need=3, out_path=path, merge=True)
    assert [s for _, s, _ in FakeTwin.opened] == [40]
    assert json.loads(path.read_text())["easy"]["dev"] == [0, 35, 40]
