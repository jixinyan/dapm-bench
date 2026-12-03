"""The seed files are written by several jobs at once: update_record serialises the read-modify-write."""

import json
import multiprocessing

from dapm_bench.validate import feasible, seeds


def _append(args):
    path, i = args
    seeds.update_record(path, lambda d: d.setdefault("log", []).append(i))


def test_update_record_keeps_keys_another_writer_added_between_calls(tmp_path):
    path = tmp_path / "t.json"
    seeds.update_record(path, lambda d: d.update(easy={"dev": [0]}))
    path.write_text(json.dumps({"easy": {"dev": [0]}, "hard": {"dev": [7]}}))     # another writer
    out = seeds.update_record(path, lambda d: d["easy"].update(feasible={"0": "solved"}))
    assert json.loads(path.read_text()) == {"easy": {"dev": [0], "feasible": {"0": "solved"}}, "hard": {"dev": [7]}}
    assert out["hard"] == {"dev": [7]}


def test_parallel_writers_lose_no_update(tmp_path):
    path = tmp_path / "t.json"
    n = 16
    with multiprocessing.Pool(8) as pool:
        pool.map(_append, [(path, i) for i in range(n)])
    assert sorted(json.loads(path.read_text())["log"]) == list(range(n))


def test_feasible_validate_keeps_a_tier_another_job_wrote_during_the_oracle(tmp_path, monkeypatch):
    monkeypatch.setattr(feasible, "SEEDS_DIR", tmp_path)
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"easy": {"dev": [0, 1], "rejected": {}}}))

    def fake_oracle(task, tier, seed, gpu, out):
        seeds.update_record(path, lambda d: d.setdefault("hard", {"dev": [9], "rejected": {}}))   # other job's tier
        return True, tmp_path

    monkeypatch.setattr(feasible, "run_oracle", fake_oracle)
    rec = feasible.validate("t", "easy", need=2, gpu="0", out=tmp_path)
    data = json.loads(path.read_text())
    assert data["hard"] == {"dev": [9], "rejected": {}}
    assert set(data["easy"]["feasible"]) == {"0", "1"} and rec["dev"] == [0, 1]


def test_drop_rechecked_moves_failed_seeds_and_keeps_the_other_tier(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({
        "easy": {"dev": [0, 1, 2], "rejected": {}, "recheck": {"0": "ok", "1": "key visible 97 px", "2": "ok"},
                 "feasible": {"0": "solved", "1": "solved"}},
        "hard": {"dev": [5], "rejected": {}}}))
    moved = seeds.drop_rechecked("t", "easy", out_path=path)
    data = json.loads(path.read_text())
    assert moved == [1]
    assert data["easy"]["dev"] == [0, 2]
    assert data["easy"]["rejected"] == {"1": "recheck: key visible 97 px"}
    assert "1" not in data["easy"]["recheck"] and "1" not in data["easy"]["feasible"]
    assert data["hard"] == {"dev": [5], "rejected": {}}
