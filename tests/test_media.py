"""The showcase media tool's plan and manifest (dapm_bench/tools/media.py); no simulator."""

import json

from dapm_bench.tools import media


def test_media_plan_uses_first_dev_seed_and_skips_empty(tmp_path):
    (tmp_path / "t1.json").write_text(json.dumps({"easy": {"dev": [4, 5, 6]}, "hard": {"dev": []}}))
    plan = media.media_plan(["t1", "t2"], ["easy", "hard"], tmp_path)
    by = {(p["task"], p["tier"]): p for p in plan}
    assert by["t1", "easy"] == {"task": "t1", "tier": "easy", "seed": 4, "skip": None}
    assert by["t1", "hard"]["seed"] is None and by["t1", "hard"]["skip"]
    assert by["t2", "easy"]["seed"] is None and by["t2", "easy"]["skip"]
    assert len(plan) == 4


def test_manifest_merge_keeps_other_entries(tmp_path):
    path = tmp_path / "media.json"
    path.write_text(json.dumps({"a/easy": {"seed": 0, "video": "a_easy.mp4"}}))
    media.merge_manifest(path, "b/hard", {"seed": 1})
    media.merge_manifest(path, "a/easy", {"seed": 0, "video": "new.mp4"})   # a rerun replaces its own entry only
    data = json.loads(path.read_text())
    assert data == {"a/easy": {"seed": 0, "video": "new.mp4"}, "b/hard": {"seed": 1}}


def _writer(path, prefix):
    for i in range(50):
        media.merge_manifest(path, f"{prefix}{i}", {"i": i})


def test_merge_manifest_concurrent_writers_keep_all_entries(tmp_path):
    import multiprocessing as mp

    path = tmp_path / "media.json"
    procs = [mp.Process(target=_writer, args=(path, p)) for p in "ab"]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs)
    assert len(json.loads(path.read_text())) == 100


def test_render_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOTWIN_PY", raising=False)     # the render step raises KeyError
    monkeypatch.setattr(media, "_compare", lambda: (_ for _ in ()).throw(RuntimeError("no oracle")))
    monkeypatch.setattr(media, "_goal", lambda task: None)
    args = type("A", (), {"rtf": 1.0, "config": "x", "job_timeout_s": 1})()
    for tier in ("easy", "hard"):                         # the next entry still runs
        entry = media.make_entry({"task": "t", "tier": tier, "seed": 0}, tmp_path, "0", args)
        assert entry["error"] and "render" in entry["error"] and entry["render"] is None


def test_a_done_entry_is_redone_when_the_first_dev_seed_changed():
    item = {"task": "t", "tier": "easy", "seed": 4, "skip": None}
    done = {"seed": 4, "video": "t_easy.mp4", "render": "t_easy.png", "error": None}
    assert media.is_done(done, item)
    assert not media.is_done({**done, "seed": 2}, item)          # a recheck replaced the seed
    assert not media.is_done({**done, "error": "render failed"}, item)
    assert not media.is_done(None, item)


def test_media_plan_can_record_another_dev_seed_of_one_task_tier(tmp_path):
    # the oracle of a first dev seed may be flaky while recording; another dev seed (never a non-dev one) may be shown
    import pytest

    (tmp_path / "t1.json").write_text(json.dumps({"hard": {"dev": [1, 3, 11]}}))
    plan = media.media_plan(["t1"], ["hard"], tmp_path, seed=3)
    assert plan == [{"task": "t1", "tier": "hard", "seed": 3, "skip": None}]
    with pytest.raises(ValueError):
        media.media_plan(["t1"], ["hard"], tmp_path, seed=7)
    with pytest.raises(ValueError):
        media.media_plan(["t1", "t2"], ["hard"], tmp_path, seed=3)
