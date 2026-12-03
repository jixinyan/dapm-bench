"""Per-candidate build checks (dapm_bench/validate/instances.py) on a fake world, and the GPU slots."""

from types import SimpleNamespace

import os
import numpy as np
import pytest

from dapm_bench.validate import gpus, instances
from dapm_bench.validate.instances import build_check, embed_image


class FakeWorld:
    def __init__(self, open_raises=None, sha="sha", start_codes=(), measured=None):
        self.open_raises = open_raises
        self.env = SimpleNamespace(draft=SimpleNamespace(sha=lambda: sha), start_codes=lambda: list(start_codes),
                                   measured=lambda: dict(measured or {"tray_id": 1}))

    def open_task(self, task, seed, tier):
        if self.open_raises:
            raise self.open_raises

    def start(self, mode, rtf):
        pass


@pytest.fixture(autouse=True)
def _no_render(monkeypatch):
    monkeypatch.setattr(instances, "check_episode", lambda w: (True, "ok"))
    monkeypatch.setattr(instances, "head_rgb", lambda w: np.full((480, 640, 3), 100, np.uint8))


@pytest.mark.parametrize("exc, code, infra", [
    (type("UnstableError", (Exception,), {})("x"), "unstable", False),
    (type("UnStableError", (Exception,), {})("Objects is unstable in seed(3)"), "unstable", False),   # RoboTwin's
    (RuntimeError("vk::Queue::submit: ErrorDeviceLost"), "infra", True),
    (ValueError("bad"), "build_error: ValueError: bad", False)])
def test_build_check_classifies_open_failures(exc, code, infra):
    v = build_check(FakeWorld(open_raises=exc), "T", "easy", 0, "sha")
    assert (v.ok, v.code, v.infra) == (False, code, infra)


def test_build_check_order(monkeypatch):
    assert build_check(FakeWorld(sha="other"), "T", "easy", 0, "sha").code == "draft_mismatch"
    assert build_check(FakeWorld(start_codes=["goal_at_start"]), "T", "easy", 0, "sha").code == "goal_at_start"
    monkeypatch.setattr(instances, "check_episode", lambda w: (False, "passive:head=120"))
    assert build_check(FakeWorld(), "T", "easy", 0, "sha").code == "passive:head=120"


def test_a_passing_candidate_carries_its_embedding_and_measures():
    v = build_check(FakeWorld(measured={"tray_id": 3}), "T", "easy", 0, "sha")
    assert v.ok and v.measured == {"tray_id": 3} and len(v.embedding) == 32 * 24


def test_embedding_is_centred_and_unit_length():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, 320:] = 255
    e = np.asarray(embed_image(img))
    assert e.shape == (768,) and abs(e.mean()) < 1e-6 and abs(np.linalg.norm(e) - 1) < 1e-6
    assert np.allclose(embed_image(np.full((480, 640, 3), 7, np.uint8)), 0.0)


def test_pick_gpu_skips_avoided_and_full_cards(monkeypatch):
    monkeypatch.setattr(gpus, "free_mb", lambda: {"1": 4000, "2": 40000, "3": 9000, "4": 12000, "5": 40000,
                                                  "6": 40000, "7": 40000, "0": 30000})
    monkeypatch.setattr(gpus, "FORBIDDEN", ("2",))
    assert gpus.pick_gpu(candidates=("0", "1", "3", "4", "7")) == "7"   # the emptiest allowed card
    assert gpus.pick_gpu(candidates=("2",)) is None                 # an avoided card, never
    assert gpus.pick_gpu(candidates=("0", "3")) == "0"
    assert gpus.pick_gpu(candidates=("1",)) is None                 # too full


def test_cards_come_from_the_environment_when_set(monkeypatch):
    monkeypatch.setattr(gpus, "FORBIDDEN", ("2",))
    assert gpus.candidates_from("0, 3,2") == ("0", "3")             # the avoided card dropped
    assert gpus.candidates_from(None) == gpus.CANDIDATES


def test_job_slot_admits_two(tmp_path):
    with gpus.job_slot(2, tmp_path, poll_s=0.01, gpu_picker=lambda: "3"), \
         gpus.job_slot(2, tmp_path, poll_s=0.01, gpu_picker=lambda: "3"):
        with pytest.raises(TimeoutError):
            with gpus.job_slot(2, tmp_path, poll_s=0.01, timeout_s=0.05, gpu_picker=lambda: "3"):
                pass
    with gpus.job_slot(2, tmp_path, poll_s=0.01, gpu_picker=lambda: "4") as card:
        assert card == "4"


def test_job_slot_serves_waiters_in_turn(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    older = queue / f"{1:020d}-{os.getppid()}"          # a live process waiting since before us
    older.touch()
    with pytest.raises(TimeoutError):
        with gpus.job_slot(2, tmp_path, poll_s=0.01, timeout_s=0.05, gpu_picker=lambda: "3"):
            pass
    older.unlink()
    (queue / f"{2:020d}-{2 ** 22 + 12345}").touch()      # a ticket whose process is gone counts for nothing
    with gpus.job_slot(2, tmp_path, poll_s=0.01, timeout_s=0.5, gpu_picker=lambda: "3") as card:
        assert card == "3"
    assert [t.name for t in queue.iterdir()] == []      # our ticket went, the dead one was swept


def test_job_slot_waits_for_a_card(tmp_path):
    cards = iter([None, None, "1"])
    with gpus.job_slot(2, tmp_path, poll_s=0.01, gpu_picker=lambda: next(cards)) as card:
        assert card == "1"


def test_revalidation_keeps_passing_seeds_and_clears_old_verdicts():
    rec = {"dev": [0, 1001, 2002], "rejected": {"5": "unstable"}, "feasible": {"0": "solved", "1001": "solved"},
           "deletion": {"0": {"ok": False, "why": "x"}}, "recheck": {"0": "ok"}, "timing": {"0": 50.0},
           "template_version": "0.1.0", "draft_sha": {"0": "a", "1001": "b", "2002": "c"},
           "strata": {"0": {}, "1001": {}, "2002": {}}, "measured": {"0": {}, "1001": {}, "2002": {}}}
    verdicts = {0: instances.Verdict(True, embedding=[0.5], measured={"x": 1}),
                1001: instances.Verdict(False, "goal_at_start"),
                2002: instances.Verdict(False, "infra", infra=True)}
    instances.apply_revalidation(rec, verdicts, {0: "new", 1001: "n1", 2002: "n2"}, "0.2.0")
    assert rec["dev"] == [0] and rec["rejected"] == {"5": "unstable", "1001": "revalidate: goal_at_start"}
    assert not any(k in rec for k in ("feasible", "deletion", "recheck", "timing"))
    assert rec["draft_sha"] == {"0": "new"} and rec["embedding"] == {"0": [0.5]} and rec["measured"] == {"0": {"x": 1}}
    assert set(rec["strata"]) == {"0"} and rec["template_version"] == "0.2.0"
    rec.update(blind={"fixed_pull": {"runs": 1, "solved": 1, "seeds": {"0": True}}}, oracle_sha={"0": "abc"})
    instances.apply_revalidation(rec, {0: instances.Verdict(True, embedding=[0.5], measured={"x": 1})}, {0: "new"},
                                 "0.3.0")
    assert "blind" not in rec and "oracle_sha" not in rec          # a seed number now names another scene
