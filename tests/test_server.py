import json
import threading
from pathlib import Path

import numpy as np
import pytest

from dapm_bench.sim.server import EpisodeServer, parse_args, serve
from fakes import Client, FakeWorld


@pytest.fixture
def episode(tmp_path):
    """A running server around one FakeWorld; yields (socket path, world, out dir, thread)."""
    world = FakeWorld()
    path = str(tmp_path / "ep.sock")
    out = tmp_path / "out"
    thread = threading.Thread(target=serve, args=(path, lambda: world),
                              kwargs={"mode": "paused", "rtf": 1.0, "tier": "easy", "out_dir": out}, daemon=True)
    thread.start()
    yield path, world, out, thread
    thread.join(timeout=5)


def action(left=0.0, right=0.0):
    return np.array([left] * 6 + [1.0] + [right] * 6 + [1.0])


def test_hello_and_open_reply_with_status(episode):
    path, world, _, _ = episode
    a = Client(path)
    assert a.call("hello", module="x", log=None)["ok"]
    reply = a.call("open", task="find_in_bins", seed=3)
    assert reply["ok"] and reply["facts"]["instruction"] == "do find_in_bins"
    assert reply["status"]["step"] == 0 and "proprio" not in reply and "start" in reply
    assert world.opened == ("find_in_bins", 3, "easy") and world.started == ("paused", 1.0)
    a.close()


def test_second_open_attaches(episode):
    path, world, _, _ = episode
    a, b = Client(path), Client(path)
    fa = a.call("open", task="find_in_bins", seed=3)["facts"]
    fb = b.call("open", task="find_in_bins", seed=3)["facts"]
    assert fa == fb
    c = Client(path)
    refused = c.call("open", task="find_in_bins", seed=4)
    assert refused["ok"] is False and refused["kind"] == "refused"
    c.sock.close()
    a.close(); b.close()


def test_first_connection_owns_both(episode):
    path, world, _, _ = episode
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.call("act", action=action(0.1, 0.2))
    assert {arm for arm, _, _ in world.commands} == {"left", "right"}
    a.close()


def test_act_masked_to_claimed_arms(episode):
    path, world, _, _ = episode
    a, b = Client(path), Client(path)
    a.call("open", task="t", seed=0); b.call("open", task="t", seed=0)
    a.call("claim", arms=["left"]); b.call("claim", arms=["right"])
    world.commands.clear()
    a.call("act", action=action(0.1, 0.9))
    assert world.commands == [("left", [0.1] * 6, 1.0)]
    a.close(); b.close()


def test_act_without_arms_waits_one_step(episode):
    path, world, _, _ = episode
    a, b = Client(path), Client(path)
    a.call("open", task="t", seed=0); b.call("open", task="t", seed=0)
    a.call("claim", arms=["left", "right"])
    world.commands.clear()
    reply = b.call("act", action=action(0.5, 0.5))
    assert reply["ok"] and world.commands == [] and abs(world.sim_time - 0.2) < 1e-9
    a.close(); b.close()


def test_claim_steal_reports_lost(episode):
    path, world, _, _ = episode
    a, b = Client(path), Client(path)
    a.call("open", task="t", seed=0); b.call("open", task="t", seed=0)
    a.call("claim", arms=["left"])
    owners = b.call("claim", arms=["left"])["owners"]
    assert owners["left"] == owners["self"]
    reply = a.call("clock")
    assert reply["lost"] == ["left"] and "sim_time" in reply
    assert "lost" not in a.call("clock")  # reported once
    world.commands.clear()
    a.call("act", action=action(0.3, 0.3))
    assert world.commands == []
    a.close(); b.close()


def test_claim_replaces_the_connections_set(episode):
    path, world, _, _ = episode
    a = Client(path)
    a.call("open", task="t", seed=0)
    owners = a.call("claim", arms=["right"])["owners"]
    assert owners["left"] is None and owners["right"] == owners["self"]
    a.close()


def test_close_refcount_writes_result(episode):
    path, world, out, thread = episode
    a, b = Client(path), Client(path)
    a.call("open", task="t", seed=0); b.call("open", task="t", seed=0)
    a.close()
    assert not world.closed and not (out / "result.json").exists()
    assert b.call("clock")["ok"]
    b.close()
    thread.join(timeout=5)
    assert world.closed and not thread.is_alive()
    result = json.loads((out / "result.json").read_text())
    assert "success" in result and result["connections"] == 2
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert [e["op"] for e in events if e["op"] in ("open", "close")] == ["open", "open", "close", "close"]
    assert all("conn" in e and "t" in e for e in events)


def test_dropped_connection_counts_as_close(episode):
    path, world, out, thread = episode
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.sock.close()  # crash: no close op
    thread.join(timeout=5)
    assert world.closed and (out / "result.json").exists()


def test_ops_before_open_are_refused(episode):
    path, world, _, _ = episode
    a = Client(path)
    reply = a.call("act", action=action())
    assert reply["ok"] is False and reply["kind"] == "refused"
    a.call("open", task="t", seed=0)
    unknown = a.call("fly")
    assert unknown["ok"] is False and unknown["kind"] == "refused"
    a.close()


def test_record_frames_written(tmp_path):
    world = FakeWorld()
    path, out = str(tmp_path / "r.sock"), tmp_path / "out"
    thread = threading.Thread(target=serve, args=(path, lambda: world), daemon=True,
                              kwargs={"mode": "paused", "rtf": 1.0, "tier": "easy", "out_dir": out,
                                      "record_hz": 5.0, "record_cams": ["head"]})
    thread.start()
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.call("act", action=action(0.1, 0.1))  # 0.2 s of simulated time: one frame due at t = 0.2
    a.close()
    thread.join(timeout=5)
    assert len(list(Path(out, "frames", "head").glob("*.npz"))) >= 1


def _serve(tmp_path, world):
    path, out = str(tmp_path / "ep.sock"), tmp_path / "out"
    thread = threading.Thread(target=serve, args=(path, lambda: world),
                              kwargs={"mode": "paused", "rtf": 1.0, "tier": "easy", "out_dir": out}, daemon=True)
    thread.start()
    return path, out, thread


def test_result_written_even_if_closing_the_world_fails(tmp_path):
    world = FakeWorld()

    def broken_close():
        raise RuntimeError("renderer gone")

    world.close = broken_close
    path, out, thread = _serve(tmp_path, world)
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.close()
    thread.join(timeout=10)
    result = json.loads((out / "result.json").read_text())
    assert "renderer gone" in result["close_error"]
    assert (out / "events.jsonl").exists()


def test_a_failed_first_open_ends_the_server_with_a_result(tmp_path):
    world = FakeWorld()

    def unstable(task, seed, tier="easy"):
        raise RuntimeError("UnStableError: objects moved")

    world.open_task = unstable
    path, out, thread = _serve(tmp_path, world)
    a = Client(path)
    reply = a.call("open", task="t", seed=0)
    assert reply["ok"] is False
    a.sock.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
    result = json.loads((out / "result.json").read_text())
    assert result["success"] is False and "UnStableError" in result["error"]


def test_renders_counted_per_connection_and_charged(episode):
    path, world, out, thread = episode
    a, b = Client(path), Client(path)
    a.call("open", task="t", seed=0)
    b.call("open", task="t", seed=0)
    a.call("observe", cams=["head"])
    b.call("observe", cams=["head", "left_wrist"])
    b.call("observe", cams=["head"])
    assert world.charges == [True, True, True]
    a.close(); b.close()
    thread.join(timeout=10)
    renders = json.loads((out / "result.json").read_text())["renders"]
    assert renders["1"]["n"] == 1 and renders["2"]["n"] == 2 and renders["2"]["cams"] == 3


def _serve_oracle(tmp_path, **kw):
    world = FakeWorld()
    path = str(tmp_path / "o.sock")
    thread = threading.Thread(target=serve, args=(path, lambda: world),
                              kwargs={"mode": "paused", "rtf": 1.0, "tier": "easy", "out_dir": tmp_path / "out", **kw},
                              daemon=True)
    thread.start()
    return path, world, thread


@pytest.mark.parametrize("enabled", [True, False])
def test_oracle_answers_only_on_a_server_started_for_it(tmp_path, enabled):
    """The true poses of the key objects are for the feasibility solver, never for an agent's episode."""
    path, _, thread = _serve_oracle(tmp_path, oracle=enabled)
    a = Client(path)
    a.call("open", task="find_in_bins", seed=3)
    reply = a.call("oracle")
    if enabled:
        assert reply["ok"] and reply["oracle"]["target"] == [0.1, 0.2, 0.8]
    else:
        assert not reply["ok"] and reply["kind"] == "refused"
    a.close()
    thread.join(timeout=5)


def test_what_a_picture_showed_of_the_key_information_is_logged_not_returned(episode):
    """The benchmark's record of what the agents saw (privileged): kept in the server's events only."""
    path, _, out, thread = episode
    a = Client(path)
    a.call("open", task="find_in_bins", seed=3)
    reply = a.call("observe", cams=["head", "left_wrist"])
    assert reply["ok"] and "_key" not in reply["obs"]
    a.close()
    thread.join(timeout=5)
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    seen = [e for e in events if e["op"] == "observe"]
    assert seen and seen[0]["key"]["px"] == {"head": 0, "left_wrist": 500}


def test_the_trace_is_written_with_the_result(episode):
    path, _, out, thread = episode
    a = Client(path)
    a.call("open", task="find_in_bins", seed=3)
    a.close()
    thread.join(timeout=5)
    rows = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    assert rows and rows[0]["ee"]["left"] == [0, 0, 1]


@pytest.mark.parametrize("mode", ["live", "frozen"])
def test_a_frozen_oracle_keeps_answering_the_facts_of_its_first_call(tmp_path, mode):
    """The deletion oracle of P3-P5 (design §3.3, V9): its privileged facts stay those of its first call; only the
    time moves on. A live oracle sees the world change."""
    path, world, thread = _serve_oracle(tmp_path, oracle=True, oracle_mode=mode)
    a, b = Client(path), Client(path)
    a.call("open", task="find_in_bins", seed=3)
    b.call("open", task="find_in_bins", seed=3)
    first = a.call("oracle")["oracle"]
    assert first == {"t": 0.0, "target": [0.1, 0.2, 0.8]}
    world.target = [0.5, -0.1, 0.9]                     # the key object moved
    a.call("act", action=action(0.1, 0.1))               # 0.2 s of simulated time
    for client in (a, b):                                # one cache per episode, not per connection
        later = client.call("oracle")["oracle"]
        assert later["t"] == pytest.approx(0.2)
        assert later["target"] == ([0.1, 0.2, 0.8] if mode == "frozen" else [0.5, -0.1, 0.9])
    a.close(); b.close()
    thread.join(timeout=5)
    out = tmp_path / "out"
    assert json.loads((out / "result.json").read_text())["oracle_mode"] == mode
    frozen = [e for e in (json.loads(line) for line in (out / "events.jsonl").read_text().splitlines())
              if e["op"] == "oracle_frozen"]
    assert [e["t"] for e in frozen] == ([0.0] if mode == "frozen" else [])


def test_an_episode_without_the_oracle_logs_it_off(episode):
    path, _, out, thread = episode
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.close()
    thread.join(timeout=5)
    assert json.loads((out / "result.json").read_text())["oracle_mode"] == "off"


def test_an_unknown_oracle_mode_is_refused():
    with pytest.raises(ValueError, match="oracle_mode"):
        EpisodeServer(FakeWorld, mode="paused", rtf=1.0, tier="easy", out_dir=Path("x"), oracle=True,
                      oracle_mode="stale")


@pytest.mark.parametrize("flags, oracle, mode", [([], False, "live"), (["--oracle"], True, "live"),
                                                 (["--oracle-frozen"], True, "frozen"),
                                                 (["--oracle", "--oracle-frozen"], True, "frozen")])
def test_the_frozen_oracle_flag_implies_the_oracle(flags, oracle, mode):
    args = parse_args(["--socket", "s", "--out", "o", *flags])
    assert (args.oracle, args.oracle_mode) == (oracle, mode)


@pytest.mark.parametrize("has_key", [True, False])
def test_result_records_whether_the_task_has_key_information(tmp_path, has_key):
    """A property of the task, fixed at open: the evaluator must not infer it from what the agent did."""
    world = FakeWorld()
    world.has_key_info = has_key
    path = str(tmp_path / "k.sock")
    thread = threading.Thread(target=serve, args=(path, lambda: world),
                              kwargs={"mode": "paused", "rtf": 1.0, "tier": "easy", "out_dir": tmp_path / "out"},
                              daemon=True)
    thread.start()
    a = Client(path)
    a.call("open", task="t", seed=0)
    a.close()
    thread.join(timeout=5)
    assert json.loads((tmp_path / "out" / "result.json").read_text())["key_applies"] is has_key


# -- World.key_applies / _key_seen (need the simulator stack, so skipped where it is absent) -----------------------
class _Cam:
    """Looks along -z from the origin with a 100x100 picture."""
    def get_model_matrix(self): return np.eye(4)
    def get_intrinsic_matrix(self): return np.array([[50.0, 0, 50], [0, 50, 50], [0, 0, 1]])
    def get_width(self): return 100
    def get_height(self): return 100
    def get_picture(self, name): return np.zeros((100, 100, 4))     # nothing rendered: the point is in free view


class _Env:
    def __init__(self, ids=(), points=(), passive_check=True):
        self.passive_check = passive_check
        self._ids, self._points = list(ids), list(points)

    def key_entity_ids(self): return self._ids
    def key_points(self): return self._points


def _stub_world(env):
    import types
    return types.SimpleNamespace(env=env, scene_lock=threading.RLock(), cams={"head": _Cam()})


def test_key_logged_for_task_without_passive_check():
    """P3-P5 tasks turn passive_check off (the key point may be visible at the start) yet declare key information."""
    RealtimeTwin = pytest.importorskip("dapm_bench.sim.world").RealtimeTwin
    world = _stub_world(_Env(points=[np.array([0.0, 0.0, -1.0])], passive_check=False))
    rec = RealtimeTwin._key_seen(world, ["head"])
    assert rec["applies"] is True and rec["points"] == {"head": [True]}
    assert RealtimeTwin.key_applies(world) is True


def test_no_key_information_means_not_applies():
    RealtimeTwin = pytest.importorskip("dapm_bench.sim.world").RealtimeTwin
    for passive in (True, False):
        world = _stub_world(_Env(passive_check=passive))
        assert RealtimeTwin._key_seen(world, ["head"])["applies"] is False
        assert RealtimeTwin.key_applies(world) is False
