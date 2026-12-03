"""RealtimeSession and make_episode: HexaShell's RoboTwin session on our real-time server (no simulator here)."""

import sys

import pytest

pytest.importorskip("httpx")       # HexaShell's agent side (its gateway); the agent venv has it
pytest.importorskip("hexashell.benches.robotwin.session")

from dapm_bench.harness.hexa import register_bench  # noqa: E402

FIRST_REALTIME_LINE = "# Real time"


@pytest.fixture(autouse=True)
def bench():
    register_bench(["find_in_bins"], {"find_in_bins": [0, 3]}, {"find_in_bins": 600.0})


def test_realtime_session_prompt_and_timing(tmp_path):
    from hexashell.runtime import card

    from dapm_bench.harness.hexa import realtime_prompt_dir
    from dapm_bench.harness.session import RealtimeSession

    folder = realtime_prompt_dir(tmp_path)
    s = RealtimeSession({"task_name": "find_in_bins", "eval_seed": 3}, prompt_dir=folder, python=sys.executable)
    assert s.prompt_folder() == str(folder)
    text = card.system_prompt(s.prompt_folder(), variant=s.prompt_variant())
    assert FIRST_REALTIME_LINE in text and "stands still while you think" not in text
    assert "keeps moving" in s.timing_note() and "stands still" not in s.timing_note()


def test_make_episode_wires_socket_settings_and_prompt_files(tmp_path):
    from dapm_bench.harness.session import make_episode

    extra = tmp_path / "extra.md"
    extra.write_text("# Extra\n", encoding="utf-8")
    ep = make_episode("find_in_bins", 3, sim_socket=str(tmp_path / "sim.sock"), out=tmp_path / "ep",
                      overrides=["max_turns=3"], prompt_files={"99_extra.md": extra})
    assert ep.session.sim_socket == str(tmp_path / "sim.sock")
    assert ep.s.max_turns == 3
    assert (tmp_path / "ep" / "prompts" / "99_extra.md").exists()
    assert ep.session.prompt_folder() == str((tmp_path / "ep" / "prompts").resolve())


def test_make_episode_rejects_unknown_setting(tmp_path):
    from dapm_bench.harness.session import make_episode

    with pytest.raises(SystemExit):
        make_episode("find_in_bins", 3, sim_socket="x", out=tmp_path, overrides=["no_such_setting=1"])


def test_paused_session_keeps_hexashells_prompt(tmp_path):
    from hexashell.runtime import card

    from dapm_bench.harness.session import make_episode, PausedSession

    ep = make_episode("find_in_bins", 3, sim_socket="x", out=tmp_path, overrides=[], session_cls=PausedSession)
    text = card.system_prompt(ep.session.prompt_folder(), variant=ep.session.prompt_variant())
    assert "stands still while you think" in text.replace("\n  ", " ").replace("\n", " ")
    assert "stands still" in ep.session.timing_note()


class _Driver:
    def __init__(self):
        self.now = None


class _Host:
    def __init__(self):
        self.seq, self.facts, self.snap, self.driver, self.calls = 3, {"task": "find_in_bins", "step_limit": 3000}, \
            None, _Driver(), []

    def dispatch(self, name, args, kwargs):
        self.calls.append(name)
        return "done"


def _proprio():
    import numpy as np

    arm = {"joints": [0.0] * 6, "flange": np.eye(4).tolist(), "gripper": 1.0}
    return {"left": dict(arm), "right": dict(arm)}


def _realtime(tmp_path):
    from dapm_bench.harness.hexa import realtime_prompt_dir
    from dapm_bench.harness.session import RealtimeSession

    s = RealtimeSession({"task_name": "find_in_bins", "eval_seed": 3}, prompt_dir=realtime_prompt_dir(tmp_path),
                        python=sys.executable)
    s.host, s.server_calls = _Host(), []

    def call(op, **args):
        s.server_calls.append(op)
        s.status = {"step": 57, "horizon": 3000, "over": False, "sim_time": 11.4}   # as every reply carries
        return {"proprio": _proprio()}

    s.call = call
    return s


def test_looking_and_reading_see_the_world_now(tmp_path):
    """While the model thinks the world moves: a picture or state() must not be the one of the last action."""
    s = _realtime(tmp_path)
    for name in ("look", "state", "measure", "find"):
        s.server_calls.clear()
        s.dispatch(name, (), {})
        assert s.server_calls == ["state"], name
    assert s.host.snap.step == 57 and s.host.driver.now is s.host.snap
    assert s.host.calls == ["look", "state", "measure", "find"]


def test_motions_do_not_ask_first(tmp_path):
    s = _realtime(tmp_path)
    s.dispatch("goto", ("left", [0, 0, 1]), {})
    s.dispatch("wait", (5,), {})
    assert s.server_calls == []


def test_realtime_episodes_get_a_wall_budget_near_their_time_limit(tmp_path):
    from dapm_bench.harness.session import make_episode

    ep = make_episode("find_in_bins", 3, sim_socket="x", out=tmp_path, overrides=[])
    assert ep.s.budget_s == 1200.0
    ep = make_episode("find_in_bins", 3, sim_socket="x", out=tmp_path / "b", overrides=["budget_s=300"])
    assert ep.s.budget_s == 300.0


def test_oracle_call_goes_to_the_server_only_when_the_session_allows_it(tmp_path):
    from hexashell.kernel.host import CallFailed

    s = _realtime(tmp_path)
    with pytest.raises(CallFailed):
        s.dispatch("oracle", (), {})
    assert "oracle" not in s.server_calls

    s.oracle = True
    s.call = lambda op, **a: {"oracle": {"t": 1.0, "target": [0, 0, 1]}} if op == "oracle" else {}
    assert s.dispatch("oracle", (), {}) == {"t": 1.0, "target": [0, 0, 1]}
