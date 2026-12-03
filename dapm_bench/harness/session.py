"""HexaShell's RoboTwin session, unmodified except for what real time changes: the prompt and the timing note.

:class:`RealtimeSession` plays on the episode server (:mod:`dapm_bench.sim.server`) through its unix socket,
like a HexaShell episode on a warm server; :func:`make_episode` builds a HexaShell :class:`Episode` for one
agent (the single-agent baseline, a scripted oracle, or one agent of a system built on this harness). Runs in the
agent venv (HexaShell's agent side).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from hexashell.benches.robotwin.session import RoboTwinSession

from dapm_bench.tasks import CAPABILITY, DEFAULT_TIME_LIMIT_S

from .hexa import HEXASHELL, realtime_prompt_dir, register_bench

SEEDS_DIR = Path(__file__).resolve().parents[1] / "seeds"
DEFAULT_CONFIG = HEXASHELL / "config" / "benches.yml"

#: the robot calls that look at or read the world (not motions: they report the world after themselves)
FRESH_OPS = ("look", "image", "camera", "find", "measure", "to_world", "to_pixel", "state", "task", "things")

TIMING_NOTE = ("the world keeps moving while you think: every second you spend, the simulation advances one second, "
               "and the step budget counts simulated time (one step = 0.2 s); the episode ends when it is spent.")


class RealtimeSession(RoboTwinSession):
    def __init__(self, info, *, prompt_dir: str | Path, **kw):
        super().__init__(info, **kw)
        self._prompt_dir = str(Path(prompt_dir).resolve())

    def prompt_folder(self) -> str:
        # an absolute folder: HexaShell joins it to its prompts/ folder, which keeps it as it is
        return self._prompt_dir

    def labels(self) -> dict:
        # {role} in a script path (the script gateway's): "single" for one agent; an agent built on the harness: its role
        return {**super().labels(), "role": "single"}

    def refresh(self) -> None:
        """Read the arms now. HexaShell keeps its pictures (per step) and robot.state() from the last action,
        and a paused world has not moved since; in real time it has: the reply's status brings the step on,
        so pictures are taken anew, and the host's and driver's snapshot become the arms as they are."""
        if self.host is None or self.over:
            return
        from hexashell.benches.robotwin.host import snapshot
        from hexashell.benches.session import SimError

        try:
            proprio = self.call("state")["proprio"]
        except SimError:
            return          # the call that follows meets it again, and the host says why
        host = self.host
        if host.snap is None or host.snap.step != self.step:
            # a new observation: HexaShell's scene keeps its pictures (find, measure) per seq, and seq counts only
            # actions, so without this an agent that does not move measures an old picture (turntable_pick, v2)
            host.seq += 1
        host.snap = snapshot(proprio, seq=host.seq, step=self.step, facts=host.facts)
        host.driver.now = host.snap

    #: let cells call robot._call("oracle"): the key objects' true poses, for the feasibility solver only
    oracle = False

    def dispatch(self, name: str, args: tuple, kwargs: dict):
        if name == "oracle":
            from hexashell.kernel.host import CallFailed

            if not self.oracle:
                raise CallFailed("AttributeError", "no such call: oracle")
            return self.call("oracle")["oracle"]
        if name in FRESH_OPS:
            self.refresh()
        return super().dispatch(name, args, kwargs)

    def timing_note(self) -> str:
        return TIMING_NOTE


class PausedSession(RoboTwinSession):
    """HexaShell as it is, for the paused control (the server steps only while an action runs): its own prompt,
    in which the world stands still while the model thinks (with the bench's picture size)."""

    def __init__(self, info, *, prompt_dir, **kw):
        super().__init__(info, **kw)
        self._prompt_dir = str(Path(prompt_dir).resolve())

    def prompt_folder(self) -> str:
        return self._prompt_dir

    def labels(self) -> dict:
        return {**super().labels(), "role": "single"}


def dev_seeds() -> dict[str, list[int]]:
    """The validated development seeds of every task (both tiers), as dapm_bench/seeds/ has them."""
    out: dict[str, list[int]] = {}
    for task in CAPABILITY:
        path = SEEDS_DIR / f"{task}.json"
        tiers = json.loads(path.read_text()) if path.exists() else {}
        out[task] = sorted({int(s) for rec in tiers.values() for s in rec.get("dev", [])})
    return out


def register_all() -> None:
    register_bench(list(CAPABILITY), dev_seeds(), {t: DEFAULT_TIME_LIMIT_S for t in CAPABILITY})


def make_episode(task: str, seed: int, *, sim_socket: str, out: Path, overrides: list[str],
                 prompt_files: Mapping[str, Path] | None = None, session_cls: type = RealtimeSession, config: str | Path | None = DEFAULT_CONFIG,
                 episode_cls: type | None = None, **session_kw):
    """A HexaShell Episode of ``task``/``seed`` on the server at ``sim_socket``; records under ``out``.
    ``prompt_files`` (file name -> source) go on top of the system prompt."""
    from hexashell.benches.run import settings_for
    from hexashell.runtime.episode import Episode

    Episode = episode_cls or Episode  # noqa: N806

    register_all()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = settings_for("robotwin", task, str(config) if config else None, list(overrides))
    if session_cls is not PausedSession and not any(o.startswith("budget_s=") for o in overrides):
        # HexaShell's 2 h of agent time are for a paused world; here the simulated time limit binds, and the
        # wall time a little above it (renders beyond their charge stand the world still)
        settings.budget_s = 2 * DEFAULT_TIME_LIMIT_S
    prompts = realtime_prompt_dir(out, prompt_files, realtime=session_cls is not PausedSession)
    session = session_cls({"task_name": task, "eval_seed": int(seed)}, prompt_dir=prompts, python=sys.executable,
                          **session_kw)
    session.sim_socket = sim_socket
    return Episode(session, settings, out)
