"""An agent's side of the benchmark's episode server: what any agent (a policy, a planner, an LLM agent) needs to play
one episode. The server (``python -m dapm_bench.sim.server``, started by the evaluator) runs the simulator in
real time; the agent connects to its unix socket and sends requests:

- ``open(task, seed)``: the episode's facts (``instruction``, ``cameras``, ``time_limit_s``, ...) and the robot's
  start readings (``start``);
- ``observe(cams, depth=False, robot_mask=False)``: pictures (``images[cam]``, RGB uint8), and with ``depth``
  the depth maps and each camera's intrinsics and pose (``cameras[cam]``);
- ``act(action)``: 14 absolute targets, left arm joints 1-6, left gripper (0 closed .. 1 open), right arm joints
  1-6, right gripper; returns when the arms got there, with the readings (``proprio``);
- ``state()``: the readings now, without moving;
- ``close()``: the episode ends for this agent (the episode itself ends at success held 0.5 s, or its time limit).

Every reply carries ``status``: ``sim_time``, ``step``, ``success``, ``over``. The world keeps moving while the agent
thinks. The messages are HexaShell's wire format (``hexashell.benches.wire``: a JSON header and raw array bytes,
standard library and numpy only). See ``docs/evaluate-your-agent.md``.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")
ACTION_DIM = 14


class BenchError(RuntimeError):
    """The server failed a request (or the connection broke)."""


class Refused(BenchError):
    """The server refused a request (the reason is the message)."""


def _connect(path: Path, wait_s: float) -> socket.socket:
    """Connect to the server's socket, waiting up to ``wait_s`` for it to listen (the evaluator starts the agent and
    the server together; building the scene comes later, at ``open``)."""
    deadline = time.monotonic() + wait_s
    while True:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(str(path))
            return sock
        except (FileNotFoundError, ConnectionRefusedError):
            sock.close()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


class BenchClient:
    def __init__(self, socket_path: str | Path | None = None, *, sock: socket.socket | None = None,
                 timeout_s: float = 900.0, connect_s: float = 120.0):
        from hexashell.benches import wire

        self._wire = wire
        if sock is None:
            if socket_path is None:
                raise ValueError("a socket path (or a connected socket)")
            sock = _connect(Path(socket_path), connect_s)
        sock.settimeout(timeout_s)
        self.sock = sock
        self.status: dict[str, Any] = {}
        self.facts: dict[str, Any] = {}
        self.start: dict[str, Any] = {}
        self.call("hello")

    # -- requests ----------------------------------------------------------------------------------------------
    def call(self, op: str, **args) -> dict:
        if self.sock is None:
            raise BenchError("the connection is closed")
        try:
            self._wire.send(self.sock, {"op": op, "args": args})
            reply = self._wire.recv(self.sock)
        except self._wire.WireError as exc:
            raise BenchError(f"{op}: the connection broke ({exc})") from None
        self.status = dict(reply.get("status") or self.status)
        if not reply.get("ok"):
            err = str(reply.get("error"))
            raise (Refused if reply.get("kind") == "refused" else BenchError)(f"{op}: {err}")
        return reply

    def open(self, task: str, seed: int) -> dict:
        reply = self.call("open", task=str(task), seed=int(seed))
        self.facts, self.start = dict(reply["facts"]), dict(reply.get("start") or {})
        return self.facts

    def observe(self, cams: Sequence[str] = CAMERAS, *, depth: bool = False, robot_mask: bool = False) -> dict:
        return self.call("observe", cams=list(cams), depth=bool(depth), robot_mask=bool(robot_mask),
                         parts=False)["obs"]

    def act(self, action) -> dict:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.size != ACTION_DIM or not np.all(np.isfinite(a)):
            raise ValueError(f"an action is {ACTION_DIM} finite numbers: left joints 1-6, left gripper, "
                             "right joints 1-6, right gripper")
        return self.call("act", action=a)["proprio"]

    def state(self) -> dict:
        return self.call("state")["proprio"]

    @property
    def over(self) -> bool:
        return bool(self.status.get("over"))

    @property
    def success(self) -> bool:
        return bool(self.status.get("success"))

    def close(self) -> None:
        if self.sock is None:
            return
        try:
            self.call("close")
        except BenchError:
            pass
        finally:
            self.sock.close()
            self.sock = None

    def __enter__(self) -> "BenchClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
