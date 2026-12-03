"""Test doubles: a world without a simulator, and a wire client for the episode server."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np

from hexashell.benches import wire


class FakeWorld:
    """Implements the server's World protocol with bookkeeping only. Simulated time moves only in wait_until
    (like paused mode), so tests control it exactly."""

    def __init__(self):
        self.sim_time = 0.0
        self.commands: list[tuple[str, list[float], float]] = []
        self.joints = {"left": np.zeros(6), "right": np.zeros(6)}
        self.opened: tuple | None = None
        self.started: tuple | None = None
        self.closed = False
        self.observed = 0
        self.charges: list[bool] = []
        self.lock = threading.Lock()
        self.trace = [{"t": 0.0, "ee": {"left": [0, 0, 1], "right": [0, 0, 1]}, "grip": {"left": 1.0, "right": 1.0}}]
        #: what oracle() reports as the key object's true position (a test moves it to change the facts)
        self.target = [0.1, 0.2, 0.8]
        #: whether the task declares key information (a test sets False for a task without any)
        self.has_key_info = True

    def open_task(self, task: str, seed: int, tier: str = "easy") -> dict:
        self.opened = (task, seed, tier)
        return {"task": task, "seed": seed, "tier": tier, "instruction": f"do {task}", "step_limit": 3000,
                "time_limit_s": 600.0, "cameras": ["head", "left_wrist", "right_wrist"]}

    def start(self, mode: str, rtf: float) -> None:
        self.started = (mode, rtf)

    def command(self, arm: str, q, grip: float) -> float:
        with self.lock:
            self.commands.append((arm, [float(x) for x in q], float(grip)))
            self.joints[arm] = np.array(q, dtype=float)
            return self.sim_time + 0.2

    def wait_until(self, t: float) -> None:
        with self.lock:
            self.sim_time = max(self.sim_time, float(t))

    def observe(self, cams=None, robot_mask: bool = True, depth: bool = True, parts: bool = False,
                charge: bool = True) -> dict:
        self.charges.append(charge)
        self.observed += 1
        cams = cams or ["head"]
        return {"images": {c: np.zeros((240, 320, 3), np.uint8) for c in cams}, "step": self.status()["step"],
                "_key": {"px": {c: (500 if c == "left_wrist" else 0) for c in cams}, "points": {}}}

    def key_applies(self) -> bool:
        return self.has_key_info

    def oracle(self) -> dict:
        return {"t": self.sim_time, "target": list(self.target)}

    def proprio(self) -> dict:
        return {arm: {"joints": self.joints[arm].tolist(), "flange": np.eye(4), "gripper": 1.0}
                for arm in ("left", "right")}

    def status(self) -> dict:
        return {"step": int(self.sim_time / 0.2 + 1e-9), "horizon": 3000, "success": False, "over": False,
                "sim_time": self.sim_time, "lag_s": 0.0, "lagged": False}

    def result(self) -> dict:
        return {"task": self.opened[0] if self.opened else None, "success": False,
                "sim_time_end": self.sim_time, "lagged": False, "max_lag_s": 0.0}

    def close(self) -> None:
        self.closed = True


class Client:
    """One connection to the episode server, speaking HexaShell's wire protocol."""

    def __init__(self, path: str, timeout_s: float = 10.0):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.02)
        self.sock.settimeout(timeout_s)

    def call(self, op: str, **args) -> dict:
        wire.send(self.sock, {"op": op, "args": args})
        return wire.recv(self.sock)

    def close(self) -> dict:
        reply = self.call("close")
        self.sock.close()
        return reply
