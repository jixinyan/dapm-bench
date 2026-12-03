"""The episode server: one simulated episode shared by any number of connections.

It speaks HexaShell's wire protocol (``hexashell.benches.wire``: ``hello``, ``open``, ``observe``, ``act``,
``close``; every reply carries ``status``), so an unmodified HexaShell connects to it with ``--sim-socket``.
Two additions serve a multi-agent system:

- ``claim{arms}`` sets exactly which arms this connection commands. The last claim wins; a connection that
  lost an arm is told once, in its next reply (``"lost": [arm, ...]``). The first connection to open the
  episode starts with both arms, so a single agent needs no claim at all. Who should own which arm is the
  method's business, not the benchmark's: the server only applies what it is told and logs it.
- ``clock{}`` returns the simulated time.

``act`` applies the 14 numbers (left 6 + gripper, right 6 + gripper) only to the claimed arms and returns
when they have arrived; with no arm claimed it waits one HexaShell step. Each connection blocks only itself.

CLI: ``python -m dapm_bench.sim.server --socket PATH --mode realtime|paused --rtf 1.0 --tier easy --out DIR
[--record-hz 0] [--oracle | --oracle-frozen]`` (run in the RoboTwin venv; the world is
:class:`dapm_bench.sim.world.RealtimeTwin`).

``--oracle`` answers the privileged ``oracle`` op (the task's true facts now) for the feasibility solver.
``--oracle-frozen`` (implies ``--oracle``) answers every ``oracle`` op of the episode with the facts of its first
call, only ``"t"`` moving on: the P3-P5 deletion oracle of validation stage V9 (open loop, stale belief, frozen
world; design §3.3), the unchanged oracle script acting on what it knew before the robot moved.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import socket
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hexashell.benches import wire

from .arms import ARMS, STEP_S

ALL_CAMS = ("head", "left_wrist", "right_wrist")
#: how the ``oracle`` op answers: the facts now, or those of the episode's first call (time excepted)
ORACLE_MODES = ("live", "frozen")


class Refused(Exception):
    """A request the server will not carry out; reported to the client as kind "refused"."""


class World(Protocol):
    def open_task(self, task: str, seed: int, tier: str = "easy") -> dict: ...
    def start(self, mode: str, rtf: float) -> None: ...
    def command(self, arm: str, q: np.ndarray, grip: float) -> float: ...
    def wait_until(self, t: float) -> None: ...
    def observe(self, cams=None, robot_mask: bool = True, depth: bool = True, parts: bool = False,
                charge: bool = True) -> dict: ...
    def proprio(self) -> dict: ...
    def status(self) -> dict: ...
    def result(self) -> dict: ...
    def close(self) -> None: ...


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class EpisodeServer:
    def __init__(self, world_factory: Callable[[], World], *, mode: str, rtf: float, tier: str,
                 out_dir: Path, record_hz: float = 0.0, record_cams: Sequence[str] = ALL_CAMS, oracle: bool = False,
                 oracle_mode: str = "live", state_hz: float = 0.0):
        self.world_factory = world_factory
        #: log the full state this often (simulated Hz) for replay from other cameras (sim/replay.py); 0: off
        self.state_hz = float(state_hz)
        #: answer "oracle" (the key objects' true poses): only for the feasibility solver, never for agents
        self.oracle = bool(oracle)
        if oracle_mode not in ORACLE_MODES:
            raise ValueError(f"oracle_mode must be one of {ORACLE_MODES}, not {oracle_mode!r}")
        #: "frozen": every oracle answer is the first one of the episode, with the time now (the deletion oracle)
        self.oracle_mode = oracle_mode
        self.key_applies = False        # set when the episode opens
        self._frozen_facts: dict | None = None
        self.mode, self.rtf, self.tier = mode, float(rtf), tier
        self.out_dir = Path(out_dir)
        self.record_hz, self.record_cams = float(record_hz), list(record_cams)
        self.world: World | None = None
        self.key: tuple[str, int] | None = None
        self.facts: dict = {}
        self.owners: dict[str, int | None] = {arm: None for arm in ARMS}
        self.open_conns: set[int] = set()
        self.seen_conns: set[int] = set()
        self.lost: dict[int, list[str]] = {}
        self.events: list[dict] = []
        self.renders: dict[int, dict] = {}   # per connection: pictures asked for, cameras, seconds
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.t_wall0 = time.time()
        self._recorder: threading.Thread | None = None

    # -- bookkeeping ---------------------------------------------------------------------------
    def _sim_time(self) -> float:
        return float(self.world.status().get("sim_time", 0.0)) if self.world else 0.0

    def _event(self, conn: int, op: str, **data: Any) -> None:
        self.events.append({"t": round(self._sim_time(), 4), "wall": round(time.time() - self.t_wall0, 3),
                            "conn": conn, "op": op, **_plain(data)})

    def status(self) -> dict:
        return self.world.status() if self.world else {}

    def _owners_view(self, conn: int) -> dict:
        return {**self.owners, "self": conn}

    # -- requests --------------------------------------------------------------------------------
    def handle(self, conn: int, op: str, args: dict) -> dict:
        if op == "hello":
            return {"pid": os.getpid()}
        if op == "open":
            return self._open(conn, str(args.get("task")), int(args.get("seed")))
        if self.world is None or conn not in self.open_conns:
            raise Refused(f"no episode: send open first (got {op!r})")
        if op == "observe":
            t0 = time.monotonic()
            obs = self.world.observe(args.get("cams"), robot_mask=bool(args.get("robot_mask", True)),
                                     depth=bool(args.get("depth", True)), parts=bool(args.get("parts", False)),
                                     charge=True)
            seconds = time.monotonic() - t0
            key = obs.pop("_key", None)    # what it showed of the key information: the benchmark's record only
            with self.lock:
                r = self.renders.setdefault(conn, {"n": 0, "cams": 0, "s": 0.0})
                r["n"] += 1
                r["cams"] += len(args.get("cams") or ALL_CAMS)
                r["s"] = round(r["s"] + seconds, 3)
                self._event(conn, "observe", cams=args.get("cams"), s=round(seconds, 3), key=key)
            return {"obs": obs}
        if op == "act":
            return self._act(conn, args.get("action"))
        if op == "claim":
            return self._claim(conn, list(args.get("arms") or []))
        if op == "clock":
            return {"sim_time": self._sim_time()}
        if op == "state":
            return {"proprio": self.world.proprio()}
        if op == "ping":
            return {"pid": os.getpid()}
        if op == "oracle" and self.oracle:
            return {"oracle": self._oracle(conn)}
        if op == "close":
            self._close(conn)
            return {}
        raise Refused(f"unknown operation {op!r}")

    def _oracle(self, conn: int) -> dict:
        if self.oracle_mode == "live":
            return _plain(self.world.oracle())
        with self.lock:
            if self._frozen_facts is None:
                self._frozen_facts = _plain(self.world.oracle())
                self._event(conn, "oracle_frozen")
            facts = self._frozen_facts
        return {**facts, "t": self._sim_time()}

    @staticmethod
    def _key_applies(world) -> bool:
        try:
            return bool(world.key_applies())
        except Exception:  # noqa: BLE001 - a world that cannot say declares no key information
            return False

    def _oracle_logged(self) -> str:
        return self.oracle_mode if self.oracle else "off"

    def _open(self, conn: int, task: str, seed: int) -> dict:
        with self.lock:
            if self.world is None:
                world = self.world_factory()
                try:
                    self.facts = world.open_task(task, seed, self.tier)
                except Exception as exc:
                    self._failed_open(world, task, seed, exc)
                    raise
                if self.state_hz > 0:
                    world.log_state(self.state_hz)
                world.start(self.mode, self.rtf)
                self.key_applies = self._key_applies(world)
                self.world, self.key = world, (task, seed)
                self.owners = {arm: conn for arm in ARMS}
                if self.record_hz > 0:
                    self._recorder = threading.Thread(target=self._record, daemon=True)
                    self._recorder.start()
            elif self.key != (task, seed):
                raise Refused(f"this server runs {self.key[0]} seed {self.key[1]}, not {task} seed {seed}")
            self.open_conns.add(conn)
            self.seen_conns.add(conn)
            self._event(conn, "open", task=task, seed=seed)
            return {"facts": self.facts, "start": self.world.proprio()}

    def _act(self, conn: int, action: Any) -> dict:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (14,):
            raise Refused(f"act needs 14 numbers (left 6 + gripper, right 6 + gripper), not {a.shape}")
        parts = {"left": (a[0:6], a[6]), "right": (a[7:13], a[13])}
        with self.lock:
            mine = [arm for arm in ARMS if self.owners[arm] == conn]
            dones = [self.world.command(arm, parts[arm][0], float(parts[arm][1])) for arm in mine]
            until = max(dones) if dones else self._sim_time() + STEP_S
        self.world.wait_until(until)  # outside the lock: only this connection waits
        return {"proprio": self.world.proprio()}

    def _claim(self, conn: int, arms: list[str]) -> dict:
        bad = [arm for arm in arms if arm not in ARMS]
        if bad:
            raise Refused(f"unknown arm(s) {bad}: use {list(ARMS)}")
        with self.lock:
            for arm in ARMS:
                holder = self.owners[arm]
                if arm in arms:
                    if holder is not None and holder != conn:
                        self.lost.setdefault(holder, []).append(arm)
                    self.owners[arm] = conn
                elif holder == conn:
                    self.owners[arm] = None
            self._event(conn, "claim", arms=arms, owners=dict(self.owners))
            return {"owners": self._owners_view(conn)}

    def _close(self, conn: int) -> None:
        with self.lock:
            if conn not in self.open_conns:
                return
            self.open_conns.discard(conn)
            for arm in ARMS:
                if self.owners[arm] == conn:
                    self.owners[arm] = None
            self._event(conn, "close")
            last = not self.open_conns
        if last:
            self._finish()

    def _write(self, result: dict) -> None:
        """result.json and events.jsonl, each written whole (a reader never sees half a file)."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.out_dir / "events.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for event in self.events:
                f.write(json.dumps(_plain(event)) + "\n")
        tmp.replace(self.out_dir / "events.jsonl")
        trace = getattr(self.world, "trace", None) if self.world is not None else None
        if trace:
            tmp = self.out_dir / "trace.jsonl.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for row in list(trace):
                    f.write(json.dumps(_plain(row)) + "\n")
            tmp.replace(self.out_dir / "trace.jsonl")
        tmp = self.out_dir / "result.json.tmp"
        tmp.write_text(json.dumps(_plain(result), indent=2))
        tmp.replace(self.out_dir / "result.json")

    def _failed_open(self, world, task: str, seed: int, exc: Exception) -> None:
        """The episode could not be built: say why in result.json and stop serving."""
        self._event(0, "open_failed", task=task, seed=seed, error=f"{type(exc).__name__}: {exc}")
        self._write({"task": task, "seed": seed, "tier": self.tier, "mode": self.mode, "rtf": self.rtf,
                     "oracle_mode": self._oracle_logged(), "key_applies": False, "success": False,
                     "error": f"open failed: {type(exc).__name__}: {exc}",
                     "wall_total_s": round(time.time() - self.t_wall0, 2)})
        try:
            world.close()
        except Exception:  # noqa: BLE001
            pass
        self.finished.set()

    def _finish(self) -> None:
        if self.finished.is_set():
            return
        self.finished.set()
        if self._recorder is not None:
            self._recorder.join(timeout=30)
        result = dict(self.world.result())
        result.update(connections=len(self.seen_conns), mode=self.mode, rtf=self.rtf, tier=self.tier,
                      oracle_mode=self._oracle_logged(), key_applies=self.key_applies,
                      wall_total_s=round(time.time() - self.t_wall0, 2),
                      renders={str(c): r for c, r in sorted(self.renders.items())})
        self._write(result)         # before closing the world, which may take long or fail
        log = getattr(self.world, "state_log", None)
        if log is not None and len(log):
            try:
                log.save(self.out_dir / "state.npz")
            except Exception as exc:  # noqa: BLE001 - the replay is extra; the result stands
                result["state_error"] = f"{type(exc).__name__}: {exc}"
                self._write(result)
        try:
            self.world.close()
        except Exception as exc:  # noqa: BLE001 - the result is what matters; say the close failed
            result["close_error"] = f"{type(exc).__name__}: {exc}"
            self._write(result)

    def _record(self) -> None:
        """Every 1/record_hz simulated seconds, save the recorded cameras (rendering freezes the world)."""
        period, next_t = 1.0 / self.record_hz, 1.0 / self.record_hz
        dirs = {cam: self.out_dir / "frames" / cam for cam in self.record_cams}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        while not self.finished.is_set() or self._sim_time() >= next_t:
            if self._sim_time() + 1e-9 < next_t:
                if self.finished.is_set():
                    break
                time.sleep(0.01)
                continue
            # an observer, not an agent: the world stands still while it renders, at no cost
            obs = self.world.observe(self.record_cams, robot_mask=False, depth=False, parts=False, charge=False)
            for cam in self.record_cams:
                np.savez_compressed(dirs[cam] / f"{next_t:09.3f}.npz", rgb=np.asarray(obs["images"][cam]))
            next_t += period

    # -- connections -------------------------------------------------------------------------------
    def serve_connection(self, sock: socket.socket, conn: int) -> None:
        try:
            while True:
                try:
                    request = wire.recv(sock)
                except wire.WireError:
                    break
                op = str(request.get("op", ""))
                t0 = time.time()
                try:
                    reply = {"ok": True, **self.handle(conn, op, request.get("args") or {})}
                except Refused as exc:
                    reply = {"ok": False, "kind": "refused", "error": str(exc)}
                except Exception as exc:  # noqa: BLE001 - reported to the client
                    reply = {"ok": False, "kind": "crash", "error": f"{type(exc).__name__}: {exc}",
                             "trace": traceback.format_exc()[-6000:]}
                reply["status"] = {} if op == "open" and not reply["ok"] else self.status()
                with self.lock:
                    lost = self.lost.pop(conn, None)
                if lost:
                    reply["lost"] = lost
                reply["seconds"] = round(time.time() - t0, 3)
                try:
                    wire.send(sock, reply)
                except wire.WireError:
                    break
                if op == "close":
                    break
        finally:
            sock.close()
            self._close(conn)  # a dropped connection counts as closed


def serve(socket_path: str, world_factory: Callable[[], World], *, mode: str, rtf: float, tier: str,
          out_dir: Path, record_hz: float = 0.0, record_cams: Sequence[str] = ALL_CAMS, oracle: bool = False,
          oracle_mode: str = "live", state_hz: float = 0.0) -> None:
    """Serve one episode on a unix socket; returns once every connection that opened it has closed."""
    server = EpisodeServer(world_factory, mode=mode, rtf=rtf, tier=tier, out_dir=Path(out_dir),
                           record_hz=record_hz, record_cams=record_cams, oracle=oracle, oracle_mode=oracle_mode,
                           state_hz=state_hz)
    path = Path(socket_path)
    if path.exists():
        path.unlink()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(8)
    listener.settimeout(0.2)
    ids = itertools.count(1)
    threads = []
    try:
        while not server.finished.is_set():
            try:
                sock, _ = listener.accept()
            except socket.timeout:
                continue
            sock.settimeout(None)
            thread = threading.Thread(target=server.serve_connection, args=(sock, next(ids)), daemon=True)
            thread.start()
            threads.append(thread)
    finally:
        listener.close()
        path.unlink(missing_ok=True)
        for thread in threads:
            thread.join(timeout=120)   # the last one writes the result and closes the world


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The CLI's arguments; ``oracle_mode`` is "frozen" with ``--oracle-frozen`` (which turns ``oracle`` on)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--mode", choices=("realtime", "paused"), default="realtime")
    parser.add_argument("--rtf", type=float, default=1.0)
    parser.add_argument("--tier", choices=("easy", "hard"), default="easy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--record-hz", type=float, default=0.0)
    parser.add_argument("--state-hz", type=float, default=0.0,
                        help="log the full state this often for replay from other cameras (sim/replay.py); 0: off")
    parser.add_argument("--oracle", action="store_true",
                        help="answer 'oracle' with the key objects' true poses (feasibility runs only)")
    parser.add_argument("--oracle-frozen", action="store_true",
                        help="implies --oracle; every answer keeps the facts of the episode's first 'oracle' call, "
                             "only 't' moving on (the P3-P5 deletion oracle, validation stage V9)")
    args = parser.parse_args(argv)
    args.oracle = bool(args.oracle or args.oracle_frozen)
    args.oracle_mode = "frozen" if args.oracle_frozen else "live"
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from .world import RealtimeTwin, prepare  # imports SAPIEN: only in the RoboTwin venv

    prepare()
    serve(args.socket, RealtimeTwin, mode=args.mode, rtf=args.rtf, tier=args.tier, out_dir=Path(args.out),
          record_hz=args.record_hz, oracle=args.oracle, oracle_mode=args.oracle_mode, state_hz=args.state_hz)


if __name__ == "__main__":
    main()
