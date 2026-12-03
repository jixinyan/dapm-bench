"""A RoboTwin episode in which the world keeps moving: :class:`RealtimeTwin`.

It builds scenes exactly as HexaShell's :class:`TwinSim` does (same runtime, same embodiment, same cameras,
same readings), but it never calls ``Base_Task.take_action``, which plans both arms together and returns only
when the motion is over. Instead a physics loop steps the scene at 1/250 s:

1. the task's ``on_step`` hook (scripted motion, e.g. a turntable);
2. each arm's joint and gripper drive targets from its own :class:`ArmTrack`;
3. ``scene.step()`` and one clock tick;
4. every 25 steps (0.1 s) the success check (it must hold for 0.5 s) and the time limit.

In ``realtime`` mode the loop runs in its own thread, paced by :class:`PacedClock` to wall time x RTF; in
``paused`` mode it runs only inside :meth:`wait_until`. Pictures are taken under the scene lock inside
``clock.freeze()``: the world stands still while it is rendered and the render's wall time is not paced.
Runs in the RoboTwin venv (SAPIEN); call :func:`prepare` before the first episode.
"""

from __future__ import annotations

import gc
import math
import threading
import time

import numpy as np

from hexashell.benches.robotwin import protocol as P
from hexashell.benches.robotwin.sim import TwinSim, build, quiet, task_args

from .arms import ARMS, STEP_S, ArmTrack
from .clock import PacedClock

DT = 1 / 250
CHECK_EVERY = 25          # physics steps between success checks (0.1 s)
HOLD_S = 0.5              # the success check must hold this long
LAG_FLAG_S = 0.5          # an episode whose simulation fell this far behind is flagged
DEFAULT_TIME_LIMIT_S = 600.0
#: what one camera's picture costs the world (s): an agent's render lets the world run this long per camera
#: (about a real camera's frame and transfer, and what a 640x480 picture takes to render here); the rest of a
#: render's wall time is frozen. The episode recorder's pictures cost nothing.
RENDER_CHARGE_S = 0.15
#: physics steps between rows of the evaluator's trace (0.2 s at DT 0.004 s; checked when the success check runs)
TRACE_EVERY = 2 * CHECK_EVERY


def prepare() -> None:
    """Before SAPIEN is imported: the GPU, the Vulkan driver, the assets (HexaShell's server does the same)."""
    from hexashell.benches.robotwin.server import prepare as twin_prepare

    twin_prepare()


class RealtimeTwin(TwinSim):
    def __init__(self, save_dir: str | None = None):
        super().__init__(save_dir)
        self.tier = "easy"
        self.time_limit_s = DEFAULT_TIME_LIMIT_S
        self.mode = "paused"
        self.clock: PacedClock | None = None
        self.tracks: dict[str, ArmTrack] = {}
        self.scene_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._steps = 0
        self.trace: list[dict] = []
        self._ok_since: float | None = None
        self._success = False
        self._success_time: float | None = None
        self._over = False
        self._max_lag = 0.0
        self._wall0 = 0.0
        self._wall_over: float | None = None
        self._error: str | None = None
        #: the full state, logged for replay (sim/replay.py) when :meth:`log_state` was called
        self.state_log = None

    # -- the episode ---------------------------------------------------------------------------------
    def open_task(self, task: str, seed: int, tier: str = "easy") -> dict:
        """Build the episode. A DAPM-Bench task is built as ours; any other name as a RoboTwin task."""
        from dapm_bench.tasks import is_registered

        self.tier = tier
        if is_registered(task):
            facts = self._open_bench(task, int(seed), tier)
        else:
            facts = TwinSim.open(self, task, int(seed))
            self.time_limit_s = DEFAULT_TIME_LIMIT_S
        robot = self.env.robot
        start = {"left": robot.get_left_arm_jointState(), "right": robot.get_right_arm_jointState()}
        self.tracks = {arm: ArmTrack(np.asarray(start[arm][:6], float), float(start[arm][6])) for arm in ARMS}
        facts.update(tier=tier, time_limit_s=self.time_limit_s, step_limit=self.horizon)
        return facts

    def _open_bench(self, task: str, seed: int, tier: str) -> dict:
        from dapm_bench.tasks import CAMERA_TYPE, CAMERA_WH, get_task

        cls = get_task(task)
        self.time_limit_s = float(cls.time_limit_s[tier])
        P.eval_list()["tasks"].setdefault(task, [])      # what task_args/build look up
        P.STEP_LIMITS[task] = int(math.ceil(self.time_limit_s / STEP_S - 1e-9))
        self.close(clear_cache=False)
        t0 = time.time()
        args = task_args(task, self.save_dir)
        env = cls()
        # on: RoboTwin then calls get_cluttered_table, which our tasks override with their dressing (tasks/_dressing.py)
        args["domain_randomization"] = {**args.get("domain_randomization", {}), "cluttered_table": True}
        args["camera"] = {**args.get("camera", {}), "head_camera_type": CAMERA_TYPE, "wrist_camera_type": CAMERA_TYPE}
        args["head_camera_w"], args["head_camera_h"] = CAMERA_WH
        build(env, task, seed, {**args, "bench_tier": tier})
        self.env, self.task, self.seed = env, task, seed
        self.instruction = env.task_instruction()
        env.set_instruction(instruction=self.instruction)
        self._bind()
        return {"task": task, "seed": seed, "instruction": self.instruction, "instruction_from": "DAPM-Bench",
                "setup_s": round(time.time() - t0, 1), "cameras": list(self.cams)}

    def log_state(self, hz: float) -> None:
        """Log the full state ``hz`` times per simulated second from now on (call between open_task and start)."""
        from .replay import StateLog

        self.state_log = StateLog(self.env.scene, hz)

    def start(self, mode: str = "realtime", rtf: float = 1.0) -> None:
        if mode not in ("realtime", "paused"):
            raise ValueError(f"mode must be realtime or paused, not {mode!r}")
        self.mode = mode
        self.clock = PacedClock(rtf, dt=DT)
        self.trace = []
        self._wall0 = time.monotonic()
        if mode == "realtime":
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="physics", daemon=True)
            self._thread.start()

    # -- physics -------------------------------------------------------------------------------------
    def _physics_step(self) -> None:
        env, robot, clock = self.env, self.env.robot, self.clock
        t = clock.sim_time
        on_step = getattr(env, "on_step", None)
        if on_step is not None:
            on_step(t, DT)
        for arm in ARMS:
            q, grip = self.tracks[arm].target(t)
            q_next, _ = self.tracks[arm].target(t + DT)
            robot.set_arm_joints(q, (q_next - q) / DT, arm)
            robot.set_gripper(grip, arm)
        env.scene.step()
        clock.tick()
        self._steps += 1
        if self.state_log is not None:
            self.state_log.maybe_add(clock.sim_time)
        if self._steps % CHECK_EVERY == 0:
            self._judge()

    def _trace_row(self) -> None:
        """One row of the evaluator's trace (eval standard §5): grasp points, grippers, the task's stages, key
        positions, hider states and declared changes. A failure is recorded once and never stops the episode."""
        env, robot = self.env, self.env.robot
        try:
            tcp = {arm: getattr(robot, f"get_{arm}_tcp_pose", None) or getattr(robot, f"get_{arm}_ee_pose")
                   for arm in ARMS}
            row = {"t": round(self.clock.sim_time, 3),
                   "ee": {arm: [round(float(v), 4) for v in tcp[arm]()[:3]] for arm in ARMS},
                   "grip": {arm: round(float(getattr(robot, f"get_{arm}_gripper_val")()), 3) for arm in ARMS}}
            for field, name in (("stages", "stages"), ("key", "key_positions"), ("hiders", "hider_states")):
                fn = getattr(env, name, None)
                value = fn() if fn is not None else None
                if value:
                    row[field] = value
            changes = env.take_changes() if hasattr(env, "take_changes") else []
            if changes:
                row["events"] = changes
            self.trace.append(row)
        except Exception as exc:  # noqa: BLE001 - a record, never a reason to end the episode
            if not any("error" in r for r in self.trace[-1:]):
                self.trace.append({"t": round(self.clock.sim_time, 3), "error": f"{type(exc).__name__}: {exc}"})

    def _judge(self) -> None:
        t = self.clock.sim_time
        if self._steps % TRACE_EVERY == 0:
            self._trace_row()
        if not self._success:
            if bool(self.env.check_success()):
                self._ok_since = t if self._ok_since is None else self._ok_since
                if t - self._ok_since >= HOLD_S - 1e-9:
                    self._success, self._success_time = True, self._ok_since
            else:
                self._ok_since = None
        if self._success or t >= self.time_limit_s - 1e-9:
            self._end()

    def _end(self, error: str | None = None) -> None:
        if error and self._error is None:
            self._error = error
        if not self._over:
            self._wall_over = time.monotonic() - self._wall0
        self._over = True

    def _run(self) -> None:
        clock = self.clock
        try:
            while not self._stop.is_set() and not self._over:
                with self.scene_lock:
                    self._physics_step()
                self._max_lag = max(self._max_lag, clock.lag_s)
                ahead = clock.ahead_s()
                if ahead > 0:
                    time.sleep(min(ahead, 0.05))
        except Exception as exc:  # noqa: BLE001 - the episode ends, with the reason in status and result
            import traceback

            self._end(f"physics: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}")

    # -- what the server calls -------------------------------------------------------------------------
    def command(self, arm: str, q: np.ndarray, grip: float) -> float:
        if arm not in self.tracks:
            raise ValueError(f"no arm {arm!r} (arms: {', '.join(ARMS)})")
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("an arm command is 6 finite joint angles")
        with self.scene_lock:
            return self.tracks[arm].command(q, min(max(float(grip), 0.0), 1.0), self.clock.sim_time)

    def wait_until(self, t: float) -> None:
        if self.mode == "paused":
            with self.scene_lock:
                while self.clock.sim_time + 1e-9 < t and not self._over:
                    self._physics_step()
            return
        while self.clock.sim_time + 1e-9 < t and not self._over and self._thread and self._thread.is_alive():
            time.sleep(0.002)

    def observe(self, cams=None, robot_mask: bool = True, depth: bool = True, parts: bool = False,
                charge: bool = True) -> dict:
        n = len(cams) if cams is not None else len(self.cams)
        with self.scene_lock, self.clock.freeze(charge_s=RENDER_CHARGE_S * n if charge else 0.0):
            out = TwinSim.observe(self, cams, robot_mask=robot_mask, depth=depth, parts=parts)
            out["sim_time"] = self.clock.sim_time
            out["_key"] = self._key_seen(list(self.cams) if not cams else [str(c) for c in cams])
            return out

    def _key_seen(self, cams: list[str]) -> dict:
        """What the pictures just taken show of the task's key information: pixels of its key entities and
        which key points are in view, per camera. For the benchmark's records only (the server logs it and
        strips it from the reply): the agents never get it."""
        from dapm_bench.validate.visibility import point_in_picture

        env = self.env
        try:
            ids = np.asarray(sorted({int(i) for i in env.key_entity_ids()}), dtype=np.int64)
            points = [np.asarray(p, float) for p in env.key_points()]
            px, seen = {}, {}
            for name in cams:
                cam = self.cams[name]
                if ids.size:
                    seg = np.asarray(cam.get_picture("Segmentation")[..., 1]).astype(np.int64)
                    px[name] = int(np.isin(seg, ids).sum())
                if points:
                    seen[name] = [point_in_picture(cam, p) for p in points]
            return {"applies": bool(ids.size or points), "px": px, "points": seen}
        except Exception as exc:  # noqa: BLE001 - a record, never a reason to fail the agent's picture
            return {"error": f"{type(exc).__name__}: {exc}"}

    def key_applies(self) -> bool:
        """Whether the task declares key information (key entities or key points): a property of the task, so
        the evaluator can tell a blind guess from a task with nothing to see. Independent of ``passive_check``
        (which only says the start views must hide it). False when it declares none or cannot say; never raises."""
        try:
            with self.scene_lock:
                env = self.env
                return bool(len(list(env.key_entity_ids())) or len(list(env.key_points())))
        except Exception:  # noqa: BLE001
            return False

    def proprio(self) -> dict:
        with self.scene_lock:
            return TwinSim.proprio(self)

    def oracle(self) -> dict:
        """The task's privileged facts now (true poses of its key objects), for the feasibility solver."""
        with self.scene_lock:
            return {"t": self.clock.sim_time if self.clock else 0.0, **self.env.oracle_info()}

    # -- status ----------------------------------------------------------------------------------------
    @property
    def step(self) -> int:
        return int(self.clock.sim_time / STEP_S + 1e-9) if self.clock else 0

    @property
    def horizon(self) -> int:
        return int(math.ceil(self.time_limit_s / STEP_S - 1e-9))

    @property
    def success(self) -> bool:
        return self._success

    @property
    def over(self) -> bool:
        return self._over

    def status(self) -> dict:
        if self.env is None:
            return {}
        lag = self.clock.lag_s if (self.clock and self.mode == "realtime" and not self._over) else 0.0
        out = {"step": self.step, "horizon": self.horizon, "success": self._success, "over": self._over,
               "sim_time": self.clock.sim_time if self.clock else 0.0, "lag_s": round(lag, 3),
               "lagged": max(self._max_lag, lag) > LAG_FLAG_S}
        if self._error:
            out["error"] = self._error.splitlines()[0]
        return out

    def result(self) -> dict:
        return {"task": self.task, "seed": self.seed, "tier": self.tier, "mode": self.mode,
                "rtf": self.clock.rtf if self.clock else None, "success": self._success,
                "success_time_s": self._success_time, "sim_time_end": self.clock.sim_time if self.clock else 0.0,
                # wall time until the episode ended (not until the last client let go)
                "wall_s": round(self._wall_over if self._wall_over is not None
                                else time.monotonic() - self._wall0, 2) if self._wall0 else 0.0,
                "frozen_s": round(self.clock.frozen_s, 2) if self.clock else 0.0,
                "time_limit_s": self.time_limit_s, "lagged": self._max_lag > LAG_FLAG_S,
                "max_lag_s": round(self._max_lag, 3), **({"error": self._error} if self._error else {})}

    def close(self, clear_cache: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        with quiet():
            TwinSim.close(self, clear_cache=clear_cache)
        # RoboTwin's scene objects sit in reference cycles: without a collection each closed episode kept its GPU
        # buffers (about 150 MiB a build) until a long run could create none ("cannot create buffer")
        gc.collect()
