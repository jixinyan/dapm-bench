"""One arm's joint target over simulated time.

A command moves the arm's joint target in a straight line (joint space) from wherever the target is at that
moment to the commanded joints, at no more than ``V_MAX`` rad/s on any joint and in no less than one HexaShell
step (``STEP_S``). The gripper target changes at once (RoboTwin's ``set_gripper`` rate-limits opening itself).
"""

from __future__ import annotations

import numpy as np

ARMS = ("left", "right")
#: simulated seconds of one HexaShell step (its protocol's STEP_S: 50 physics steps of 1/250 s)
STEP_S = 0.2
#: joint speed limit, rad/s: HexaShell's per-step cap of 0.15 rad per joint (motion/ik.py to_actions)
V_MAX = 0.15 / STEP_S


class ArmTrack:
    def __init__(self, q0: np.ndarray, grip0: float):
        q0 = np.array(q0, dtype=float)
        self._q_from = q0
        self._q_to = q0.copy()
        self._t_from = 0.0
        self._t_to = 0.0
        self._grip = float(grip0)

    def command(self, q: np.ndarray, grip: float, t_now: float) -> float:
        """Start moving towards ``q`` at simulated time ``t_now``; returns the time the target arrives."""
        start, _ = self.target(t_now)
        goal = np.array(q, dtype=float)
        duration = max(STEP_S, float(np.max(np.abs(goal - start))) / V_MAX)
        self._q_from, self._q_to = start, goal
        self._t_from, self._t_to = float(t_now), float(t_now) + duration
        self._grip = float(grip)
        return self._t_to

    def target(self, t: float) -> tuple[np.ndarray, float]:
        """The joint target and gripper target at simulated time ``t``."""
        if t >= self._t_to or self._t_to <= self._t_from:
            return self._q_to.copy(), self._grip
        if t <= self._t_from:
            return self._q_from.copy(), self._grip
        a = (t - self._t_from) / (self._t_to - self._t_from)
        return self._q_from + a * (self._q_to - self._q_from), self._grip

    def done(self, t: float) -> bool:
        return t >= self._t_to - 1e-12
