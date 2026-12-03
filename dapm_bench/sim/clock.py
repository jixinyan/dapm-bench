"""The simulated clock of a real-time episode, paced against wall time.

Simulated time advances only by :meth:`PacedClock.tick` (one physics step). The physics thread sleeps while
the simulation is ahead of ``(wall time - frozen time) * rtf``. Wall time spent inside :meth:`PacedClock.freeze`
(rendering, which stops the world) does not count beyond a block's ``charge_s`` (what a real camera's picture
costs), so how fast pictures render hardly changes what happens in the episode, and while one agent's
picture renders the other agent does not think for free.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator


class PacedClock:
    def __init__(self, rtf: float, dt: float = 1 / 250, now: Callable[[], float] = time.monotonic):
        if rtf <= 0:
            raise ValueError(f"rtf must be positive, not {rtf}")
        self.rtf = float(rtf)
        self.dt = float(dt)
        self._now = now
        self._start = now()
        self._ticks = 0
        self._frozen = 0.0  # wall seconds excluded from pacing
        self._freeze_depth = 0
        self._freeze_start = 0.0
        self._charge = 0.0
        self._lock = threading.Lock()

    @property
    def sim_time(self) -> float:
        return self._ticks * self.dt

    def tick(self) -> None:
        self._ticks += 1

    def _paced_wall(self) -> float:
        with self._lock:
            frozen = self._frozen
            if self._freeze_depth:
                frozen += self._now() - self._freeze_start
            return self._now() - self._start - frozen

    def target_sim_time(self) -> float:
        """Where simulated time should be now."""
        return self._paced_wall() * self.rtf

    def ahead_s(self) -> float:
        """Simulated seconds ahead of the target (> 0: the physics thread should wait)."""
        return self.sim_time - self.target_sim_time()

    @property
    def lag_s(self) -> float:
        """Simulated seconds behind the target (0 when on time or ahead)."""
        return max(0.0, -self.ahead_s())

    @property
    def frozen_s(self) -> float:
        """Wall seconds excluded from pacing so far (finished freezes)."""
        with self._lock:
            return self._frozen

    @contextlib.contextmanager
    def freeze(self, charge_s: float = 0.0) -> Iterator[None]:
        """Wall time inside this block is excluded from pacing, but for up to ``charge_s`` of it, which counts as
        the world's time (the physics catches up after the block). Nesting: the outermost block counts, with its
        own charge."""
        with self._lock:
            outer = self._freeze_depth == 0
            if outer:
                self._freeze_start = self._now()
                self._charge = max(0.0, float(charge_s))
            self._freeze_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._freeze_depth -= 1
                if self._freeze_depth == 0:
                    self._frozen += max(0.0, self._now() - self._freeze_start - self._charge)
