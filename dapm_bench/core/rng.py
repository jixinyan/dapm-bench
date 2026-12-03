"""A random stream that is the same on every Python and numpy version.

Drafts must come out identical in the generator (any venv) and in the simulator (the RoboTwin venv), and numpy's
Generator streams are not guaranteed across numpy versions (2.4.6 and 1.26.4 differ). Python guarantees that
``random.Random(seed).random()`` keeps its sequence, and string seeds hash the same everywhere, so every draw here
is derived from ``random()`` alone (never ``randrange``, ``shuffle`` or ``choice``, whose algorithms may change).
"""

from __future__ import annotations

import random
from collections.abc import Sequence


class Rng:
    def __init__(self, key: str):
        self.key = str(key)
        self._r = random.Random(self.key)

    def random(self) -> float:
        """A float in [0, 1)."""
        return self._r.random()

    def uniform(self, a: float, b: float) -> float:
        """A float in [a, b)."""
        return float(a) + (float(b) - float(a)) * self.random()

    def integers(self, n: int) -> int:
        """An int in [0, n)."""
        if n <= 0:
            raise ValueError(f"integers needs n > 0, not {n}")
        return min(int(self.random() * n), n - 1)

    def choice(self, seq: Sequence):
        return seq[self.integers(len(seq))]

    def permutation(self, n: int) -> list[int]:
        """0 .. n-1 in a random order (Fisher-Yates)."""
        out = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.integers(i + 1)
            out[i], out[j] = out[j], out[i]
        return out

    def child(self, name: str) -> "Rng":
        """An independent stream for one sampling step: drawing more here never shifts the others."""
        return Rng(f"{self.key}/{name}")
