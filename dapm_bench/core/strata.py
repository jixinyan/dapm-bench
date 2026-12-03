"""Strata of a template (design §5.2 ``strata``, §6.3 quotas) and how a seed names one.

A stratum is variant x layout side x scene context x instruction form x Z value (the tier is the seed record's,
the condition is the native one). ``seed = stratum_index * STRIDE + k`` with ``stratum_index`` into the canonical
enumeration of the task's tier, so the simulator recovers the stratum from the seed alone. Dev seeds use
``k < TEST_OFFSET``, test seeds ``k >= TEST_OFFSET``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .rng import Rng

SIDES = ("left", "right")
STRIDE = 1000
TEST_OFFSET = 500
DIMS = ("variant", "side", "context", "form", "z")


@dataclass(frozen=True)
class Stratum:
    variant: str
    side: str
    context: str
    form: str
    z: object = None

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Stratum":
        return cls(**{k: d.get(k) for k in DIMS})


def enumerate_strata(variants: Sequence[str], contexts: Sequence[str], forms: Sequence[str],
                     z_values: Sequence) -> list[Stratum]:
    """The canonical order: variant, side, context, form, z (the last varies fastest)."""
    return [Stratum(v, s, c, f, z) for v, s, c, f, z in itertools.product(variants, SIDES, contexts, forms, z_values)]


def seed_for(index: int, k: int, set_: str = "dev") -> int:
    """The seed of attempt ``k`` (0 <= k < 500) in the stratum at ``index``, for the dev or the test set."""
    if not 0 <= int(k) < TEST_OFFSET:
        raise ValueError(f"attempt k must be in [0, {TEST_OFFSET}), not {k}")
    if set_ not in ("dev", "test"):
        raise ValueError(f"set must be dev or test, not {set_!r}")
    return int(index) * STRIDE + int(k) + (TEST_OFFSET if set_ == "test" else 0)


def index_of(seed: int) -> int:
    return int(seed) // STRIDE


def attempt_of(seed: int) -> int:
    """The seed's position within its stratum (test seeds count from TEST_OFFSET)."""
    return int(seed) % STRIDE


def set_of(seed: int) -> str:
    return "test" if attempt_of(seed) >= TEST_OFFSET else "dev"


def _counts(values: list, n: int, shares: dict | None, rng: Rng) -> dict:
    """Largest-remainder split of ``n`` over ``values`` by ``shares`` (equal when None); ties in rng order."""
    if shares is None:
        shares = {v: 1.0 for v in values}
    total = sum(float(shares.get(v, 0.0)) for v in values)
    exact = {v: n * float(shares.get(v, 0.0)) / total for v in values}
    counts = {v: int(exact[v]) for v in values}
    order = rng.permutation(len(values))
    rank = sorted(range(len(values)), key=lambda i: (-(exact[values[i]] - counts[values[i]]), order[i]))
    for i in rank[:n - sum(counts.values())]:
        counts[values[i]] += 1
    return counts


def allocate(strata: Sequence[Stratum], n: int, key: str, weights: dict | None = None) -> list[Stratum]:
    """``n`` strata whose every dimension is balanced on its own (§6.3: exact where the counts divide, else largest
    remainder). ``weights`` maps a dimension to value shares (the M0 cap). Deterministic in ``key``."""
    if n <= 0:
        return []
    weights = weights or {}
    columns = []
    for dim in DIMS:
        values = list(dict.fromkeys(getattr(s, dim) for s in strata))
        rng = Rng(f"{key}/{dim}")
        counts = _counts(values, n, weights.get(dim), rng)
        column = [v for v in values for _ in range(counts[v])]
        columns.append([column[i] for i in rng.permutation(len(column))])
    picks = [Stratum(*row) for row in zip(*columns)]
    known = set(strata)
    missing = [p for p in picks if p not in known]
    if missing:
        raise ValueError(f"allocate made strata outside the enumeration: {missing[:3]}")
    return picks
