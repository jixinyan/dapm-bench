"""Statistics of the evaluation standard §4: Wilson intervals, bootstrap intervals, exact McNemar, area averages."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval of a rate k/n."""
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def bootstrap_ci(values, stat=np.median, n_boot: int = 10_000, seed: int = 0) -> tuple[float | None, float | None]:
    """95% percentile bootstrap interval of ``stat`` over ``values`` (Nones dropped)."""
    v = np.asarray([x for x in values if x is not None], float)
    if v.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    boots = [float(stat(v[rng.integers(0, v.size, v.size)])) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: ``b`` instances only method A solved, ``c`` only method B."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) * 0.5 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean difference a - b over paired instances, with a 95% bootstrap interval."""
    x = np.asarray(a, float) - np.asarray(b, float)
    if x.size == 0:
        return {"diff": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = [float(x[rng.integers(0, x.size, x.size)].mean()) for _ in range(n_boot)]
    return {"diff": float(x.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n": int(x.size)}


def macro_by_area(rows: list[dict], metric: str, areas: dict[str, str]) -> dict[str, dict]:
    """Per area, the mean over its tasks of each task's mean ``metric`` (tasks weigh the same)."""
    per_task: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None and r["task"] in areas:
            per_task[r["task"]].append(float(r[metric]))
    per_area: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for task, vals in per_task.items():
        per_area[areas[task]].append(float(np.mean(vals)))
        counts[areas[task]] += len(vals)
    return {a: {"mean": float(np.mean(v)), "tasks": len(v), "n": counts[a]} for a, v in per_area.items()}
