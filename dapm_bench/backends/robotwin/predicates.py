"""Goal and stage terms (dapm_bench/core/draft.py ``Term``) as privileged checks on a running TemplateTask.

The realizers are asked first, the first that answers (not None) decides; ``on``, ``inside``, ``upright`` and
``released`` that none answers are checked here from the actors' collision boxes."""

from __future__ import annotations

import numpy as np

#: on(a, b): a's centre within this fraction of b's smaller width from b's centre, its bottom from b's bottom to
#: ON_ABOVE_M above b's top (a plate's dish lies below its rim)
ON_RADIUS_K = 0.4
ON_ABOVE_M = 0.03
#: inside(a, b): a's centre this far inside b's box across, its bottom between INSIDE_BELOW_M under b's bottom and
#: INSIDE_MARGIN_M under b's top (a tall object standing in a shallow box is in it)
INSIDE_MARGIN_M = 0.01
#: upright(a) without an angle: a's up axis (as built) within this many degrees of vertical
UPRIGHT_DEG = 20.0
INSIDE_BELOW_M = 0.01


def _box(task, actor):
    b = task.box(actor)
    return np.asarray(b["min"], float), np.asarray(b["max"], float), np.asarray(b["center"], float)


def on(task, a, b) -> bool:
    alo, _, ac = _box(task, a)
    blo, bhi, bc = _box(task, b)
    r = ON_RADIUS_K * float(min(bhi[0] - blo[0], bhi[1] - blo[1]))
    return bool(np.hypot(*(ac[:2] - bc[:2])) < r and blo[2] - 0.005 < alo[2] < bhi[2] + ON_ABOVE_M)


def inside(task, a, b) -> bool:
    alo, _, ac = _box(task, a)
    blo, bhi, _ = _box(task, b)
    m = INSIDE_MARGIN_M
    across = all(blo[k] + m <= ac[k] <= bhi[k] - m for k in (0, 1))
    return bool(across and blo[2] - INSIDE_BELOW_M <= alo[2] < bhi[2] - INSIDE_MARGIN_M)


def holds(task, term) -> bool:
    """A realizer that answers decides (it knows its objects: a pen's upright is its axis, not its build pose);
    else the generic checks below."""
    for r in task.realizers:
        v = r.holds(term)
        if v is not None:
            return bool(v)
    pred, args = term.pred, tuple(term.args)
    if pred == "released":
        return bool(task.grippers_open())
    if pred in ("on", "inside"):
        a, b = task.actor_or_none(args[0]), task.actor_or_none(args[1])
        if a is not None and b is not None:          # two actors; a group or a fixture part: the realizers
            return (on if pred == "on" else inside)(task, a, b)
    if pred == "upright" and (len(args) == 1 or isinstance(args[1], (int, float))):
        limit = float(args[1]) if len(args) > 1 else UPRIGHT_DEG
        return task.tilt_deg(task.actor(args[0])) <= limit
    raise KeyError(f"no realizer of {task.name} checks {term}")
