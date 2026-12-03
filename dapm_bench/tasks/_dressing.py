"""Scene dressing: everyday objects standing about the table, away from the task's working area.

Only models that stand still on the table by themselves (a scan of RoboTwin's objects, 500 physics steps, < 3 deg
turn and < 1 cm drift: scratch/dress_scan.py) and categories the task does not use. Placement is pure numpy
(:func:`free_spots`, :func:`choose_models`); :func:`dress` builds the actors (needs SAPIEN).
"""

from __future__ import annotations

import re

import numpy as np

#: model name -> ids that stand stably on the table
STABLE: dict[str, tuple[int, ...]] = {
    "048_stapler": (1, 2, 3, 4, 5, 6), "047_mouse": (0, 1, 2), "023_tissue-box": (4,), "038_milk-box": (0,),
    "004_fluted-block": (1,), "115_perfume": (0, 1), "078_phonestand": (0, 1, 3, 5, 6), "099_fan": (0, 4),
    "095_glue": (0, 1, 2, 5), "109_hydrating-oil": (2, 5), "074_displaystand": (3,), "119_mini-chalkboard": (0,),
    "024_scanner": (1,),
}
#: what each dressing model may be called: the nouns heading RoboTwin's descriptions of it
#: (robotwin/description/objects_description/<model>/base<id>.json). An instruction that uses one of them could mean
#: this object, so the task's table is not dressed with it (no bare "stand": it is a verb in instructions).
NAMES: dict[str, tuple[str, ...]] = {
    "048_stapler": ("stapler",), "047_mouse": ("mouse",), "023_tissue-box": ("tissue", "box"),
    "038_milk-box": ("milk", "box", "carton"), "004_fluted-block": ("block",), "115_perfume": ("perfume", "bottle"),
    "078_phonestand": ("phonestand", "phone stand", "phone holder"), "099_fan": ("fan",),
    "095_glue": ("glue", "bottle"), "109_hydrating-oil": ("oil", "bottle"),
    "074_displaystand": ("displaystand", "display stand"), "119_mini-chalkboard": ("chalkboard", "board"),
    "024_scanner": ("scanner",),
}
#: where dressing may stand (world x, y): the whole table but its near part, where the arms work
XLIM = (-0.55, 0.55)
YLIM = (-0.05, 0.32)
#: kept between a dressing object and anything else, beyond both radii
GAP = 0.02


def free_spots(rng, radii, prohibited, xlim=XLIM, ylim=YLIM, taken=(), tries: int = 200) -> list[tuple[float, float]]:
    """Positions for objects of the given footprint radii, inside the limits, off the prohibited rectangles
    ([x_min, y_min, x_max, y_max]) and apart from each other and from ``taken`` ((x, y, r) circles). Stops at the
    first object that finds no room."""
    spots: list[tuple[float, float]] = []
    circles = [tuple(c) for c in taken]
    for r in radii:
        for _ in range(tries):
            x = rng.uniform(xlim[0] + r, xlim[1] - r)
            y = rng.uniform(ylim[0] + r, ylim[1] - r)
            if any(a - r - GAP < x < c + r + GAP and b - r - GAP < y < d + r + GAP for a, b, c, d in prohibited):
                continue
            if any(np.hypot(x - cx, y - cy) < r + cr + GAP for cx, cy, cr in circles):
                continue
            spots.append((float(x), float(y)))
            circles.append((x, y, r))
            break
        else:
            break
    return spots


def choose_models(rng, n: int, exclude=frozenset()) -> list[tuple[str, int]]:
    """``n`` (model name, id) pairs of distinct categories, none of them in ``exclude``."""
    names = [m for m in STABLE if m not in exclude]
    picks = rng.choice(len(names), size=min(n, len(names)), replace=False)
    return [(names[i], int(rng.choice(STABLE[names[i]]))) for i in picks]


def named_by(instruction: str, model: str) -> bool:
    """Whether ``instruction`` uses a name of dressing ``model`` (:data:`NAMES`) as a word, singular or plural."""
    return any(re.search(rf"\b{re.escape(noun)}(s|es)?\b", instruction, re.IGNORECASE) for noun in NAMES[model])


def choose_dressing(rng, n: int, exclude=frozenset(), instruction: str = "") -> list[tuple[str, int]]:
    """:func:`choose_models`, less the models ``instruction`` names (:func:`named_by`). They are left out after the
    draw, so a table whose dressing the instruction names nothing of is dressed exactly as before."""
    return [(name, mid) for name, mid in choose_models(rng, n, exclude) if not named_by(instruction, name)]


def dress(task, n_range: tuple[int, int]) -> list:
    """Put ``n_range`` (inclusive) dressing objects on the task's table, none of a kind its instruction names;
    returns their Actors. Uses numpy's global generator, which RoboTwin seeds per episode, so a seed always dresses
    its table the same way."""
    import sapien
    from robotwin.envs.utils import create_actor

    from ._scene import footprint
    from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z

    lo, hi = n_range
    if hi <= 0:
        return []
    rng = np.random.default_rng(int(np.random.randint(2**31)))
    used = {e.get_name() for e in task.scene.get_all_actors()}
    models = choose_dressing(rng, int(rng.integers(lo, hi + 1)), exclude=used, instruction=task.task_instruction())
    sizes = [footprint(name, mid) for name, mid in models]
    radii = [0.5 * float(np.hypot(wx, wy)) for wx, wy, _ in sizes]
    spots = free_spots(rng, radii, task.prohibited_area)
    actors = []
    for (name, mid), (x, y) in zip(models, spots):
        q = quat_mul(quat_z(float(rng.uniform(-np.pi, np.pi))), UPRIGHT)
        actor = create_actor(task, pose=sapien.Pose([x, y, TABLE_Z + 0.002], q), modelname=name, convex=True,
                             model_id=mid)
        if actor is None:
            continue
        actors.append(actor)
        task.record_cluttered_objects.append({"object_type": name, "object_index": mid})
    return actors
