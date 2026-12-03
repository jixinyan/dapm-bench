"""One import point for the generic scene helpers the realizers use, and the scene-context dressing.

The helpers live in dapm_bench/tasks/_hide.py today; when the demo moves them (to _scene.py), only these imports
change."""

from __future__ import annotations

import numpy as np

from dapm_bench.core.assets import CONTEXT_DRESSING, choose_dressing, pool
from dapm_bench.tasks._dressing import STABLE, free_spots
from dapm_bench.tasks._hide import footprint_of, make_item, settle_at, table_top  # noqa: F401
from dapm_bench.tasks._scene import (create_scaled, footprint, get_available_model_ids, model_size,  # noqa: F401
                                      model_size_raw, set_friction)


def lerp(lo_hi, u: float) -> float:
    lo, hi = lo_hi
    return float(lo + float(u) * (hi - lo))


def excluded_models(d) -> set[str]:
    """Models dressing must not show: every role's model and every model of the pools the roles come from."""
    out = {r["model"] for r in d.roles.values() if isinstance(r, dict) and "model" in r}
    for r in d.roles.values():
        if isinstance(r, dict) and r.get("pool"):
            out |= {spec.model for spec in pool(r["pool"])}
    return out


def dress_context(task, context: str, n_range: tuple[int, int]) -> list:
    """Stand ``n_range`` (inclusive) everyday objects of the scene context about the table, off the prohibited
    areas, none of a model the task uses or the instruction names. Deterministic per draft (its sha seeds the
    generator)."""
    import sapien
    from robotwin.envs.utils import create_actor

    from dapm_bench.tasks.base import TABLE_Z, UPRIGHT, quat_mul, quat_z

    lo, hi = n_range
    if hi <= 0:
        return []
    rng = np.random.default_rng(int(task.draft.sha()[:8], 16))
    used = {e.get_name() for e in task.scene.get_all_actors()} | excluded_models(task.draft)
    names = [m for m in CONTEXT_DRESSING.get(context, ()) if m in STABLE and m not in used]
    models = choose_dressing(rng, names, (lo, hi), STABLE, task.draft.instruction)   # none the instruction names
    radii = [0.5 * float(np.hypot(*footprint(m, mid)[:2])) for m, mid in models]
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
