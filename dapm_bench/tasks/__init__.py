"""DAPM-Bench tasks. Importing this package is light (no SAPIEN): task modules load on :func:`get_task`."""

from __future__ import annotations

import importlib
import importlib.util

from dapm_bench.tasks.catalog import DEMO, PLANNED  # noqa: F401  (pure data; re-exported)

TIERS = ("easy", "hard")
#: simulated seconds an episode may last (both tiers, every task, for now)
DEFAULT_TIME_LIMIT_S = 600.0
#: the head and wrist cameras: RoboTwin's Large_D435 (640 x 480, fovy 37 deg; its default D435 is 320 x 240)
CAMERA_TYPE = "Large_D435"
CAMERA_WH = (640, 480)

#: the capability areas: how active perception and manipulation work together (confirmed by the user, 2026-11-24;
#: the full suite's design keeps them). Every task couples active perception with a manipulation that depends on it.
AREAS = (
    "perceive_to_act",          # P1 move the camera to learn what/where/how to manipulate, then manipulate
    "act_to_perceive",          # P2 manipulate to reveal information (open, lift, move, flip, unpile), then use it
    "perceive_while_acting",    # P3 choose and keep the views each manipulation phase needs, through self-occlusion
    "reperceive_after_acting",  # P4 own manipulation changed the scene or its outcome is uncertain: look again, adapt
    "act_in_changing_world",    # P5 the scene moves by itself: track it to manipulate in time
)

#: the demo tasks, task name -> area
V1 = {
    # P1 perceive to act: the information comes from camera moves alone
    "behind_occluders": "perceive_to_act",
    "find_small_in_clutter": "perceive_to_act",
    "read_label_pick": "perceive_to_act",
    "which_cup_full": "perceive_to_act",
    "mug_handle": "perceive_to_act",
    "tallest_bottle": "perceive_to_act",
    "stack_by_size": "perceive_to_act",
    "in_drawer_pick": "perceive_to_act",
    # P2 act to perceive: opening, lifting, moving or unpiling reveals it
    "drawer_fetch": "act_to_perceive",
    "lidded_pots": "act_to_perceive",
    "under_cups": "act_to_perceive",
    "which_container": "act_to_perceive",
    "buried_in_basket": "act_to_perceive",
    "unstack_find": "act_to_perceive",
    "act_on_state": "act_to_perceive",
    "fewest_in_drawers": "act_to_perceive",
    "match_category": "act_to_perceive",
    "pair_matching": "act_to_perceive",
    "collect_all": "act_to_perceive",
    # P3 perceive while acting
    "pen_into_cup": "perceive_while_acting",
    "hang_mug": "perceive_while_acting",
    "place_in_microwave": "perceive_while_acting",
    "stack_align": "perceive_while_acting",
    "drawer_place": "perceive_while_acting",
    "cover_item": "perceive_while_acting",
    "phone_into_stand": "perceive_while_acting",
    "close_with_item": "perceive_while_acting",
    # P4 re-perceive after acting
    "pull_tray_retrieve": "reperceive_after_acting",
    "drawer_roll_retrieve": "reperceive_after_acting",
    "dump_and_find": "reperceive_after_acting",
    "place_check": "reperceive_after_acting",
    # P5 act in a changing world
    "turntable_pick": "act_in_changing_world",
    "catch_toycar": "act_in_changing_world",
    "shell_game": "act_in_changing_world",
    "turntable_shells": "act_in_changing_world",
    "wait_until_open": "act_in_changing_world",
}
#: dropped from the demo: they tested coordination or reaction time, not active perception with manipulation
DROPPED = ("parallel_fetch", "timed_window_retrieve", "narrow_gap_place", "hold_lid_retrieve", "microwave_fetch")
#: tasks of the first demo that v1 replaced (code kept for reference and old results)
RETIRED = {"find_in_bins": "act_to_perceive", "fewest_items_bin": "act_to_perceive",
           "find_then_lift": "act_to_perceive"}

from dapm_bench.core.registry import is_template_task, template_tasks  # noqa: E402  (light: pyyaml only)

#: task name -> area, every task this package knows: the hand-written ones and every template task
#: (``<id>_<name>`` and ``<id>_<name>.<variant>``, dapm_bench/templates; design §5.3)
CAPABILITY = {**V1, **RETIRED, **template_tasks()}

BENCH_V1 = tuple(V1)
#: the first demo: one task per area
BENCH_V0 = ("find_in_bins", "which_cup_full", "mug_handle", "pen_into_cup", "pull_tray_retrieve", "turntable_pick",
            "fewest_items_bin", "find_then_lift")


def registered_names() -> list[str]:
    return list(CAPABILITY)


def is_registered(name: str) -> bool:
    return name in CAPABILITY


def is_built(name: str) -> bool:
    """Whether the task's module exists yet (v1 names are registered before their tasks are written)."""
    if is_template_task(name):
        return True
    return name in CAPABILITY and importlib.util.find_spec(f"dapm_bench.tasks.{name}") is not None


def bench_tasks(names: list[str]) -> list[str]:
    """Expand ``demo``, ``bench_v0`` / ``bench_v1`` (v1: only the tasks built so far) in a list of task names."""
    out: list[str] = []
    for n in names:
        if n == "bench_v0":
            out += list(BENCH_V0)
        elif n == "demo":
            out += list(DEMO)
        elif n == "bench_v1":
            out += [t for t in BENCH_V1 if is_built(t)]
        else:
            out.append(n)
    return out


def get_task(name: str) -> type:
    """The task class (a RoboTwin Base_Task subclass); imports SAPIEN, so only in the RoboTwin venv."""
    if name not in CAPABILITY:
        raise KeyError(f"unknown DAPM-Bench task {name!r} (one of: {', '.join(CAPABILITY)})")
    if is_template_task(name):
        from dapm_bench.backends.robotwin.task import task_class

        return task_class(name)
    module = importlib.import_module(f"dapm_bench.tasks.{name}")
    return getattr(module, name)
