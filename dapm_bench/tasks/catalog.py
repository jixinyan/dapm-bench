"""The demo catalog: every demo task's family, template and (unknown x means x decision) cell. Pure data, no SAPIEN."""

from __future__ import annotations

from dataclasses import dataclass

PERCEIVE_TO_ACT = "perceive_to_act"
ACT_TO_PERCEIVE = "act_to_perceive"
PERCEIVE_WHILE_ACTING = "perceive_while_acting"
REPERCEIVE_AFTER_ACTING = "reperceive_after_acting"
ACT_IN_CHANGING_WORLD = "act_in_changing_world"

#: family id -> (area key, name)
FAMILIES: dict[str, tuple[str, str]] = {
    "F1.1": (PERCEIVE_TO_ACT, "Find"),
    "F1.2": (PERCEIVE_TO_ACT, "Discriminate"),
    "F1.3": (PERCEIVE_TO_ACT, "Measure"),
    "F2.1": (ACT_TO_PERCEIVE, "Reveal-and-fetch"),
    "F2.2": (ACT_TO_PERCEIVE, "Reveal-and-judge"),
    "F2.3": (ACT_TO_PERCEIVE, "Reveal-and-aggregate"),
    "F3.1": (PERCEIVE_WHILE_ACTING, "Align and insert"),
    "F3.2": (PERCEIVE_WHILE_ACTING, "Place into hidden regions"),
    "F3.3": (PERCEIVE_WHILE_ACTING, "Monitor progress"),
    "F4.1": (REPERCEIVE_AFTER_ACTING, "Disturbance recovery"),
    "F4.2": (REPERCEIVE_AFTER_ACTING, "Outcome verification"),
    "F5.1": (ACT_IN_CHANGING_WORLD, "Moving targets"),
    "F5.2": (ACT_IN_CHANGING_WORLD, "Hidden or unwatched change"),
    "F5.3": (ACT_IN_CHANGING_WORLD, "Events and counts"),
}


@dataclass(frozen=True)
class TaskInfo:
    task: str
    area: str
    family: str
    template: str
    unknown: str
    means: str
    decision: str
    skill: str


# (area, template, family, unknown, means, decision, skill, tasks)
_ROWS = (
    (PERCEIVE_TO_ACT, "T01", "F1.1", "location", "look_around", "fetch", "pick_place", ("behind_occluders",)),
    (PERCEIVE_TO_ACT, "T02", "F1.1", "location", "come_close", "fetch", "pick_place", ("find_small_in_clutter",)),
    (PERCEIVE_TO_ACT, "T03", "F1.2", "attribute", "come_close", "choose", "pick_place",
     ("read_label_pick", "in_drawer_pick")),
    (PERCEIVE_TO_ACT, "T04", "F1.2", "state", "come_close", "choose", "place_upright", ("which_cup_full",)),
    (PERCEIVE_TO_ACT, "T06", "F1.3", "geometry.orientation", "look_around", "place_precisely", "oriented_place",
     ("mug_handle",)),
    (PERCEIVE_TO_ACT, "T07", "F1.3", "geometry.size", "look_around", "choose", "place_upright", ("tallest_bottle",)),
    (PERCEIVE_TO_ACT, "T08", "F1.3", "geometry.size", "look_around", "compare", "stack", ("stack_by_size",)),
    (ACT_TO_PERCEIVE, "T11", "F2.1", "location", "open", "fetch", "open_pick_place", ("drawer_fetch",)),
    (ACT_TO_PERCEIVE, "T12", "F2.1", "location", "lift", "fetch", "pick_place", ("lidded_pots", "under_cups")),
    (ACT_TO_PERCEIVE, "T14", "F2.1", "location", "unpile", "fetch", "pick_place",
     ("buried_in_basket", "unstack_find")),
    (ACT_TO_PERCEIVE, "T19", "F2.2", "state", "lift", "verify_then_act", "pick_place_cover", ("act_on_state",)),
    (ACT_TO_PERCEIVE, "T20", "F2.3", "quantity", "open", "compare", "open_place_close", ("fewest_in_drawers",)),
    (ACT_TO_PERCEIVE, "T21", "F2.3", "identity", "lift", "match", "pick_place", ("match_category", "pair_matching")),
    (PERCEIVE_WHILE_ACTING, "T24", "F3.1", "current_position", "look_around", "place_precisely", "insert",
     ("pen_into_cup",)),
    (PERCEIVE_WHILE_ACTING, "T25", "F3.1", "current_position", "look_around", "place_precisely", "hang",
     ("hang_mug",)),
    (PERCEIVE_WHILE_ACTING, "T28", "F3.2", "current_position", "come_close", "place_precisely", "place_inside",
     ("place_in_microwave",)),
    (PERCEIVE_WHILE_ACTING, "T30", "F3.3", "state", "look_around", "verify_then_act", "place_close",
     ("close_with_item",)),
    (REPERCEIVE_AFTER_ACTING, "T32", "F4.1", "current_position", "look_again", "fetch", "pick_place",
     ("pull_tray_retrieve", "drawer_roll_retrieve", "dump_and_find")),
    (REPERCEIVE_AFTER_ACTING, "T35", "F4.2", "outcome", "look_again", "verify_then_act", "place_upright",
     ("place_check",)),
    (ACT_IN_CHANGING_WORLD, "T37", "F5.1", "current_position", "track", "fetch", "pick_place",
     ("turntable_pick", "catch_toycar")),
    (ACT_IN_CHANGING_WORLD, "T39", "F5.2", "location", "track", "fetch", "pick_place",
     ("shell_game", "turntable_shells")),
    (ACT_IN_CHANGING_WORLD, "T43", "F5.3", "state", "wait", "verify_then_act", "pick_place", ("wait_until_open",)),
)

CATALOG: dict[str, TaskInfo] = {
    t: TaskInfo(t, area, family, template, unknown, means, decision, skill)
    for area, template, family, unknown, means, decision, skill, tasks in _ROWS
    for t in tasks
}

#: implemented and catalogued, but outside demo v0.1, which keeps 4-5 tasks per area (user, 2026-11-24:
#: "every area 4 or 5 is enough; get a first version, solve scalability later"). close_with_item (F3.3's only task)
#: failed the deletion test after three designs (frozen oracle 2/4 easy, 1/4 hard), so P3 keeps 3 tasks and F3.3 has
#: none in v0.1.
DEFERRED: tuple[str, ...] = ("find_small_in_clutter", "mug_handle", "tallest_bottle",
                             "under_cups", "buried_in_basket", "unstack_find", "fewest_in_drawers", "close_with_item")

#: demo v0.1: 22 tasks, in area then catalog order
DEMO: tuple[str, ...] = tuple(t for t in CATALOG if t not in DEFERRED)

#: registered in the v1 registry but not part of the demo
PLANNED: tuple[str, ...] = ("which_container", "collect_all", "stack_align", "drawer_place", "cover_item",
                            "phone_into_stand")
