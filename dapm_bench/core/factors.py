"""The six diversity factors and the compatibility rules between them (design §6.1, §6.2), as data.

Spellings follow ``dapm_bench/tasks/catalog.py`` (``current_position``, ``look_again``, ``verify_then_act``).
"""

from __future__ import annotations

from typing import NamedTuple

AREAS = ("P1", "P2", "P3", "P4", "P5")
#: area id -> registry key (``dapm_bench.tasks.AREAS``)
AREA_KEY = {"P1": "perceive_to_act", "P2": "act_to_perceive", "P3": "perceive_while_acting",
            "P4": "reperceive_after_acting", "P5": "act_in_changing_world"}
#: base-class name (a template's ``base``) -> area id
BASES = {"PerceiveToActTask": "P1", "ActToPerceiveTask": "P2", "PerceiveWhileActingTask": "P3",
         "ReperceiveAfterActingTask": "P4", "ActInChangingWorldTask": "P5"}

UNKNOWNS = ("location", "identity", "attribute", "state", "geometry.orientation", "geometry.size", "geometry.fit",
            "geometry.relation", "quantity", "current_position", "outcome", "sufficiency")
MEANS = ("look_around", "come_close", "open", "lift", "move_occluder", "turn_flip", "unpile", "look_again", "track",
         "wait")
DECISIONS = ("fetch", "choose", "compare", "count", "match", "verify_then_act", "collect_all", "place_relative",
             "place_precisely")
SKILLS = ("pick_place", "place_upright", "insert", "hang", "stack", "cover", "push", "open_close", "multi_item")
STRENGTHS = ("M0", "M1", "M2", "M3")
SCENE_CONTEXTS = ("desk", "kitchen_counter", "shelf", "workbench")
INSTRUCTION_FORMS = ("direct", "indirect", "conditional", "referring")


class Cell(NamedTuple):
    unknown: str
    means: str
    decision: str


_STATIC = frozenset({"location", "identity", "attribute", "state", "geometry.orientation", "geometry.size",
                     "geometry.fit", "geometry.relation", "quantity", "sufficiency"})
#: §6.2 "Area -> means"
AREA_MEANS = {"P1": frozenset({"look_around", "come_close"}),
              "P2": frozenset({"open", "lift", "move_occluder", "turn_flip", "unpile"}),
              "P3": frozenset({"look_around", "come_close"}),
              "P4": frozenset({"look_again", "come_close"}),
              "P5": frozenset({"track", "wait", "look_around"})}
#: §6.2 "Area -> unknown"
AREA_UNKNOWNS = {"P1": _STATIC, "P2": _STATIC,
                 "P3": frozenset({"current_position", "geometry.fit", "quantity", "state"}),
                 "P4": frozenset({"current_position", "outcome", "quantity", "state"}),
                 "P5": frozenset({"current_position", "location", "quantity", "state"})}
#: §6.2 "Unknown -> decision" (unknowns not listed allow every decision)
UNKNOWN_DECISIONS = {"quantity": frozenset({"count", "compare", "collect_all"}),
                     "sufficiency": frozenset({"collect_all", "verify_then_act"}),
                     "geometry.relation": frozenset({"choose", "place_relative"}),
                     "outcome": frozenset({"verify_then_act"}),
                     "identity": frozenset({"match", "choose"}),
                     "location": frozenset({"fetch", "place_relative"})}

WORLD_CHANGES = frozenset({"Swap", "Turntable", "PathCarrier", "TransientOccluder", "MoveWhileAway", "Conveyor",
                           "SelfOpeningLid"})
SIDE_EFFECTS = frozenset({"PullTray", "DrawerRoll", "Dump", "ToppleOnPull"})
UNCERTAIN_OUTCOMES = frozenset({"GraspSlipOutcome", "LandingTopple", "Bounce"})
#: §6.2 "Means -> plugin": the means needs a plugin of this kind and one of these types
MEANS_PLUGIN = {"open": ("concealment", frozenset({"ClosedPlace"})),
                "lift": ("concealment", frozenset({"Cover"})),
                "turn_flip": ("concealment", frozenset({"TurnedAway"})),
                "unpile": ("concealment", frozenset({"Pile"})),
                "move_occluder": ("concealment", frozenset({"SlidingOccluder"})),
                "track": ("change", WORLD_CHANGES),
                "look_again": ("change", SIDE_EFFECTS | UNCERTAIN_OUTCOMES)}


def check_cell(area: str, cell: Cell) -> list[str]:
    """The §6.2 rules a cell breaks in an area: ``incompatible_cell:<rule>`` codes (empty when compatible)."""
    out = []
    if cell.means not in AREA_MEANS.get(area, ()):
        out.append("incompatible_cell:area_means")
    if cell.unknown not in AREA_UNKNOWNS.get(area, ()):
        out.append("incompatible_cell:area_unknown")
    allowed = UNKNOWN_DECISIONS.get(cell.unknown)
    if allowed is not None and cell.decision not in allowed:
        out.append("incompatible_cell:unknown_decision")
    return out


def check_composition(cell: Cell, skills: tuple[str, ...], strength: str, plugin_types: dict[str, str]) -> list[str]:
    """The rules between the cell and what realises it: place precisely needs an M2+ skill; a means needs its plugin
    (``plugin_types``: plugin kind -> type)."""
    out = []
    if cell.decision == "place_precisely" and STRENGTHS.index(strength) < STRENGTHS.index("M2"):
        out.append("incompatible_cell:decision_strength")
    need = MEANS_PLUGIN.get(cell.means)
    if need is not None and plugin_types.get(need[0]) not in need[1]:
        out.append("incompatible_cell:means_plugin")
    return out
