"""Declared asset pools (design §5.6, before asset cards exist): item models with their instruction nouns and
scales, the published indirect lexicon, scene-context dressing pools and destination models.

The pools copy the demo tasks' tables (the file each comes from is named). RoboTwin's small items load at about
1.9 m unscaled, so every spec carries its scale.
"""

from __future__ import annotations

import re

from dataclasses import dataclass


@dataclass(frozen=True)
class ItemSpec:
    model: str
    ids: tuple[int, ...]          # () = any id the asset folder has (the realizer picks by a ``u`` draw)
    noun: str                     # how a direct instruction calls it (a description for look-alikes)
    scale: float                  # the factor the demo's maker takes (see ``absolute``)
    absolute: bool = False        # True: an absolute scale; False: relative to the model_data scale (1 when absent)
    upright: bool = False         # stands up (else lies flat)


POOLS: dict[str, tuple[ItemSpec, ...]] = {
    # dapm_bench/tasks/drawer_fetch.py ITEMS (rel_scale factors; batteries have no model_data scale)
    "drawer_items": (ItemSpec("048_stapler", (0, 1, 2, 3, 4, 5, 6), "stapler", 1.0, upright=True),
                     ItemSpec("079_remotecontrol", (2, 5, 6), "remote control", 0.6),
                     ItemSpec("095_glue", (5, 6), "glue stick", 0.7),
                     ItemSpec("061_battery", (0, 1, 3, 5), "battery", 0.036)),
    # dapm_bench/tasks/in_drawer_pick.py LOOKS and BATTERY_K: one spec per look
    "batteries": (ItemSpec("061_battery", (0,), "black battery with the yellow tip", 0.026),
                  ItemSpec("061_battery", (1,), "blue battery", 0.026),
                  ItemSpec("061_battery", (2,), "yellow and green battery", 0.026),
                  ItemSpec("061_battery", (3,), "black battery with the yellow bands", 0.026),
                  ItemSpec("061_battery", (5,), "yellow battery with the white label", 0.026)),
    # dapm_bench/tasks/_hide.py SMALL_ITEMS (absolute scales)
    "small_items": (ItemSpec("061_battery", (0, 5), "battery", 0.024, absolute=True),
                    ItemSpec("108_block", (0, 1, 3, 5), "wooden block", 0.022, absolute=True),
                    ItemSpec("057_toycar", (1, 3), "toy car", 0.024, absolute=True)),
    # dapm_bench/tasks/pull_tray_retrieve.py OBJECT (model_data scale): easy can, hard bottle
    "tray_objects": (ItemSpec("071_can", (), "can", 1.0, upright=True),
                     ItemSpec("001_bottle", (3, 4, 9, 10, 11, 13, 22), "bottle", 1.0, upright=True)),
    # dapm_bench/tasks/pen_into_cup.py PEN, PEN_IDS (model_data scale)
    "markers": (ItemSpec("058_markpen", (0, 1, 2, 3), "marker", 1.0),),
}


def pool(name: str) -> tuple[ItemSpec, ...]:
    if name not in POOLS:
        raise KeyError(f"no asset pool {name!r} (pools: {', '.join(POOLS)})")
    return POOLS[name]


#: the published indirect lexicon (design §5.5 step 5): noun -> what an indirect instruction asks for. Fixed, so
#: language difficulty stays controlled; a phrase never contains its noun.
LEXICON: dict[str, str] = {
    "stapler": "something to fasten sheets of paper together",
    "remote control": "something to change the TV channel with",
    "glue stick": "something to stick paper with",
    "battery": "something to power a small device with",
    "wooden block": "a piece a child builds towers from",
    "toy car": "a small toy with wheels",
    "can": "a drink in a tin",
    "bottle": "something to pour water from",
    "marker": "something to draw thick lines with",
}

#: scene context -> dressing models (each from tasks/_dressing.STABLE: they stand still on the table by themselves)
CONTEXT_DRESSING: dict[str, tuple[str, ...]] = {
    "desk": ("048_stapler", "047_mouse", "023_tissue-box", "078_phonestand", "095_glue", "119_mini-chalkboard",
             "024_scanner"),
    "kitchen_counter": ("038_milk-box", "023_tissue-box", "109_hydrating-oil", "099_fan", "004_fluted-block"),
    "shelf": ("074_displaystand", "115_perfume", "109_hydrating-oil", "119_mini-chalkboard", "004_fluted-block"),
    "workbench": ("024_scanner", "099_fan", "004_fluted-block", "074_displaystand", "047_mouse", "048_stapler"),
}

#: what each dressing model may be called: the nouns heading RoboTwin's descriptions of it (the demo's
#: tasks/_dressing.NAMES). An instruction using one of them could mean that object, so the
#: table is not dressed with it (rule 2026-11-24: one success per instruction).
DRESSING_NAMES: dict[str, tuple[str, ...]] = {
    "048_stapler": ("stapler",), "047_mouse": ("mouse",), "023_tissue-box": ("tissue", "box"),
    "038_milk-box": ("milk", "box", "carton"), "004_fluted-block": ("block",), "115_perfume": ("perfume", "bottle"),
    "078_phonestand": ("phonestand", "phone stand", "phone holder"), "099_fan": ("fan",),
    "095_glue": ("glue", "bottle"), "109_hydrating-oil": ("oil", "bottle"),
    "074_displaystand": ("displaystand", "display stand"), "119_mini-chalkboard": ("chalkboard", "board"),
    "024_scanner": ("scanner",),
}


def named_by(instruction: str, model: str) -> bool:
    """Whether ``instruction`` uses a name of dressing ``model`` as a whole word, singular or plural."""
    return any(re.search(rf"\b{re.escape(noun)}(s|es)?\b", instruction, re.IGNORECASE)
               for noun in DRESSING_NAMES[model])


def choose_dressing(rng, names: list[str], n_range: tuple[int, int], stable: dict, instruction: str) -> list:
    """Draw ``n_range`` (inclusive) of ``names`` with a stable model id each, then leave out the ones the
    instruction names: a draft whose dressing the instruction names nothing of is dressed exactly as before, and
    ``rng`` has made the same draws either way."""
    lo, hi = n_range
    n = min(int(rng.integers(lo, hi + 1)), len(names))
    picks = [names[i] for i in rng.choice(len(names), size=n, replace=False)] if n else []
    models = [(m, int(rng.choice(stable[m]))) for m in picks]
    return [(m, mid) for m, mid in models if not named_by(instruction, m)]


#: destination plugin type -> RoboTwin model (checked in the simulator)
DESTINATIONS: dict[str, str] = {"Plate": "003_plate", "Basket": "110_basket", "Box": "062_plasticbox",
                                "Coaster": "019_coaster"}
