"""The aloha-agilex gripper's collision geometry (measured by the demo's drawer builder, 2026-11-24) and the rules it
sets for reaching down into a container. Pure: no SAPIEN."""

from __future__ import annotations

#: the palm: 17.4 cm wide along the opening axis, its bottom 6.5 cm above the grasp point
PALM_HALF_WIDTH = 0.087
PALM_ABOVE_GRASP = 0.065
#: each finger: 3.7 cm thick (across the closing axis' outside), 6.1 cm deep (about 3 cm each side of the grasp point)
FINGER_THICK = 0.037
FINGER_HALF_DEPTH = 0.0305
#: a top-down pick closes this far below the item's top (oracles/drawer_fetch.py reach_item)
GRASP_BELOW_TOP = 0.012


def palm_clear(item: dict, inside: dict, closing_axis: int = 0) -> bool:
    """Whether a straight-down pick of ``item`` (a world box) inside ``inside`` (the container's inner box, its max
    z the wall top) keeps the palm off the walls: the palm stays above the wall top, or fits between the walls
    across the closing axis (in a full-size drawer: within about 1 cm of the centre line)."""
    k = closing_axis
    grasp_z = max(item["max"][2] - GRASP_BELOW_TOP, inside["min"][2] + 0.015)
    if grasp_z + PALM_ABOVE_GRASP >= inside["max"][2] - 1e-9:
        return True
    gx = (item["min"][k] + item["max"][k]) / 2
    return bool(inside["min"][k] <= gx - PALM_HALF_WIDTH and gx + PALM_HALF_WIDTH <= inside["max"][k])
