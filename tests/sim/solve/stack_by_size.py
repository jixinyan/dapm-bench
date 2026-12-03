"""Test solution of stack_by_size: the middle box onto the biggest, the smallest onto the middle one, level."""

from helpers import teleport

SETTLE_S = 1.0


def solve(world):
    env = world.env
    small, mid, big = env.boxes
    for upper, lower in ((mid, big), (small, mid)):
        lo, up = env.box(lower), env.box(upper)
        p = upper.get_pose().p
        dz = float(p[2]) - up["min"][2]                    # the origin above the box's bottom
        c = lo["center"]
        teleport(upper, [c[0], c[1], lo["max"][2] + dz + 0.003])
