"""Blind policies for close_with_item: oracle cells that never look after the start.

Each policy is the task oracle's start cells (everything above its ``BLIND-CUT`` line: the start facts and the
helpers) followed by the cells below. :mod:`dapm_bench.validate.blind` runs them as ``oracle_frozen`` jobs, so
``O()`` answers with the start facts only, whatever the policy calls. ``put_in`` with the start facts lays the
marker along a diagonal over the drawer's middle and lets it go (it never sees the marker in the hand or in the
drawer).
"""

#: take the marker as the start facts show it, lay it in along a diagonal (as grasped), note the hand's yaw
PLACE = '''
# %%
held, below = take(G, it0, table, table + LIFT) if G else (False, 0.0)
place_yaw = None
if held:
    put_in(G, below)
    place_yaw = float(robot.state()[G].angles[1])
log("blind: placed", held, "yaw", place_yaw)
robot.home(G)
wait_s(1.0)
'''

#: carry it high (clear of the front panel even hanging straight down), lower the hand over the drawer's middle to
#: where a level marker lies 6 mm above the floor (pressing it onto the floor), let go (round 2's policy)
PRESS = '''
# %%
held, below = take(G, it0, table, table + LIFT) if G else (False, 0.0)
b = d0["inside"]
floor = float(b["min"][2])
c = np.array(b["center"], float)
high = rim0 + 0.02 + 0.5 * float(it0["length"]) + float(it0["radius"]) + 0.01
front = (c[0], float(d0["reveal"]["front_y"]) - 0.07, high)
down = (c[0], c[1], floor + below + 0.006)
cur = float(robot.state()[G].angles[1])
yaws = [yw for yw in sorted(DIAG_YAWS, key=lambda yw: abs(wrap(yw - cur)))
        if all(reachable(G, q, dict(pitch=P, yaw=yw)) for q in (front, (c[0], c[1], high), down))]
place_yaw = yaws[0] if yaws else DIAG_YAWS[0]
hand = np.array(robot.state()[G].at, float)
go(G, (hand[0], hand[1], high), gentle=True)
go(G, front, pitch=P, yaw=place_yaw, gentle=True)
go(G, (c[0], c[1], high), gentle=True)
try_goto(G, down, gentle=True)
robot.gripper(G, "open")
wait_s(0.5)
try_goto(G, (c[0], c[1], high))
robot.home(G)
wait_s(1.0)
'''

#: push the drawer shut (twice, as the oracle's own loop does)
PUSH = '''
# %%
for attempt in range(2):
    for arm in (M, other(M)):
        if push_closed(arm, d0):
            break
    robot.home("both")
    wait_s(1.0)
log("blind done")
'''

#: press down on the drawer's middle with the closed fingers (to push whatever is there into the drawer)
PRESS_MIDDLE = '''
# %%
b = d0["inside"]
floor = float(b["min"][2])
c = np.array(b["center"], float)
for arm in (G, other(G)):
    yaws = [yw for yw in (0.0,) + DIAG_YAWS if reachable(arm, (c[0], c[1], rim0 + 0.08), dict(pitch=P, yaw=yw))
            and reachable(arm, (c[0], c[1], floor + 0.02), dict(pitch=P, yaw=yw))]
    if not yaws:
        continue
    go(arm, (c[0], c[1], rim0 + 0.08), pitch=P, yaw=yaws[0], grip="close")
    try_goto(arm, (c[0], c[1], floor + 0.02), gentle=True)
    log("blind: pressed the middle", arm, [round(float(v), 3) for v in robot.state()[arm].at])
    try_goto(arm, (c[0], c[1], rim0 + 0.08))
    robot.gripper(arm, "open")
    robot.home(arm)
    break
wait_s(1.0)
'''


def sweep(direction: float) -> str:
    """A fixed sweep that turns a marker lying across the drawer towards the diagonal it was laid along: the closed
    fingers at the height of a marker resting on the walls, along an arc around the drawer's middle from 70 deg
    off that diagonal (``direction`` +1: anticlockwise of it, sweeping clockwise; -1: the other way) back to it,
    once at each end of the marker."""
    return f'''
# %%
b = d0["inside"]
c = np.array(b["center"], float)
h = wrap((place_yaw if place_yaw is not None else DIAG_YAWS[0]) + 90.0, 90.0)
z = rim0 + float(it0["radius"]) - 0.005
for end in (0.0, 180.0):
    pts = [c[:2] + 0.055 * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
           for a in (h + end + {direction} * k for k in (70, 60, 50, 40, 30, 20, 10, 0, -5))]
    arm = near_arm(float(pts[0][0])) if reachable(near_arm(float(pts[0][0])), (pts[0][0], pts[0][1], z + 0.08),
                                                     dict(pitch=P, yaw=0.0)) else G
    if go(arm, (pts[0][0], pts[0][1], z + 0.08), pitch=P, yaw=0.0, grip="close") is None:
        continue
    try_goto(arm, (pts[0][0], pts[0][1], z), gentle=True)
    for p in pts[1:]:
        try_goto(arm, (p[0], p[1], z), gentle=True)
    log("blind: swept", arm, "from", round(h + end + {direction} * 70, 1), "to", round(h + end, 1))
    try_goto(arm, (pts[-1][0], pts[-1][1], z + 0.08))
    robot.gripper(arm, "open")
    robot.home(arm)
wait_s(1.0)
'''


#: take the marker again where the start facts say it was laid (along the diagonal over the drawer's middle) and lay
#: it in again (a second let-go)
REGRASP_MIDDLE = '''
# %%
h = wrap((place_yaw if place_yaw is not None else DIAG_YAWS[0]) + 90.0, 90.0)
r = float(it0["radius"])
floor = float(d0["inside"]["min"][2])
lay = dict(it0, center=[float(dc[0]), float(dc[1]), floor + r],
           axis=[math.cos(math.radians(h)), math.sin(math.radians(h)), 0.0],
           box=dict(it0["box"], min=[float(dc[0]) - 0.05, float(dc[1]) - 0.05, floor],
                    max=[float(dc[0]) + 0.05, float(dc[1]) + 0.05, floor + 2 * r]))
held2, below2 = take(G, lay, floor, rim0 + 0.06, pitches=(P, 60.0, 45.0))
log("blind: taken again", held2)
if held2:
    put_in(G, below2)
robot.home(G)
wait_s(1.0)
'''

#: let it go on the table first (to use up a slide on drop), take it again where it lay, then as PLACE
TABLE_FIRST = '''
# %%
held0, _ = take(G, it0, table, table + 0.05) if G else (False, 0.0)
c0 = it0["center"]
try_goto(G, (c0[0], c0[1], grasp_z(c0, table) + 0.003), gentle=True)
robot.gripper(G, "open")
wait_s(0.5)
try_goto(G, (c0[0], c0[1], table + 0.15))
wait_s(1.0)
log("blind: let go on the table first", held0)
''' + PLACE

POLICIES = {
    "press": PRESS + PUSH,
    "press_middle": PLACE + PRESS_MIDDLE + PUSH,
    "sweep_cw": PLACE + sweep(1.0) + PUSH,
    "sweep_ccw": PLACE + sweep(-1.0) + PUSH,
    "table_first": TABLE_FIRST + PUSH,
    "regrasp_middle": PLACE + REGRASP_MIDDLE + PUSH,
}
