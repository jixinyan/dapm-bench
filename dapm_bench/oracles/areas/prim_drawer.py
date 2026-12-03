# Drawer primitives of the generic oracle: open a drawer by its handle (the step a ClosedPlace drawer's ``reveal``
# fact names), take an item lying in an open drawer (pick how "from_drawer"). Copied from the drawer cell of the
# demo's oracles/drawer_fetch.py (vendor/SOURCES.md); a place's pull facts (the demo's drawer["reveal"]) are under
# "pull" here, since "reveal" is the place's step list. Runs after prim_core.py; defines functions only.
# %%
def opening_for(width, margin=0.03):
    """The gripper opening that leaves ``margin`` (m) beside an object ``width`` wide (gap = 0.11 * opening - 0.02).
    (oracles/drawer_fetch.py)"""
    return float(min(1.0, (width + margin + 0.02) / 0.11))


def pull_drawer(arm, drawer):
    """Grasp the drawer's handle bar level (fingers pointing into the cabinet, closing vertically) towards the
    table's middle, and pull it out to its stop. Returns True when the pull ran. (oracles/drawer_fetch.py)"""
    h, rv = drawer["handle"], drawer["pull"]
    span = rv["handle_half_span"]
    x = float(h[0] - (0.45 * span if h[0] > 0 else -0.45 * span))
    y, z = float(h[1]) - 0.006, float(h[2])
    dy = float(rv["motion"][1])
    for roll in (90, -90):
        ang = dict(pitch=0, yaw=0, roll=roll)
        if all(reachable(arm, p, ang) for p in ((x, y - 0.07, z), (x, y, z), (x, y + dy, z))):
            break
    else:
        log("pull: unreachable", arm, round(x, 3), round(y, 3), round(z, 3))
        return False
    # in front of the handle by a free swing (the arm may come from far), then straight in
    if try_goto(arm, (x, y - 0.12, z + 0.03), grip="open", path="swing", **ang) is None:
        return False
    if try_goto(arm, (x, y - 0.07, z)) is None:
        return False
    if try_goto(arm, (x, y, z), gentle=True) is None:
        return False
    robot.gripper(arm, "close")
    m = try_goto(arm, (x, y + dy, z), path="line", gentle=True, contact=True)
    open_grip(arm)                                    # (prim_core: a refused open no longer ends the step)
    back_off(arm, (x, y + dy, z))
    log("pulled", arm, "to", m.at if m is not None else None)
    return m is not None


def back_off(arm, at):
    """From a handle, straight back towards the robot and up, clear of the drawer (a free swing from the handle
    could sweep the drawer shut). (oracles/drawer_fetch.py)"""
    x, y, z = at
    for path in ("auto", "swing"):
        if try_goto(arm, (x, y - 0.05, z), path=path) is not None:
            break
    for path in ("auto", "swing"):
        if try_goto(arm, (x, y - 0.08, z + 0.12), path=path) is not None:
            break


def reach_in(arm, x, y, z, drawer, pitches=(75, 60, 90), opening=1.0, carry=0.0, rolls=None):
    """Bring the gripper over the drawer's front panel, above (x, y), then straight down to z (inside the drawer).
    Returns the angles used, or None. ``rolls``: the wrist rolls to try in turn; by default roll 180 first for a
    point near the back (the wrist camera towards the robot, off the cabinet's face), else roll 0.
    (oracles/drawer_fetch.py)"""
    rim = max(drawer["inside"]["max"][2], drawer["pull"]["front_top_z"])
    over = rim + 0.035 + carry
    front = (x, drawer["pull"]["front_y"] - 0.05, over)
    if rolls is None:
        near_front = y - drawer["inside"]["min"][1] < drawer["face_y"] - y
        rolls = (0, 180) if near_front else (180, 0)
    for roll in rolls:
        for pitch in pitches:
            ang = dict(pitch=pitch, yaw=0, roll=roll)
            if reachable(arm, front, ang) and reachable(arm, (x, y, over), ang) and reachable(arm, (x, y, z), ang):
                break
        else:
            continue
        break
    else:
        log("reach in: unreachable", arm, round(x, 3), round(y, 3), round(z, 3))
        return None
    if try_goto(arm, front, grip=opening, path="swing", **ang) is None:
        return None
    if try_goto(arm, (x, y, over), gentle=True) is None:
        return None
    if try_goto(arm, (x, y, z), gentle=True) is None:
        return None
    return ang


def lift_out(arm, x, y, below, drawer, ang=None):
    """Lift what the gripper holds clear of the drawer's walls and front panel, and back out towards the robot.
    (oracles/drawer_fetch.py)"""
    rim = max(drawer["inside"]["max"][2], drawer["pull"]["front_top_z"])
    clear = rim + below + 0.02
    if try_goto(arm, (x, y, clear), gentle=True) is None and ang is not None:
        for pitch in (75, 60):
            if pitch < ang["pitch"] and try_goto(arm, (x, y, clear), gentle=True, pitch=pitch, yaw=ang["yaw"],
                                                 roll=ang["roll"]) is not None:
                break
    try_goto(arm, (x, y - 0.10, clear), gentle=True)


def front_clearance(pitch):
    """How far behind the inside of a drawer's front panel the grasp point must stay when the fingers reach down
    below the panel's top at this pitch. (oracles/drawer_fetch.py)"""
    p = math.radians(pitch)
    return 0.0305 * math.sin(p) + 0.073 * math.cos(p) + 0.005


def reach_item(arm, item, drawer, pitches=(75, 60, 90), margin=0.03, front_clear=False, rolls=None):
    """Bring the open gripper down around an item lying in an open drawer (the fingers closing across x), the
    first of ``pitches`` that works. Returns (angles, grasp point) or None. (oracles/drawer_fetch.py)"""
    x = item["center"][0]
    z = max(item["max"][2] - 0.012, drawer["inside"]["min"][2] + 0.015)
    opening = opening_for(item["max"][0] - item["min"][0], margin)
    c = item["center"][1]
    for pitch in pitches:
        y = max(item["min"][1] + 0.015, min(c, drawer["face_y"] - 0.035))
        if front_clear:
            y = max(y, drawer["inside"]["min"][1] + front_clearance(pitch))
            if y - c > 0.02 and y > item["max"][1] - 0.02:
                continue
        ang = reach_in(arm, x, y, z, drawer, (pitch,), opening, rolls=rolls)
        if ang is not None:
            return ang, (x, y, z)
    return None


def pick_from_drawer(arm, item, drawer, pitches=(75, 60, 90), margin=0.03, front_clear=False, rolls=None):
    """Take an item lying in an open drawer from above and lift it out. Returns how far the grasp point is above
    the item's bottom, or None. (oracles/drawer_fetch.py; the close through prim_core.close_grip)"""
    r = reach_item(arm, item, drawer, pitches, margin, front_clear, rolls)
    if r is None:
        return None
    ang, (x, y, z) = r
    held = close_grip(arm)
    below = z - item["min"][2]
    lift_out(arm, x, y, below, drawer, ang)
    log("pick", arm, "pitch", ang["pitch"], "holding", held)
    return below if held else None


def op_open_drawer(args, facts):
    """Pull the place's drawer open: the arm away from the cabinet first (it reaches the handle from the table's
    middle), the near one if it cannot; the arm that pulled goes home, out of the way of the look and the pick."""
    drawer = facts["places"][int(args["place"])]
    near = near_arm(drawer["inside"]["center"][0])
    for arm in (other(near), near):
        if S["holding"] == arm:
            continue
        try:
            pulled = pull_drawer(arm, drawer)
        except Exception as e:  # noqa: BLE001 - a blocked arm (a tall object in its way): the other one tries
            log("pull failed", arm, type(e).__name__, str(e)[:120])
            pulled = False
            open_grip(arm)
        robot.home(arm)
        if pulled:
            return
        drawer = O()["places"][int(args["place"])]       # where the drawer is now (a partial pull moved it)
    log("open_drawer: no arm pulled place", args["place"])


def _pick_from_drawer(arm, obj, facts):
    below = pick_from_drawer(arm, obj, facts["places"][int(facts["target_place"])])
    S["below"] = below
    return below is not None


OPS["open_drawer"] = op_open_drawer
PICKERS["from_drawer"] = _pick_from_drawer


def _pick_in_drawer(arm, obj, facts):
    """Take an item from among others in an open drawer: straight down first, the gripper opened only a little
    wider than the item, the grasp point kept back from the front panel, the wrist at roll 0 first wherever the
    item lies. (oracles/in_drawer_pick.py; its roll 180 near the back held 1 of 11 T03 back-slot seeds against
    about half at roll 0, measured 2026-11-24)"""
    below = pick_from_drawer(arm, obj, facts["places"][int(facts["target_place"])], pitches=(90, 75, 60),
                             margin=0.012, front_clear=True, rolls=(0, 180))
    S["below"] = below
    return below is not None


PICKERS["in_drawer"] = _pick_in_drawer
