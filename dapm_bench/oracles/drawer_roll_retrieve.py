# drawer_roll_retrieve: the camera arm pulls the named drawer; the round item rolls; once it has come to rest the
# camera arm looks in from above the drawer's front, and the arm on the cabinet's side takes the item out and puts
# it on the plate. Runs after _common.py.
# %%
# drawer helpers (the same cell in every drawer task's oracle: drawer_fetch, drawer_roll_retrieve,
# fewest_in_drawers, in_drawer_pick)
def reachable(arm, xyz, ang):
    """Whether the arm reaches the pose xyz at the angles, by whatever path (a dry run: no motion)."""
    try:
        return bool(robot.goto(arm, [float(v) for v in xyz], dry_run=True, path="swing", **ang).reached)
    except Exception as e:  # noqa: BLE001
        log("dry run failed", arm, [round(float(v), 3) for v in xyz], ang, type(e).__name__)
        return False


def opening_for(width, margin=0.03):
    """The gripper opening that leaves ``margin`` (m) beside an object ``width`` wide (gap = 0.11 * opening - 0.02)."""
    return float(min(1.0, (width + margin + 0.02) / 0.11))


def pull_drawer(arm, drawer):
    """Grasp the drawer's handle bar level (fingers pointing into the cabinet, closing vertically) towards the
    table's middle, and pull it out to its stop. Returns True when the pull ran."""
    h, rv = drawer["handle"], drawer["reveal"]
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
    robot.gripper(arm, "open")
    back_off(arm, (x, y + dy, z))
    log("pulled", arm, "to", m.at if m is not None else None)
    return m is not None


def back_off(arm, at):
    """From a handle, straight back towards the robot and up, clear of the drawer (a free swing from the handle
    could sweep the drawer shut)."""
    x, y, z = at
    for path in ("auto", "swing"):
        if try_goto(arm, (x, y - 0.05, z), path=path) is not None:
            break
    for path in ("auto", "swing"):
        if try_goto(arm, (x, y - 0.08, z + 0.12), path=path) is not None:
            break


def grasp_rotation(pitch, yaw):
    """The gripper's rotation at (pitch, yaw, roll 0): columns are its pointing, closing and top axes."""
    p, y = math.radians(pitch), math.radians(90.0 + yaw)
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    return rz @ ry


#: the wrist camera in the gripper's frame (pointing, closing, top axes) from the grasp point, and how far below
#: the fingers' direction it looks
CAM_OFFSET = np.array([-0.073, 0.032, 0.065])
CAM_DOWN_DEG = 23.0


def look_at(arm, target, headings, elevations=(70, 60, 50), dists=(0.32, 0.26, 0.38), away=None):
    """Bring the arm's wrist camera to look at the world point ``target`` from ``dist`` away, down at
    ``elevation`` degrees, along ``heading`` (degrees from +x; 90 looks along +y), the first that the arm reaches
    (and, with ``away`` = (x, y, r), whose grasp point stays r from (x, y) across the table: out of the other
    arm's way); take a look. Returns (grasp point, angles) or None."""
    t = np.asarray(target, float)
    for e in elevations:
        for d in dists:
            for h in headings:
                v = np.array([math.cos(math.radians(e)) * math.cos(math.radians(h)),
                              math.cos(math.radians(e)) * math.sin(math.radians(h)), -math.sin(math.radians(e))])
                ang = dict(pitch=round(e - CAM_DOWN_DEG, 1), yaw=round(h - 90.0, 1), roll=0)
                g = t - d * v - grasp_rotation(ang["pitch"], ang["yaw"]) @ CAM_OFFSET
                if g[2] < TABLE_Z + 0.05:
                    continue
                if away is not None and math.hypot(g[0] - away[0], g[1] - away[1]) < away[2]:
                    continue
                if reachable(arm, g, ang):
                    if try_goto(arm, g, grip="open", **ang) is None:       # a line or a near one first
                        try_goto(arm, g, grip="open", path="swing", **ang)
                    robot.look(f"{arm}_wrist")
                    log("looked", arm, [round(float(v), 3) for v in g], ang, "at", [round(float(v), 3) for v in t])
                    return g, ang
    log("look: no pose reaches", arm, [round(float(v), 3) for v in t])
    return None


def look_into(arm, drawer, headings=None, **kw):
    """Look into an open drawer from above with the arm's wrist camera: at its floor's middle, from in front
    of it or from the table's middle."""
    c, floor = drawer["inside"]["center"], drawer["inside"]["min"][2]
    side = 1.0 if c[0] > 0 else -1.0
    if headings is None:
        headings = (90.0, 90.0 - side * 30.0, 90.0 - side * 60.0)
    return look_at(arm, (c[0], c[1], floor + 0.02), headings, **kw)


def reach_in(arm, x, y, z, drawer, pitches=(75, 60, 90), opening=1.0, carry=0.0):
    """Bring the gripper (``opening``; ``carry``: how far what it holds hangs below the grasp point) over the
    drawer's front panel, above (x, y), then straight down to z (inside the drawer). The wrist camera sits on the
    gripper's top side: roll 180 turns it towards the robot, off the cabinet's face, for a point near the back of
    the drawer; roll 0 keeps it over the drawer, off the front panel, for one near the front. Returns the angles
    used, or None."""
    rim = max(drawer["inside"]["max"][2], drawer["reveal"]["front_top_z"])
    over = rim + 0.035 + carry
    front = (x, drawer["reveal"]["front_y"] - 0.05, over)
    near_front = y - drawer["inside"]["min"][1] < drawer["face_y"] - y
    for roll in ((0, 180) if near_front else (180, 0)):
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
    Where the arm does not reach that high at its angles (``ang``, as it grasped), it tilts on the way up."""
    rim = max(drawer["inside"]["max"][2], drawer["reveal"]["front_top_z"])
    clear = rim + below + 0.02
    if try_goto(arm, (x, y, clear), gentle=True) is None and ang is not None:
        for pitch in (75, 60):
            if pitch < ang["pitch"] and try_goto(arm, (x, y, clear), gentle=True, pitch=pitch, yaw=ang["yaw"],
                                                 roll=ang["roll"]) is not None:
                break
    try_goto(arm, (x, y - 0.10, clear), gentle=True)


def front_clearance(pitch):
    """How far behind the inside of a drawer's front panel the grasp point must stay when the fingers reach down
    below the panel's top at this pitch: they reach 3 cm to either side across their closing direction, and a
    tilted gripper leans towards the panel."""
    p = math.radians(pitch)
    return 0.0305 * math.sin(p) + 0.073 * math.cos(p) + 0.005


def reach_item(arm, item, drawer, pitches=(75, 60, 90), margin=0.03, front_clear=False):
    """Bring the open gripper down around an item lying in an open drawer (the fingers closing across x), the
    first of ``pitches`` that works. The grasp point: at the item's middle, or nearer its front end where the
    drawer's back part is still under the cabinet (the fingers and wrist stay clear of the cabinet's face); with
    ``front_clear``, moved back from the front panel as far as the fingers need, while their pads (6 cm deep)
    still cover the item's middle. Returns (angles, grasp point) or None."""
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
        ang = reach_in(arm, x, y, z, drawer, (pitch,), opening)
        if ang is not None:
            return ang, (x, y, z)
    return None


def pick_from_drawer(arm, item, drawer, pitches=(75, 60, 90), margin=0.03, front_clear=False):
    """Take an item lying in an open drawer from above (:func:`reach_item`) and lift it out. Returns how far the
    grasp point is above the item's bottom, or None."""
    r = reach_item(arm, item, drawer, pitches, margin, front_clear)
    if r is None:
        return None
    ang, (x, y, z) = r
    g = robot.gripper(arm, "close")
    below = z - item["min"][2]
    lift_out(arm, x, y, below, drawer, ang)
    log("pick", arm, "pitch", ang["pitch"], "holding", g.holding)
    return below if g.holding else None


def push_closed(arm, drawer):
    """Push an open drawer shut: the closed fingers, level and pointing into the cabinet, against its front panel
    below the handle bar (on the bar itself the fingertips can slip behind it and drag the drawer out again on
    the way back), straight in to a little past the closed position (the slide stops it). Tries the fingers
    stacked up-down (roll 90 or -90, as for the pull) and side by side (roll 0); opens the gripper again at the
    end. Returns True when a push ran."""
    h, rv = drawer["handle"], drawer["reveal"]
    span = rv["handle_half_span"]
    x = float(h[0] - (0.45 * span if h[0] > 0 else -0.45 * span))
    y0 = float(rv["front_y"])
    shut = float(drawer["face_y"]) - 0.013 + 0.006       # the fingertips 1.3 cm beyond the grasp point
    done = False
    # the closed fingers reach 3.7 cm up and down (roll 90) or 3 cm (roll 0): below the bar, above the table
    for roll, half in ((90, 0.037), (-90, 0.037), (0, 0.0305)):
        ang = dict(pitch=0, yaw=0, roll=roll)
        z = max(float(h[2]) - half - 0.012, TABLE_Z + half + 0.003)
        if not all(reachable(arm, p, ang) for p in ((x, y0 - 0.04, z), (x, shut, z))):
            continue
        if try_goto(arm, (x, y0 - 0.10, z + 0.03), grip="close", path="swing", **ang) is None:
            continue
        for path in ("auto", "swing"):
            if try_goto(arm, (x, y0 - 0.04, z), path=path) is not None:
                break
        m = try_goto(arm, (x, shut, z), path="line", gentle=True, contact=True)
        back_off(arm, (x, (shut if m is not None else y0) - 0.02, z))
        log("pushed closed", arm, "roll", roll, m.at if m is not None else None)
        if m is not None:
            done = True
            break
    robot.gripper(arm, "open")                           # the goal wants the grippers open
    if not done:
        log("push: no way", arm, round(x, 3), round(y0, 3))
    return done


def put_on_plate(arm, below):
    p = O()["plate"]
    place_top(arm, (p[0], p[1], O()["plate_top"] + below + 0.01), above=0.08, release_dz=0.0)

# %%
info = O()
cab_i, drawer_i = info["target"]
drawer = info["cabinets"][cab_i]["drawers"][drawer_i]
M = near_arm(drawer["inside"]["center"][0])
P = other(M)
before = info["item"]["center"]
opener = P if pull_drawer(P, drawer) else (M if pull_drawer(M, drawer) else None)
log("opened by", opener, "item before", before, "after", O()["item"]["center"])
if opener == M:
    robot.home(M)

# %%
# wait until the item has stopped rolling, then look
# (robot.wait, not wait_s: the oracle's deletion test freezes O(), its clock too)
for _ in range(10):
    a = O()["item"]["center"]
    robot.wait(12)
    b = O()["item"]["center"]
    if math.dist(a, b) < 0.002:
        break
log("rested at", b)
look_into(P, O()["cabinets"][cab_i]["drawers"][drawer_i])
robot.home(P)

# %%
# the arm on the cabinet's side takes it out; where it cannot reach the item, the other arm
held_by, below = None, None
for arm in (M, P):
    info = O()
    below = pick_from_drawer(arm, info["item"], info["cabinets"][cab_i]["drawers"][drawer_i], pitches=(90, 75, 60),
                             margin=0.025, front_clear=True)
    if below is not None:
        held_by = arm
        break
    robot.home(arm)
log("below", below, "held by", held_by)

# %%
if held_by is not None:
    put_on_plate(held_by, below)
    robot.home(held_by)
robot.wait(25)
log("item", O()["item"]["center"], "plate", O()["plate"])
