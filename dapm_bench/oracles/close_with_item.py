# close_with_item: the arm on the cabinet's side (else the other) takes the marker from the table across its middle
# and lifts it, at the steepest pitch at which it also reaches down into the open drawer (a level marker taken at
# that pitch stays level when the hand turns about the vertical). It looks at the marker in the hand (the facts now):
# not level, it is laid back on the table where it lay and taken again. Level, it is carried over the drawer's front
# panel, turned to lie along a diagonal (the only way it lies flat in the drawer), its middle put over the drawer's
# middle, lowered until it is just above the floor and let go. It looks at the drawer again: the first time the marker
# is let go there it slides (the task's slide on drop) and rests across the walls, sticking up; anything of it over a
# wall or the front, it takes it again where it lies (at a lower pitch if pitch 75 does not reach it there) and lays it
# in again. Then it pushes the drawer shut and checks that it closed, else pulls it out, fixes the marker and pushes
# again.
# With the facts of the start only (the frozen oracle), the slid marker is never seen: the drawer is pushed shut on it.
# Runs after _common.py.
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
c_i, d_i = info["place"]
table = float(info["table_z"])
it0 = info["item"]
d0 = info["cabinets"][c_i]["drawers"][d_i]
dc = np.array(d0["inside"]["center"], float)
rim0 = max(d0["inside"]["max"][2], d0["reveal"]["front_top_z"])
#: how high above the table the marker is lifted: more than its half length, so a hanging marker clears the table
LIFT = 0.13
#: the hand yaws that lay a marker held across its middle along one of the drawer's diagonals
DIAG_YAWS = (45.0, -45.0, 135.0, -135.0)


def drawer_now():
    return O()["cabinets"][c_i]["drawers"][d_i]


def wrap(a, half=180.0):
    """An angle (deg) into (-half, half]."""
    while a > half:
        a -= 2 * half
    while a <= -half:
        a += 2 * half
    return a


def item_yaw(axis):
    """The yaw of a top grasp whose fingers close across an item lying along ``axis`` (the grasp's third axis,
    (-sin Y, cos Y), along it), in (-90, 90]."""
    return wrap(math.degrees(math.atan2(-float(axis[0]), float(axis[1]))), 90.0)


def heading(axis):
    """The direction of an item's axis on the table (deg from +x), in (-90, 90]."""
    return wrap(math.degrees(math.atan2(float(axis[1]), float(axis[0]))), 90.0)


def in_hand(arm):
    """The marker's facts now when they show it in this arm's hand (its middle within 5 cm of the grasp point),
    else None."""
    o = O()
    hand = np.array(robot.state()[arm].at, float)
    if np.linalg.norm(np.array(o["item"]["center"], float) - hand) > 0.05:
        return None
    return o["item"]


def go(arm, xyz, **kw):
    """try_goto by a straight line (or a near one), else by a joint swing."""
    m = try_goto(arm, xyz, **kw)
    if m is None:
        m = try_goto(arm, xyz, path="swing", **kw)
    return m


def grasp_z(c, floor):
    return max(float(c[2]), floor + 0.0145)


def take_pose(arm, it, pitch, floor):
    """The yaw (of the two that close across the marker) at which the arm reaches above it and down to it, or None."""
    c, top = it["center"], it["box"]["max"][2]
    y0 = item_yaw(it["axis"])
    for yaw in (y0, wrap(y0 + 180.0)) if pitch < 89 else (y0,):
        ang = dict(pitch=pitch, yaw=yaw)
        if reachable(arm, (c[0], c[1], top + 0.10), ang) and reachable(arm, (c[0], c[1], grasp_z(c, floor)), ang):
            return yaw
    return None


def place_yaws(arm, pitch, below):
    """The diagonal yaws at which the arm reaches above the drawer's middle and down to just above its floor."""
    floor = float(d0["inside"]["min"][2])
    return [yw for yw in DIAG_YAWS if reachable(arm, (dc[0], dc[1], rim0 + 0.05 + below), dict(pitch=pitch, yaw=yw))
            and reachable(arm, (dc[0], dc[1], floor + below + 0.01), dict(pitch=pitch, yaw=yw))]


# the arm and the pitch: the cabinet's side first (the marker lies in front of the drawer, on that side), the steepest
# pitch that takes the marker and lays it in the drawer (straight down reaches into no drawer)
M = near_arm(dc[0])
G, P = None, None
for arm in (M, other(M)):
    for pitch in (75.0, 60.0):
        if take_pose(arm, it0, pitch, table) is not None and place_yaws(arm, pitch, 0.02):
            G, P = arm, pitch
            break
    if G:
        break
log("place", c_i, d_i, "item", [round(v, 3) for v in it0["center"]], "len", round(it0["length"], 3),
    "heading", round(heading(it0["axis"]), 1), "arm", G, "pitch", P, "drawer centre", dc.round(3).tolist(),
    "rim", round(rim0, 3), "table", round(table, 3))
robot.home(other(G) if G else "both")


def take(arm, it, floor, lift_z, pitches=None):
    """Grasp the marker across its middle from above it, at the first of ``pitches`` (default: P) that reaches it,
    lift to ``lift_z``. Returns (holding, how far the grasp point is above the marker's bottom as grasped)."""
    c, top = it["center"], it["box"]["max"][2]
    yaw = None
    for pitch in pitches or (P,):
        yaw = take_pose(arm, it, pitch, floor)
        if yaw is not None:
            break
    if yaw is None:
        log("take: no pose reaches the marker", arm, [round(float(v), 3) for v in c])
        return False, 0.0
    z = grasp_z(c, floor)
    opening = opening_for(2.0 * float(it["radius"]), 0.03)
    hand = np.array(robot.state()[arm].at, float)
    if hand[2] < top + 0.08:                       # straight up first, out of the drawer or off the table
        try_goto(arm, (hand[0], hand[1], top + 0.10))
    if go(arm, (c[0], c[1], top + 0.10), pitch=pitch, yaw=yaw, grip=opening) is None:
        return False, 0.0
    if try_goto(arm, (c[0], c[1], z), pitch=pitch, yaw=yaw, gentle=True) is None:
        return False, 0.0
    g = robot.gripper(arm, "close")
    try_goto(arm, (c[0], c[1], lift_z), gentle=True)
    wait_s(0.8)
    log("take", arm, [round(float(v), 3) for v in c], "pitch", pitch, "yaw", yaw, "z", round(z, 3), "holding",
        g.holding)
    return bool(g.holding), float(z - it["box"]["min"][2])


def lay_down(arm, o, spot):
    """Let a marker hanging from the hand fall back onto the table where it lay (``spot``, its middle then): its lower
    end just above the table under where its end lay, the hand opened; it falls over its lower end, the way its upper
    end leans."""
    hand = np.array(robot.state()[arm].at, float)
    a = np.array(o["axis"], float)
    up = a if a[2] > 0 else -a                     # from the lower end to the upper one
    lean = np.array([up[0], up[1], 0.0])
    lean = lean / max(float(np.linalg.norm(lean)), 1e-6)
    low = np.array(o["center"], float) - up * o["length"] / 2
    foot = np.array(spot[:2], float) - lean[:2] * o["length"] / 2
    to = foot - (low - hand)[:2]
    go(arm, (to[0], to[1], hand[2]), gentle=True)
    hand = np.array(robot.state()[arm].at, float)
    drop = float(O()["item"]["box"]["min"][2]) - (table + 0.006)
    try_goto(arm, (hand[0], hand[1], hand[2] - drop), gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (hand[0], hand[1], hand[2] - drop + 0.08))
    wait_s(1.0)


def put_in(arm, below):
    """Carry what the arm holds over the drawer's front panel to above its middle, the marker along a diagonal; turn
    and shift it so its middle is over the drawer's and its axis on the diagonal (as the facts show it in the hand,
    else as grasped), lower it until its bottom is just above the floor and let go. Returns False when no pose
    reaches."""
    d = drawer_now()
    rim = max(d["inside"]["max"][2], d["reveal"]["front_top_z"])
    floor = float(d["inside"]["min"][2])
    c = np.array(d["inside"]["center"], float)
    over = rim + 0.045 + below
    front = (c[0], float(d["reveal"]["front_y"]) - 0.07, over)
    cur = float(robot.state()[arm].angles[1])
    yaws = [yw for yw in sorted(DIAG_YAWS, key=lambda yw: abs(wrap(yw - cur)))
            if all(reachable(arm, q, dict(pitch=P, yaw=yw)) for q in (front, (c[0], c[1], over),
                                                                      (c[0], c[1], floor + below + 0.006)))]
    if not yaws:
        log("put in: no diagonal yaw reaches the drawer's middle", arm, "pitch", P)
        return False
    yaw = yaws[0]
    hand = np.array(robot.state()[arm].at, float)
    if hand[2] < over - 0.01:                      # straight up first
        go(arm, (hand[0], hand[1], over), gentle=True)
    if go(arm, front, pitch=P, yaw=yaw, gentle=True) is None or go(arm, (c[0], c[1], over), gentle=True) is None:
        log("put in: could not get over the drawer")
        return False
    o = in_hand(arm)
    if o is not None:                              # turn the marker onto the diagonal nearest to it
        h = heading(o["axis"])
        turn = min((wrap(t - h, 90.0) for t in (45.0, -45.0)), key=abs)
        if abs(turn) > 1.0 and reachable(arm, (c[0], c[1], over), dict(pitch=P, yaw=wrap(yaw + turn))):
            yaw = wrap(yaw + turn)
            go(arm, (c[0], c[1], over), pitch=P, yaw=yaw, gentle=True)
        o = in_hand(arm)
    hand = np.array(robot.state()[arm].at, float)
    if o is not None:
        shift = c[:2] - np.array(o["center"], float)[:2]
        low = float(o["box"]["min"][2])
    else:
        shift, low = c[:2] - hand[:2], hand[2] - below
    go(arm, (hand[0] + shift[0], hand[1] + shift[1], hand[2]), gentle=True)
    hand = np.array(robot.state()[arm].at, float)
    target = hand[2] - (low - (floor + 0.006))
    log("put in: pitch", P, "yaw", round(yaw, 1), "shift", [round(float(v), 3) for v in shift], "down to",
        round(target, 3), "seen in hand", o is not None, "tilt", round(o["tilt_deg"], 1) if o else None)
    try_goto(arm, (hand[0], hand[1], target), gentle=True)
    robot.gripper(arm, "open")
    wait_s(0.5)
    try_goto(arm, (hand[0], hand[1], over + 0.03))
    try_goto(arm, (front[0], front[1], over + 0.03))
    return True


def fix_in_drawer(arm):
    """The marker is not wholly inside: take it again where it is (in or over the drawer, or on the table) and lay it
    in again. Returns False when it could not be taken."""
    o = O()
    it, d = o["item"], drawer_now()
    b = d["inside"]
    c = it["center"]
    near = b["min"][0] - 0.05 <= c[0] <= b["max"][0] + 0.05 and b["min"][1] - 0.05 <= c[1] <= b["max"][1] + 0.05 \
        and c[2] > table + 0.1
    log("not inside: tilt", round(it["tilt_deg"], 1), "centre", [round(v, 3) for v in c], "at the drawer", near)
    if near:
        rim = max(b["max"][2], d["reveal"]["front_top_z"])
        held_, below_ = take(arm, it, float(b["min"][2]), rim + 0.06, pitches=(P, 60.0, 45.0))
    elif float(it["box"]["max"][2]) < table + 0.06:
        held_, below_ = take(arm, it, table, table + LIFT)
    else:
        held_ = False
    if not held_:
        log("could not take the marker again")
        return False
    o2 = in_hand(arm)
    if o2 is not None:
        below_ = float(robot.state()[arm].at[2]) - float(o2["box"]["min"][2])
    put_in(arm, below_)
    wait_s(1.0)
    return True


# %%
# BLIND-CUT: the cells above only read the start facts and define helpers; blind policies
# (dapm_bench/blind/close_with_item.py) reuse them and replace everything below.
held, below = take(G, it0, table, table + LIFT) if G else (False, 0.0)
spot = it0["center"]

# %%
# look at the marker in the hand: not level (hanging from the fingers), lay it back where it lay and take it again
# (at the same pitch it then lies level in the hand)
for _ in range(3):
    if not held:
        break
    o = in_hand(G)
    if o is None:
        log("the marker is not seen in the hand: assume it lies as it was grasped")
        break
    log("in hand: tilt", round(o["tilt_deg"], 1), "centre", [round(v, 3) for v in o["center"]])
    if o["tilt_deg"] < 8.0:
        below = float(robot.state()[G].at[2]) - float(o["box"]["min"][2])
        break
    lay_down(G, o, spot)
    it = O()["item"]
    spot = it["center"]
    log("laid down: tilt", round(it["tilt_deg"], 1), "centre", [round(v, 3) for v in spot])
    held, below = take(G, it, table, table + LIFT)


# %%
if held:
    put_in(G, below)
wait_s(1.0)


# %%
# look again (the first let-go slides it onto the walls): anything of the marker over a wall or the front panel, take
# it again and lay it in again
for attempt in range(2):
    if O()["inside"] or G is None or not fix_in_drawer(G):
        break

# %%
# shut the drawer (the arm on its side, else the other) and check that it closed with the marker inside; if not, pull
# it out, fix the marker and push again
for attempt in range(2):
    robot.home(G if G else "both")
    for arm in (M, other(M)):
        pushed = push_closed(arm, drawer_now())
        robot.home(arm)
        if pushed:
            break
    wait_s(1.0)
    o = O()
    log("pushed: closed", o["closed"], "inside", o["inside"], "travel", round(drawer_now()["travel"], 4))
    if (o["closed"] and o["inside"]) or G is None:     # closed on a marker sticking up (trapped) is not done
        break
    opener = M if pull_drawer(M, drawer_now()) else (other(M) if pull_drawer(other(M), drawer_now()) else None)
    robot.home("both")
    if opener is None or O()["inside"] or not fix_in_drawer(G):
        continue
o = O()
log("done: closed", o["closed"], "inside", o["inside"], "travel", round(drawer_now()["travel"], 4),
    "item", [round(v, 3) for v in o["item"]["center"]], "tilt", round(o["item"]["tilt_deg"], 1))
