# wait_until_open: the oracle waits for the event by watching. It reads the facts now (O()) once a second until they
# say the door is open (it never knows when that will be: the task tells only the door's angle now), lets the
# door finish its swing, and reads the facts again (the item's place among them: the door is opaque). Then it takes
# the item out with the right arm: the hand level (pitch 0), fingers closing across the item round its middle,
# coming in on a straight line from in front, turned a little if that keeps its path clear of the door and of the
# opening's sides (checked in plan view before it moves). When no straight way in is clear (the door stopped half
# open and stands across the opening), it first swings the door open wider: a closed hand pointing down comes in
# behind the door (on its inner side, from above), pushes it round on the door's arc to WIDE_DEG and goes back up;
# then the oracle reads the door again and plans anew.
# It lifts the item a little, draws it straight back out, carries it to the plate, sets it down level and lets go.
# The door stays open only for a while, so it acts at once. With frozen facts (the deletion check) the door it knows
# of never opens: it waits until its deadline and gives up.
# %%
ARM = "right"
WAIT_UNTIL_S = 400.0             # give up waiting at this simulated time (the door opens by 350 s at the latest)
BACK = 0.10                      # the straight approach starts this far back along the pointing direction
LIFT = 0.015                     # the item is lifted this far off the cavity floor before it is drawn out
FINGERS = 0.02                   # the fingertips reach this far past the grasp point
HAND_HALF = 0.065                # half the open hand's width (the fingers' span), and a margin, plan view
HAND_LONG = 0.16                 # what of the hand lies behind the grasp point, plan view (the forearm goes off to
                                 # the right, the arm's side, away from the door)
DOOR_HALF = 0.035                # half the door's thickness, and a margin
YAWS = (0, 5, 10, 15, 20, 25, 30, -5, -10)
WIDE_DEG = 86.0                  # a door in the way is pushed open to this angle
PUSH_IN = 0.035                  # the pushing hand's path, from the door's mid-plane (inside it: it pushes)
PUSH_FREE = 0.08                 # where the hand comes down, clear of the door's inner face
PUSH_AT = (0.6, 0.75, 0.9)       # where along the door (from the hinge, a fraction of its width) the hand may push:
                                 # nearer the hinge keeps it clear of the other arm out in front
S = {"held": False, "widened": 0}


def now():
    """Simulated time from the robot's step count (0.2 s a step)."""
    return robot.state().step * 0.2


def pointing(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([-math.sin(a), math.cos(a), 0.0])


def seg_dist(p, a, b):
    """Plan-view distance from point p to segment ab."""
    p, a, b = (np.asarray(v, float)[:2] for v in (p, a, b))
    ab = b - a
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-12))))
    return float(np.linalg.norm(p - (a + t * ab)))


def hand_points(grasp, yaw_deg, back):
    """Plan-view points of the open hand over its approach: from ``back`` behind the grasp to the grasp."""
    u = pointing(yaw_deg)
    n = np.array([-u[1], u[0], 0.0])
    return [np.asarray(grasp, float) + s * u + w * n for s in np.linspace(-(HAND_LONG + back), FINGERS, 25)
            for w in np.linspace(-HAND_HALF, HAND_HALF, 7)]


def clear_of(info, grasp, yaw_deg, back):
    """The hand's approach keeps clear of the open door and of the opening's sides (plan view)."""
    mw = info["microwave"]
    rv = mw["reveal"]
    hinge, radius, q = np.array(rv["hinge"], float), float(rv["radius"]), math.radians(info["door_deg"])
    edge = hinge + radius * np.array([math.cos(q), -math.sin(q), 0.0])
    lo, hi = mw["inside"]["min"], mw["inside"]["max"]
    front = float(mw["front_y"])
    for p in hand_points(grasp, yaw_deg, back):
        if seg_dist(p, hinge, edge) < DOOR_HALF:
            return False
        if p[1] > front - 0.01 and not (lo[0] + 0.005 < p[0] < hi[0] - 0.005):
            return False
    return True


def reaches(arm, p, **kw):
    try:
        return bool(robot.goto(arm, [float(v) for v in p], dry_run=True, **{"path": "swing", **kw}).reached)
    except Exception:  # noqa: BLE001
        return False


def settled():
    """Read the door until it stands still; the facts then."""
    info = O()
    last = info["door_deg"]
    while True:
        robot.wait(2)
        info = O()
        if abs(info["door_deg"] - last) < 0.3:
            return info
        last = info["door_deg"]


def plan(info):
    """(grasp point, yaw) of a clear, reachable straight way in to the item, or (grasp, None)."""
    it = info["item"]
    c = np.array(it["center"], float)
    ceiling = float(info["microwave"]["inside"]["max"][2])
    gz = min(float(it["bottom_z"]) + 0.5 * float(it["height"]), ceiling - 0.105)
    grasp = np.array([c[0], c[1], gz])
    for yw in YAWS:
        if not clear_of(info, grasp, yw, BACK):
            continue
        pre = grasp - BACK * pointing(yw)
        if reaches(ARM, grasp, pitch=0, yaw=yw) and reaches(ARM, pre, pitch=0, yaw=yw) and \
                reaches(ARM, grasp + [0, 0, LIFT], pitch=0, yaw=yw):
            return grasp, yw
    return grasp, None


def door_point(info, q_deg, along, off):
    """A point ``along`` from the hinge on the door's plane at angle ``q_deg``, ``off`` out from it on its inner side
    (the cavity's side), at the handle's height."""
    rv = info["microwave"]["reveal"]
    hinge, q = np.array(rv["hinge"], float), math.radians(q_deg)
    p = hinge + along * np.array([math.cos(q), -math.sin(q), 0.0]) + off * np.array([math.sin(q), math.cos(q), 0.0])
    p[2] = float(rv["grasp"][2])
    return p


def push_plan(info, arm):
    """(points reached, start, arc, yaw) of the longest push along the door's arc this arm can make: where along the
    door it pushes and its yaw are chosen so that most of the arc, from the start, is within reach."""
    q0 = float(info["door_deg"])
    radius = float(info["microwave"]["reveal"]["radius"])
    qs = list(np.arange(q0 + 8.0, WIDE_DEG, 8.0)) + [WIDE_DEG]
    best = (0, None, [], None)
    for frac in PUSH_AT:
        start = door_point(info, q0, frac * radius, PUSH_FREE)
        arc = [door_point(info, q, frac * radius, PUSH_IN) for q in qs]
        for yw in (0, -45, 45, 90):
            if not (reaches(arm, start + [0, 0, 0.10], pitch=90, yaw=yw) and reaches(arm, start, pitch=90, yaw=yw)):
                continue
            n = 0
            while n < len(arc) and reaches(arm, arc[n], pitch=90, yaw=yw):
                n += 1
            if n > best[0]:
                best = (n, start, arc[:n], yw)
            if n == len(arc):
                return best
    return best


def widen(info):
    """Push the door open (towards WIDE_DEG) from its inner side, hand pointing down, closed; True if it moved."""
    q0 = float(info["door_deg"])
    for arm in ("right", "left"):
        n, start, arc, yw = push_plan(info, arm)
        if not n:
            continue
        log("push the door with", arm, "yaw", yw, "from", round(q0, 1), "deg through", n, "points; start",
            start.round(3).tolist())
        if try_goto(arm, start + [0, 0, 0.10], pitch=90, yaw=yw, grip="close", path="swing") is None:
            continue
        try_goto(arm, start, gentle=True, path="line")
        for p in arc:
            if try_goto(arm, p, path="line", contact=True) is None:
                break
        at = np.array(robot.state()[arm].at, float)
        q_end = math.radians(O()["door_deg"])
        away = at + 0.05 * np.array([math.sin(q_end), math.cos(q_end), 0.0])     # off the door's inner face
        try_goto(arm, away, path="line")
        try_goto(arm, away + [0, 0, 0.06], path="line")
        robot.home(arm)
        after = settled()
        log("door now", round(after["door_deg"], 1), "deg")
        return after["door_deg"] > q0 + 3.0
    log("no arm reaches round the door")
    return False


o = O()
log("start: door", round(o["door_deg"], 1), "open", o["door_open"], "item", o["item"])

# %%
# watch the door: once a second, until it is open (or the oracle gives up)
while not O()["door_open"] and now() < WAIT_UNTIL_S:
    robot.wait(5)
info = settled() if O()["door_open"] else O()
if info["door_open"]:
    log("door open at", round(info["t"], 1), "s:", round(info["door_deg"], 1), "deg; item", info["item"])
else:
    log("the door never opened (waited until", round(now(), 1), "s)")

# %%
if info["door_open"]:
    grasp, yaw = plan(info)
    while yaw is None and S["widened"] < 2:
        S["widened"] += 1
        log("no clear way in past the door at", round(info["door_deg"], 1), "deg: swing it wider")
        if not widen(info):
            break
        info = O()
        grasp, yaw = plan(info)
    log("grasp", grasp.round(3).tolist(), "yaw", yaw)
    if yaw is not None:
        u = pointing(yaw)
        pre = grasp - BACK * u
        if try_goto(ARM, pre, pitch=0, yaw=yaw, roll=0, grip="open", path="swing") is not None:
            try_goto(ARM, grasp, pitch=0, yaw=yaw, gentle=True, path="line")
            g = robot.gripper(ARM, "close")
            log("holding", g.holding)
            S["held"] = bool(g.holding)

# %%
if S["held"]:
    it = O()["item"]
    st = robot.state()[ARM]
    at = np.array(st.at, float)
    below = float(at[2] - it["bottom_z"])            # how far the hand is above the item's bottom
    try_goto(ARM, at + [0, 0, LIFT], gentle=True, path="line")
    front = float(info["microwave"]["front_y"])
    out_by = max(0.0, (float(it["center"][1]) + 0.5 * float(it["diameter"])) - (front - 0.04))
    back_to = at + [0, 0, LIFT] - u * (out_by / max(u[1], 0.3))
    try_goto(ARM, back_to, gentle=True, path="line")
    try_goto(ARM, back_to + [0, 0, 0.08], gentle=True, path="line")
    p = O()["plate"]
    top = float(p["max"][2])
    px, py = float(p["center"][0]), float(p["center"][1])
    hand_z = top + below + 0.012
    for yw in (yaw, 0, 10, -10, 20, -20, 30):
        if reaches(ARM, [px, py, hand_z], pitch=0, yaw=yw):
            break
    try_goto(ARM, [px, py, hand_z + 0.08], pitch=0, yaw=yw, gentle=True)
    try_goto(ARM, [px, py, hand_z], gentle=True, path="line")
    robot.gripper(ARM, "open")
    wait_s(0.5)
    try_goto(ARM, np.array([px, py, hand_z]) - 0.10 * pointing(yw), path="line")
    robot.home(ARM)
    wait_s(1.0)
    f = O()
    log("done: on plate", f["on_plate"])
