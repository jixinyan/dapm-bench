# dump_and_find: the arm on the plate's side pinches the bin's far wall by its top edge (hand tilted away from the
# robot, fingers across the wall), lifts it, turns its hand about the left-right axis until the bin, hanging below
# the hand, has its mouth facing down towards the robot, shakes it so the pile pours out, sets the bin down upright
# where nothing lies and, if it can, out of the way from that arm's shoulder to the named thing, then takes the named
# thing to the plate (the other arm fetches it to the front when only that one reaches it or the bin stands in the
# first arm's way). The other arm looks from its side. Waits run on the robot's own clock and "held" is the
# gripper's own sense, so with stale facts (the deletion check) it still acts, on the old state.
# %%
S = {"dumped": False, "held": False, "grip_dz": None, "arm": None}
info = O()
B = info["bin"]
C = B["center"]
ARM = near_arm(info["plate"]["center"][0])
EYE = other(ARM)
SIDE = 1.0 if ARM == "right" else -1.0
log("bin", B, "target", {k: info["target"][k] for k in ("center", "min", "max")}, "in_bin", info["in_bin"])
#: about where each arm's shoulder stands (x, y)
BASES = {"left": (-0.30, -0.42), "right": (0.30, -0.42)}
WAY = 0.15       # the bin's centre at least this far from an arm's way to the named thing (half a bin and a hand)


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def ok(m):
    return m is not None and m.ok


def first_ok(arm, xyz, options, **kw):
    for pitch, yaw, *roll in options:
        if ok(try_goto(arm, xyz, pitch=pitch, yaw=yaw, roll=(roll[0] if roll else 0), dry_run=True, **kw)):
            return (pitch, yaw, *roll)
    return None


def point(pitch, yaw=0.0):
    """The hand's pointing direction (pitch 90: down; pitch 0, yaw 0: away from the robot)."""
    r, w = math.radians(pitch), math.radians(yaw)
    return np.array([-math.sin(w) * math.cos(r), math.cos(w) * math.cos(r), -math.sin(r)])


def way(arm, c, t):
    """How far c (x, y) stands from the arm's way to t: the straight line from its shoulder."""
    b, t, c = np.array(BASES[arm]), np.array(t[:2], float), np.array(c[:2], float)
    d = t - b
    u = float(np.clip(np.dot(c - b, d) / np.dot(d, d), 0.0, 1.0))
    return float(np.linalg.norm(b + u * d - c))


def holding(arm):
    """The gripper's own sense: closed on something (None: the fingers stopped wide open on something wide)."""
    return robot.state()[arm].holding is not False


def lift_out(arm, dz=0.10):
    """Up and towards the robot, as far as the arm reaches from here."""
    for d in ((0, -0.06, dz), (0, -0.10, 0.6 * dz), (SIDE * 0.06, -0.08, 0.6 * dz), (0, -0.04, 0.4 * dz)):
        m = go_by(arm, d, path="line", gentle=True, contact=True)
        if m is not None:
            return m
    return None


# the other arm looks at the bin from its side, high up and out of the way
try_goto(EYE, (-SIDE * 0.30, -0.12, TABLE_Z + 0.38), pitch=55, yaw=-SIDE * 20, path="swing")

# %%
# the far wall's top edge, pinched from above and the robot's side with the fingers across it (roll 90 turns them to
# close along y); the pile stands against the near wall, out of the fingers' way
# the wall's middle (the pile leans on the near wall, so the far half of the bin is clear); ~1 cm thick at its top
g = np.array([C[0], B["max"][1] - 0.007, B["max"][2] - 0.03])       # deep enough that the pinch holds it tipped
try_goto(ARM, g + [0, -0.12, 0.14], pitch=45, yaw=0, roll=90, path="swing")       # ready, clear of the wrist's
GP = None                                                                          # singularity
HOVER = np.array([0.0, 0.01, 0.07])      # straight above the wall, not over the pile (which may stand above the rim)
R0 = 90 if ARM == "left" else -90          # the two arms mirror each other
for p, r in ((60, R0), (45, R0), (75, R0), (60, -R0), (45, -R0), (30, R0)):
    if ok(try_goto(ARM, g + HOVER, pitch=p, yaw=0, roll=r, dry_run=True)) and \
            ok(try_goto(ARM, g, pitch=p, yaw=0, roll=r, dry_run=True)):
        GP = (p, r)
        break
log("bin grasp", np.round(g, 3).tolist(), GP)
P_, R_ = GP or (60, R0)
try_goto(ARM, g + HOVER, pitch=P_, yaw=0, roll=R_, grip=0.55, path="swing", contact=True)
# down onto the wall (the inner finger may push a thing of the pile aside) and pinch it; a pinch that stopped wide
# open sits on the rim, not across the wall: open, up, a little further in or out, again
for dy in (0.0, -0.004, 0.005):
    try_goto(ARM, g + [0, dy, 0], path="line", gentle=True, contact=True)
    robot.gripper(ARM, "close")
    if robot.state()[ARM].holding is True:
        g = g + [0, dy, 0]
        break
    robot.gripper(ARM, 0.55)
    try_goto(ARM, g + HOVER, path="line", gentle=True, contact=True)
log("bin held", robot.state()[ARM].holding)


def pour_point(steep):
    """Where to hold the wall's edge while pouring, and how far to turn: the hand reaches it turning from tilted down
    to pointing up and away (the bin then hangs below and beyond the hand, its mouth facing down towards the robot,
    its lowest point ~14 cm below the hand); the steeper the last turn, the surer the pile slides out."""
    # the steepest turn (~137 degrees) is reached only further from the robot, and what pours out there lands up to
    # 25 cm from the robot's edge of the table, beyond an easy reach: first a turn the hand reaches nearer the robot
    # (~127 degrees, enough for a pile that stands off the bin's floor), the steepest one if that left it in
    near = ((-35, (0.34, 0.30), (0.0, 0.04, -0.03), (SIDE * 0.07, SIDE * 0.17, C[0])),
            (-25, (0.30, 0.34), (0.0, 0.04, -0.03), (SIDE * 0.07, SIDE * 0.17, C[0])))
    far = ((-45, (0.36, 0.38), (0.10, 0.08, 0.12), (SIDE * 0.05, 0.0, -SIDE * 0.03)),)
    for tip, zs, ys, xs in (far + near if steep else near + far):
        for z in zs:
            for y in ys:
                for x in xs:
                    q = (x, y, TABLE_Z + z)
                    if all(ok(try_goto(ARM, q, pitch=p, yaw=0, roll=R_, dry_run=True, path="swing"))
                           for p in (tip, 0, 40)):
                        return np.array(q), tip
    return None, None


def pour(steep=False):
    q, tip = pour_point(steep)
    log("pour at", None if q is None else np.round(q, 3).tolist(), "turned to pitch", tip)
    if q is None:
        return False
    try:
        # turn slowly, in steps, so the pile slides out instead of being flung
        robot.goto(ARM, list(q), pitch=40, yaw=0, roll=R_, path="swing", gentle=True, contact=True)
        robot.goto(ARM, list(q), pitch=0, yaw=0, roll=R_, path="swing", gentle=True, contact=True)
        robot.wait(3)
        robot.goto(ARM, list(q), pitch=tip, yaw=0, roll=R_, path="swing", gentle=True, contact=True)
        robot.wait(5)
        for _ in range(4):                       # shake it
            robot.goto(ARM, list(q + [0, 0.02, 0.02]), pitch=tip + 15, yaw=0, roll=R_, path="swing")
            robot.goto(ARM, list(q), pitch=tip, yaw=0, roll=R_, path="swing")
        robot.wait(5)
        return True
    except (NotExecuted, Blocked, Dropped) as e:
        log("pour failed", type(e).__name__, str(e)[:300])
        return False


if robot.state()[ARM].holding is True:
    go_by(ARM, (0, -0.02, 0.12), path="line", gentle=True, contact=True)
    for k in range(2):
        pour(steep=k > 0)
        info = O()
        log("poured", k, "in_bin", info["in_bin"], "bin tilt", round(info["bin_tilt_deg"], 1))
        if not info["in_bin"][0]:
            break
    # the bin, upright again, set down where nothing poured out lies (its centre is ~7 cm nearer the robot than the
    # grip) and, as far as it can, out of the way from this arm's shoulder to the named thing (else the other arm's)
    out = [b["center"] for k, b in enumerate(info["things"]) if not info["in_bin"][k]]
    # (the hand may turn about the vertical to reach across: the bin turns with it and stands as well)
    t = info["target"]["center"]
    best, spot, yaw = None, g, 0.0
    for dx, dy in ((-SIDE * 0.14, -0.02), (-SIDE * 0.18, -0.06), (SIDE * 0.15, -0.02), (0.0, 0.06),
                   (-SIDE * 0.10, 0.06), (0.0, 0.0), (SIDE * 0.15, -0.10), (0.0, -0.08)):
        for yw in (0.0, SIDE * 40.0):
            s = g + [dx, dy, 0.0]
            centre = s[:2] - 0.072 * point(0.0, yw)[:2]
            clear = min([math.hypot(centre[0] - o[0], centre[1] - o[1]) for o in out] or [1.0])
            score = (min(clear, 0.16) >= 0.12, way(ARM, centre, t) >= WAY, way(EYE, centre, t) >= WAY,
                     min(clear, 0.16))
            if (best is None or score > best) and \
                    ok(try_goto(ARM, s + [0, 0, 0.12], pitch=P_, yaw=yw, roll=R_, dry_run=True, path="swing")):
                best, spot, yaw = score, s, yw
    log("bin set down at", np.round(spot, 3).tolist(), "yaw", yaw, "clear, out of the way of", ARM, EYE, best)
    try_goto(ARM, spot + [0, 0, 0.12], pitch=P_, yaw=yaw, roll=R_, path="swing", gentle=True, contact=True)
    try_goto(ARM, spot + [0, 0, 0.01], path="line", gentle=True, contact=True)
    robot.gripper(ARM, "open")
    go_by(ARM, -0.06 * point(P_, yaw) + [0, 0, 0.06])
    S["dumped"] = True
robot.wait(5)
info = O()
log("after dump: target", np.round(info["target"]["center"], 3).tolist(), "in_bin", info["in_bin"])

# %%
def on_top(info):
    """The other things lying on the named one (their box over its box and higher up)."""
    t = info["target"]
    out = []
    for k, b in enumerate(info["things"][1:], start=1):
        over = (b["min"][0] < t["max"][0] + 0.01 and b["max"][0] > t["min"][0] - 0.01
                and b["min"][1] < t["max"][1] + 0.01 and b["max"][1] > t["min"][1] - 0.01)
        if over and b["min"][2] > t["min"][2] + 0.01 and not info["in_bin"][k]:
            out.append(k)
    return out


# what lies on the named thing is taken off first and put down out of the way
for _ in range(3):
    info = O()
    ks = on_top(info)
    if not ks:
        break
    b = info["things"][ks[0]]
    c = b["center"]
    z = max(b["max"][2] - 0.015, b["min"][2] + 0.012)
    o = first_ok(ARM, (c[0], c[1], z), ((90, 0), (90, 90), (90, 45), (90, -45), (75, 0)))
    log("uncover", ks[0], np.round(c, 3).tolist(), o)
    if o is None:
        break
    back = point(o[0]) * -0.08
    try_goto(ARM, np.array([c[0], c[1], z]) + back, pitch=o[0], yaw=o[1], grip="open", path="swing")
    try_goto(ARM, (c[0], c[1], z), path="line", gentle=True, contact=True)
    robot.gripper(ARM, "close")
    lift_out(ARM, 0.08)
    try_goto(ARM, (c[0] + SIDE * 0.12, -0.12, z + 0.06), path="line", gentle=True, contact=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.06))


def grasp_options(t, arm):
    """Fingers across the thing's narrowest side that lies flat (a local axis close to horizontal, short enough),
    from above; then tilted, the hand coming straight out from the arm's shoulder (it reaches furthest so) turned to
    the nearest way that keeps the fingers across that side; then tilted straight ahead."""
    cands = sorted((t["size"][k], k) for k in range(3) if abs(t["axes"][k][2]) < 0.5 and t["size"][k] < 0.08)
    opts = []
    for size, k in cands:
        yw = math.degrees(math.atan2(t["axes"][k][1], t["axes"][k][0]))
        opts.append((90, (yw + 90) % 180 - 90))
    if cands:
        b = BASES[arm]
        out = math.degrees(math.atan2(t["center"][1] - b[1], t["center"][0] - b[0])) - 90.0     # yaw straight out
        ys = [math.degrees(math.atan2(t["axes"][k][1], t["axes"][k][0])) + h
              for size, k in cands if size <= cands[0][0] + 0.01 for h in (0.0, 180.0)]
        y = min(ys, key=lambda v: abs((v - out + 180) % 360 - 180))
        y = (y + 180) % 360 - 180
        opts += [(75, y), (60, y), (45, y)]
    return opts + [(75, 0), (60, 0), (45, 0)]


def take(arm, turn=0.0):
    """Grasp the named thing where it lies now and lift it (``turn``: the top-down grasps' fingers turned that much,
    for a retry); True when the hand holds it."""
    info = O()
    t = info["target"]
    c = t["center"]
    lo, hi = t["min"][2], t["max"][2]
    z = max(hi - 0.015, lo + 0.012)
    if info["in_bin"][0]:
        # still in the (upright) bin, at its bottom against the near wall: the fingers close along that wall
        opts = [(90, 0.0), (75, 0.0), (60, 0.0)]
    else:
        opts = [(p, (y + turn + 90) % 180 - 90) if p == 90 else (p, y) for p, y in grasp_options(t, arm)]
    o = first_ok(arm, (c[0], c[1], z), opts)
    log("target grasp", arm, np.round([c[0], c[1], z], 3).tolist(), "size", np.round(t["size"], 3).tolist(), o)
    if o is None:
        return None
    gt = np.array([c[0], c[1], z])
    inside = info["in_bin"][0]
    out_dz = info["bin"]["max"][2] - z + 0.05          # from inside the bin, straight up past its rim first
    try_goto(arm, gt + [0, 0, out_dz] if inside else gt - point(o[0], o[1]) * 0.08, pitch=o[0], yaw=o[1],
             grip="open", path="swing")
    try_goto(arm, gt, path="line", gentle=True, contact=True)
    robot.gripper(arm, "close")
    if inside:
        go_by(arm, (0, 0, out_dz), path="line", gentle=True, contact=True)
    lift_out(arm)
    S["grip_dz"] = z - lo
    # closed on something, and that was it: it came up with the hand (the fingers may have caught another thing)
    h = robot.state()[arm].holding
    held = h is not False and O()["target"]["min"][2] > lo + 0.03
    log("target held", arm, h, held)
    if not held:
        robot.gripper(arm, "open")
        go_by(arm, (0, 0, 0.06))
    return held


def fetch(arm):
    """The other arm brings the named thing towards the middle, in front, and lets go there."""
    if not take(arm):
        return False
    relay = (SIDE * 0.04, -0.14)
    try_goto(arm, (relay[0], relay[1], TABLE_Z + S["grip_dz"] + 0.10), gentle=True)
    try_goto(arm, (relay[0], relay[1], TABLE_Z + S["grip_dz"] + 0.015), gentle=True)
    robot.gripper(arm, "open")
    go_by(arm, (0, 0, 0.08))
    robot.home(arm)
    robot.wait(3)
    return True


info = O()
if not info["in_bin"][0] and \
        way(ARM, info["bin"]["center"], info["target"]["center"]) < WAY <= way(EYE, info["bin"]["center"],
                                                                                info["target"]["center"]):
    log("the bin stands in", ARM, "arm's way: the other arm fetches it")
    robot.home(ARM)
    fetch(EYE)
for k in range(3):
    r = take(ARM, turn=(0.0, 90.0, 0.0)[k])
    if r:
        S["held"], S["arm"] = True, ARM
        break
    if r is None:
        # only the other arm may reach it
        robot.home(ARM)
        if not fetch(EYE):
            break

# %%
if S["held"]:
    A = S["arm"]
    p = O()["plate"]
    px, py = p["center"][0], p["center"][1]
    floor = p["min"][2] + 0.008
    above = (px, py, floor + S["grip_dz"] + 0.18)
    # a straight line may leave the arm's reach (or the hand's turn be awkward): swing there, else turn the hand
    # (from above, the thing is held the same turned a half turn)
    if try_goto(A, above, gentle=True) is None and try_goto(A, above, gentle=True, path="swing") is None:
        for yw in (0.0, 90.0, -90.0):
            if try_goto(A, above, pitch=90, yaw=yw, gentle=True, path="swing") is not None:
                break
    try_goto(A, (px, py, floor + S["grip_dz"] + 0.02), gentle=True, contact=True)
    robot.gripper(A, "open")
    go_by(A, (0, 0, 0.08))
robot.home("both")
robot.wait(5)
