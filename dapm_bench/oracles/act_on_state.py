# act_on_state: the arm on the target pot's side (M) lifts the pot's lid by its knob and holds it up and aside while
# the other arm (C) looks in with its wrist camera; M puts the lid down beside the pot. Then, by what the pot holds:
# empty, M puts the item into the pot, takes the lid from the table and seats it on the pot again; occupied, M puts
# the item on the plate (the lid is not asked for). Every fact (where things are now, and what the look showed)
# comes from O(). One arm moves at a time.
# %%
def first_reachable(arm, poses):
    """The first (xyz, angles) of ``poses`` the arm reaches, by dry run, or None."""
    for xyz, ang in poses:
        try:
            m = robot.goto(arm, [float(v) for v in xyz], dry_run=True, **ang)
        except Exception as e:  # noqa: BLE001
            log("dry run failed", arm, [round(float(v), 3) for v in xyz], ang, type(e).__name__)
            continue
        if m.reached:
            return xyz, ang
    return None


def try_by(arm, d, **kw):
    """goto by (dx, dy, dz) from where the arm is; the Move, or None when it raised."""
    try:
        return robot.goto(arm, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("goto by failed", arm, [round(float(v), 3) for v in d], kw, type(e).__name__, str(e)[:300])
        return None


def lift_lid(arm, kp, rise=0.07, to_z=None):
    """Grasp pot ``kp``'s lid by its knob straight down (wherever the lid is) and lift it ``rise`` (or until the
    knob is at ``to_z``); True when the knob rose with the hand. A knob the fingers closed beside (they shut on
    nothing) or that slipped out on the way up is tried again a quarter turn round and a little lower; the knob is
    re-read from O() for each try."""
    for turn, dz in ((0.0, 0.0), (90.0, -0.003), (45.0, -0.005)):
        pot = O()["pots"][kp]
        k = pot["knob"]
        yaw = (pot["knob_yaw"] + turn + 90.0) % 180.0 - 90.0
        if try_goto(arm, (k[0], k[1], k[2] + 0.08), pitch=90, yaw=yaw, grip="open") is None:
            continue
        if try_goto(arm, (k[0], k[1], k[2] + dz), pitch=90, yaw=yaw, gentle=True, contact=True) is None:
            continue
        g = robot.gripper(arm, "close")
        if g.holding:
            z = k[2] + rise if to_z is None else to_z
            m = try_goto(arm, (k[0], k[1], z), gentle=True, path="line")
            now = O()["pots"][kp]["knob"][2]
            log("lift_lid", arm, [round(v, 3) for v in k], "yaw", round(yaw, 1), "knob now", round(now, 3), "of",
                round(z, 3))
            if m is not None and now > k[2] + 0.5 * (z - k[2]):
                return True
            log("lid slipped", arm)
        else:
            log("knob missed", arm, [round(v, 3) for v in k], "yaw", round(yaw, 1), "dz", dz, "opening", g.opening)
        robot.gripper(arm, "open")
        try_goto(arm, (k[0], k[1], k[2] + 0.05))
    return False


def put_lid_down(arm, pot, xy, table_z, height=0.07):
    """Carry the held lid over ``xy`` on the table (at the height it was lifted to off its seat), set it down on its
    rim and let go."""
    z_up = pot["seat_knob"][2] + height
    try_goto(arm, (xy[0], xy[1], z_up), gentle=True)
    z = table_z + pot["knob_over_lid_bottom"] + 0.008
    try_goto(arm, (xy[0], xy[1], z), gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (xy[0], xy[1], z + 0.10))


def look_into(arm, pot):
    """Bring the arm's wrist camera to look down into the pot along a steep line from the arm's own side (the
    camera rides behind the grasp point on that line) and take a look."""
    c, floor = pot["center"], pot["floor_z"]
    side = 1.0 if arm == "right" else -1.0
    target = (c[0], c[1], floor + 0.03)
    poses = []
    for elev in (60.0, 55.0, 65.0, 50.0, 70.0):
        for dist in (0.24, 0.28, 0.20, 0.32):
            for ux, uy in ((side * 0.8, -0.6), (side * 0.6, -0.8), (side * 1.0, 0.0)):
                e = math.radians(elev)
                eye = (target[0] + dist * math.cos(e) * ux, target[1] + dist * math.cos(e) * uy,
                       target[2] + dist * math.sin(e))
                yaw = math.degrees(math.atan2(-uy, -ux))
                poses.append((eye, dict(pitch=elev, yaw=round(yaw, 1), roll=0)))
    best = first_reachable(arm, poses)
    if best is None:
        log("look: no pose reaches above the pot", arm)
        return False
    xyz, ang = best
    try_goto(arm, xyz, grip="open", **ang)
    robot.look(f"{arm}_wrist")
    log("looked", arm, [round(v, 3) for v in xyz], ang)
    return True


def hold_lid_aside(arm, pot, dx, dy=-0.06, height=0.07):
    """Carry the held lid ``dx`` sideways and ``dy`` towards the robot (at the height it was lifted to off its seat:
    higher over the row takes the arm to the edge of its reach, where a jerk shakes the lid out), off the opening."""
    k = pot["seat_knob"]
    return try_goto(arm, (k[0] + dx, k[1] + dy, k[2] + height), gentle=True) is not None


def grasp_z(it, table_z):
    """Height of a straight-down grasp of a round thing: half its height (above the fingertips' table clearance)."""
    return max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), table_z + 0.015)


def drop_spot(arm, pot):
    """Over the pot's inside, 1 cm towards the arm's own side and 1.5 cm towards the robot (the far side of an inner
    pot is at the edge of the arm's straight-down reach); the apple keeps 3 cm from the wall."""
    c = pot["center"]
    return (c[0] + (-0.01 if arm == "left" else 0.01), c[1] - 0.015)


def lower_heights(pot, it):
    """The hand's height over the pot to carry the thing at, and to let go at (its bottom 2 cm over the floor, or
    5 cm under the rim if that is higher)."""
    grip_over_bottom = 0.5 * (it["top"] - it["bottom"])
    return (pot["rim_z"] + 0.06 + grip_over_bottom,
            max(pot["floor_z"] + 0.02, pot["rim_z"] - 0.05) + grip_over_bottom)


def choose_yaw(arm, it, table_z, pot=None):
    """A yaw (the apple is round: any closes across it) at which the arm reaches straight down to the thing and,
    when ``pot`` is given, into that pot; by dry run. None if no yaw does."""
    x, y, _ = it["center"]
    pts = [(x, y, it["top"] + 0.10), (x, y, grasp_z(it, table_z))]
    if pot is not None:
        dx, dy = drop_spot(arm, pot)
        pts += [(dx, dy, z) for z in lower_heights(pot, it)]
    for yaw in (0.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0, it["grip_yaw"]):
        if all(first_reachable(arm, [(p, dict(pitch=90, yaw=yaw))]) for p in pts):
            return yaw
    return None


def pick_low(arm, it, table_z, yaw):
    """Grasp a thing standing on the table straight down at ``yaw``; True when held."""
    x, y, _ = it["center"]
    if try_goto(arm, (x, y, it["top"] + 0.10), pitch=90, yaw=yaw, grip="open") is None:
        return False
    z = grasp_z(it, table_z)
    for dz in (0.0, 0.006, 0.012):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    grip = robot.gripper(arm, "close")
    try_goto(arm, (x, y, it["top"] + 0.12), gentle=True)
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "yaw", yaw, "holding", grip.holding)
    return bool(grip.holding)


def lower_into(arm, pot, it):
    """Carry the held thing over the pot's inside, lower it into the pot, let go and lift the hand out."""
    x, y = drop_spot(arm, pot)
    z_up, z = lower_heights(pot, it)
    try_goto(arm, (x, y, z_up), gentle=True)
    try_goto(arm, (x, y, z), gentle=True, contact=True, path="line")
    robot.gripper(arm, "open")
    try_goto(arm, (x, y, pot["rim_z"] + 0.12), path="line")


def seat_lid(arm, k, carry=0.06):
    """With the lid held by its knob: bring the knob over where the seated lid's knob is, lower the lid onto the
    rim, let go and lift the hand. The knob's offset is read from O() before each step (the lid hangs as it was
    grasped). True when the lid is fully on."""
    for dz in (carry, 0.012):
        p = O()["pots"][k]
        s, now = p["seat_knob"], p["knob"]
        if try_by(arm, (s[0] - now[0], s[1] - now[1], s[2] + dz - now[2]), gentle=True) is None:
            return False
    p = O()["pots"][k]
    s, now = p["seat_knob"], p["knob"]
    try_by(arm, (s[0] - now[0], s[1] - now[1], s[2] - 0.002 - now[2]), gentle=True, contact=True, path="line")
    robot.gripper(arm, "open")
    try_by(arm, (0.0, 0.0, 0.08), path="line")
    p = O()["pots"][k]
    log("seat_lid", arm, "lid_on", p["lid_on"], "lift", round(p["lid_lift"], 4))
    return bool(p["lid_on"])


info = O()
k = info["target_pot"]
pot = info["pots"][k]
M = near_arm(pot["center"][0])
C = other(M)
log("target pot", k, info["side"], "at", [round(v, 3) for v in pot["center"]], "model", pot["model_id"], "M", M,
    "C", C)

# %%
# reveal: M lifts the lid and holds it up and off to its own side while C looks in from the other side
lifted = lift_lid(M, k)
pot = O()["pots"][k]
log("lid lifted", lifted, "off", pot["lid_off"])
hold_lid_aside(M, pot, -0.11 if M == "left" else 0.11)
look_into(C, O()["pots"][k])
robot.home(C)

# %%
info = O()
put_lid_down(M, info["pots"][k], info["aside"][k], info["table_z"])
log("lid down", O()["pots"][k]["lid_off"])

# %%
# act on what the look showed
info = O()
occupied = info["occupied"]
log("the pot is", "occupied" if occupied else "empty")
for attempt in range(2):
    yaw = choose_yaw(M, info["item"], info["table_z"], None if occupied else info["pots"][k])
    log("pick yaw", yaw)
    if pick_low(M, info["item"], info["table_z"], 0.0 if yaw is None else yaw):
        break
    robot.gripper(M, "open")
    info = O()
if occupied:
    place_top(M, info["plate"], above=0.12, release_dz=0.04)
else:
    lower_into(M, info["pots"][k], info["item"])
    log("item inside", O()["inside"])

# %%
# empty: the lid back on
if not occupied:
    for attempt in range(2):
        if not lift_lid(M, k, to_z=O()["pots"][k]["seat_knob"][2] + 0.06):
            robot.gripper(M, "open")
            continue
        if seat_lid(M, k):
            break
robot.home(M)
info = O()
log("done", "inside", info["inside"], "covered", info["covered"], "on_plate", info["on_plate"], "untouched",
    info["untouched"])
