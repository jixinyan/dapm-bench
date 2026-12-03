# match_category: the arm on the matching pot's side (M) lifts that pot's lid and holds it aside while the other arm
# (C) looks in (an inner pot; for an outer one M puts the lid down and looks in itself); M puts the lid down in front
# of the row, takes the loose thing from the table and drops it into the pot. Facts come from O().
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


def lift_lid(arm, pot, height=0.07):
    """Grasp the lid's knob straight down and lift the lid ``height`` above its seat; True when held."""
    k, yaw = pot["knob"], pot["knob_yaw"]
    if try_goto(arm, (k[0], k[1], k[2] + 0.08), pitch=90, yaw=yaw, grip="open") is None:
        return False
    if try_goto(arm, k, pitch=90, yaw=yaw, gentle=True) is None:
        return False
    g = robot.gripper(arm, "close")
    m = try_goto(arm, (k[0], k[1], k[2] + height), gentle=True, path="line")
    log("lift_lid", arm, [round(v, 3) for v in k], "holding", g.holding, "lifted", m is not None)
    return bool(g.holding) and m is not None


def put_lid_down(arm, pot, xy, table_z, height=0.07):
    """Carry the held lid over ``xy`` on the table, set it down on its rim and let go."""
    k = pot["knob"]
    z_up = k[2] + height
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
    """Carry the held lid ``dx`` sideways and ``dy`` towards the robot (keeping its height: lifting it higher
    over the row takes the arm to the edge of its reach, where a jerk shakes the lid out), off the opening."""
    k = pot["knob"]
    return try_goto(arm, (k[0] + dx, k[1] + dy, k[2] + height), gentle=True) is not None


def pick_low(arm, it, table_z):
    """Grasp a thing standing on the table straight down across its narrow side; True when held."""
    x, y, _ = it["center"]
    g = it["grip_yaw"]
    for yaw in (g, g + 180.0 if g < 0 else g - 180.0):
        if try_goto(arm, (x, y, it["top"] + 0.10), pitch=90, yaw=yaw, grip="open") is not None:
            break
    else:
        return False
    z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), table_z + 0.015)
    for dz in (0.0, 0.006, 0.012):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    grip = robot.gripper(arm, "close")
    try_goto(arm, (x, y, it["top"] + 0.12), gentle=True)
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", grip.holding)
    return bool(grip.holding)


def drop_into(arm, pot, it):
    """Carry the held thing over the pot's middle, lower it until its bottom is just above the rim, let go."""
    c = pot["center"]
    grip_over_bottom = 0.5 * (it["top"] - it["bottom"])
    z = pot["rim_z"] + 0.02 + grip_over_bottom
    try_goto(arm, (c[0], c[1], z + 0.08), gentle=True)
    try_goto(arm, (c[0], c[1], z), gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (c[0], c[1], z + 0.10))


info = O()
k = info["target_pot"]
pot = info["pots"][k]
M = near_arm(pot["center"][0])
C = other(M)
log("loose thing is a", info["kind"], "-> pot", k, "of", info["kinds"], "M", M, "C", C)

# %%
info = O()
pot = info["pots"][k]
lifted = lift_lid(M, pot)
log("lid lifted", lifted, "off", O()["pots"][k]["lid_off"])
if abs(pot["center"][0]) < 0.2:
    hold_lid_aside(M, pot, -0.11 if M == "left" else 0.11)
    look_into(C, pot)
    robot.home(C)

# %%
info = O()
put_lid_down(M, pot, info["aside"][k], info["table_z"])
log("lid now off", O()["pots"][k]["lid_off"])
if abs(pot["center"][0]) >= 0.2:
    look_into(M, pot)

# %%
info = O()
for attempt in range(2):
    if pick_low(M, info["loose"], info["table_z"]):
        break
    robot.gripper(M, "open")
    info = O()
drop_into(M, info["pots"][k], info["loose"])
robot.home(M)
log("done", [round(v, 3) for v in O()["loose"]["center"]])
