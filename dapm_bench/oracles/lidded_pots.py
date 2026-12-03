# lidded_pots: the arm on the target pot's side (M) lifts the pot's lid by its knob and holds it up while the other
# arm (C) looks into the pot with its wrist camera; M then puts the lid down in front of the row, takes the food out
# and puts it on the plate. The pots, the food and the free spots are found through O().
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


def pick_food(arm, food, rim_z):
    """Take the food out of the pot: straight down, fingers across it, closing at half its height."""
    x, y, _ = food["center"]
    yaw = food["grip_yaw"]
    above = max(food["top"] + 0.10, rim_z + 0.06)
    if try_goto(arm, (x, y, above), pitch=90, yaw=yaw, grip="open") is None:
        return False
    z = food["bottom"] + 0.5 * (food["top"] - food["bottom"])
    for dz in (0.0, 0.006, 0.012):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    g = robot.gripper(arm, "close")
    try_goto(arm, (x, y, above + 0.04), gentle=True)
    log("pick_food", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding)
    return bool(g.holding)


info = O()
k = info["target_pot"]
pot = info["pots"][k]
M = near_arm(pot["center"][0])
C = other(M)
log("target pot", k, "at", [round(v, 3) for v in pot["center"]], "model", pot["model_id"], "M", M, "C", C)

# %%
info = O()
pot = info["pots"][k]
lifted = lift_lid(M, pot)
log("lid lifted", lifted, "lift", round(O()["pots"][k]["lid_lift"], 3), "off", O()["pots"][k]["lid_off"])
if abs(pot["center"][0]) < 0.2:
    # an inner pot: M holds the lid up and off to its own side while the camera arm looks in from the other side
    hold_lid_aside(M, pot, -0.11 if M == "left" else 0.11)
    look_into(C, pot)
    robot.home(C)

# %%
info = O()
put_lid_down(M, pot, info["aside"][k], info["table_z"])
log("lid now off", O()["pots"][k]["lid_off"], "lift", round(O()["pots"][k]["lid_lift"], 3))
if abs(pot["center"][0]) >= 0.2:
    look_into(M, pot)            # an outer pot: the other arm cannot reach over it; M looks in itself

# %%
info = O()
for attempt in range(2):
    if pick_food(M, info["food"], info["pots"][k]["rim_z"]):
        break
    robot.gripper(M, "open")
    info = O()
place_top(M, info["plate"], above=0.12, release_dz=0.04)
robot.home(M)
log("done", [round(v, 3) for v in O()["food"]["center"]])
