# under_cups: the arm on the target cup's side (M) lifts that cup, puts it down out of the way and takes the item
# to the plate; the other arm (C) looks on from above the row. The cups and the item are found through O().
# %%
CUP_HOLD_DZ = 0.008      # a carried cup is put down with its rim this far above the table, then let go


YAWS = (90.0, 0.0, 45.0, -45.0, 135.0)


def approach(arm, xyz, yaws=YAWS, pitch=90, grip="open"):
    """Go to ``xyz`` (above something) with the first yaw of ``yaws`` the arm can reach it at, the gripper opening
    to ``grip``, then check that it can go straight down 6 cm from there; returns the yaw, or None."""
    for yaw in yaws:
        m = robot.goto(arm, [float(v) for v in xyz], pitch=pitch, yaw=yaw, path="swing", dry_run=True)
        if not m.reached:
            continue
        if try_goto(arm, xyz, pitch=pitch, yaw=yaw, path="swing", grip=grip) is None:
            continue
        down = robot.goto(arm, [float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.06], pitch=pitch, yaw=yaw,
                          dry_run=True)
        if down.reached:
            return yaw
        log("approach: no straight descent at yaw", yaw, down.notes[:1])
    return None


def lift_cup(arm, r, lift=None):
    """Grasp an upside-down cup round its upturned bottom (straight down) and lift it; True when held."""
    g = r["grasp"]
    yaw = approach(arm, (g[0], g[1], g[2] + 0.10))
    if yaw is None:
        return False
    if try_goto(arm, g, pitch=90, yaw=yaw, gentle=True) is None:
        return False
    grip = robot.gripper(arm, "close")
    m = try_goto(arm, (g[0], g[1], g[2] + (lift or r["lift"])), gentle=True)
    log("lift_cup", arm, [round(v, 3) for v in g], "holding", grip.holding, "lifted", m is not None)
    return bool(grip.holding) and m is not None


def put_cup_down(arm, r, xy, table_z, carry=0.17):
    """Carry the held cup ``carry`` above where it was grasped (clear of the other cups) over ``xy``, put it down
    on its rim and let go."""
    g = r["grasp"]
    z_grip = table_z + r["height"] - 0.02 + CUP_HOLD_DZ
    for c in (carry, carry - 0.03, carry - 0.06, 0.09):          # as high as the arm reaches, here and there
        if robot.goto(arm, [g[0], g[1], g[2] + c], dry_run=True).reached and \
                robot.goto(arm, [xy[0], xy[1], g[2] + c], dry_run=True).reached:
            carry = c
            break
    try_goto(arm, (g[0], g[1], g[2] + carry), gentle=True)
    # straight across at that height (a joint swing could dip the cup onto the others)
    if try_goto(arm, (xy[0], xy[1], g[2] + carry), gentle=True, path="line") is None:
        try_goto(arm, (xy[0], xy[1], g[2] + carry), gentle=True)
    try_goto(arm, (xy[0], xy[1], z_grip), gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (xy[0], xy[1], z_grip + 0.10))


def pick_low(arm, it, table_z, now=None):
    """Grasp a small item lying on the table straight down across its long side; True when held (``now()``, the
    item's facts now, checks it came up with the gripper)."""
    x, y, _ = it["center"]
    g = it["grip_yaw"]
    # half open: the fingers stay clear of the cups standing round it
    yaw = approach(arm, (x, y, it["top"] + 0.10), yaws=(g, g + 180.0 if g < 0 else g - 180.0), grip=0.55)
    if yaw is None:
        return False
    z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), table_z + 0.004)
    for dz in (0.0, 0.004, 0.008, 0.012, 0.016, 0.02):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    g = robot.gripper(arm, "close")
    try_goto(arm, (x, y, it["top"] + 0.10), gentle=True)
    risen = now()["bottom"] - it["bottom"] if now is not None else None
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding, "risen", risen)
    if risen is not None and risen < 0.03:
        robot.gripper(arm, "open")
        try_goto(arm, (x, y, it["top"] + 0.10))
        return False
    return bool(g.holding)


info = O()
k = info["target_cup"]
cup = info["cups"][k]
x_cup = cup["axis"][0]
M = near_arm(x_cup) if abs(x_cup) > 0.03 else "right"
C = other(M)
log("target cup", k, "at", [round(v, 3) for v in cup["axis"]], "M", M, "C", C)
# the camera arm looks down on the row from its own side
cx = -0.12 if C == "left" else 0.12
try_goto(C, (cx, -0.20, 0.98), pitch=60, yaw=0)

# %%
info = O()
cup = info["cups"][k]
ok = lift_cup(M, cup["reveal"])
if ok:
    put_cup_down(M, cup["reveal"], info["aside"][M], info["table_z"])
log("cup moved", ok, "cup now", [round(v, 3) for v in O()["cups"][k]["axis"]])

# %%
info = O()
for attempt in range(2):
    if pick_low(M, info["item"], info["table_z"], now=lambda: O()["item"]):
        break
    robot.gripper(M, "open")
    info = O()
place_top(M, info["plate"], above=0.12, release_dz=0.04)
robot.home(M)
robot.home(C)
log("done", O()["item"]["center"])
