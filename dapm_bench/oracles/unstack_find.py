# unstack_find: the arm on the stack's side (M) takes the cups off the stack from the top, one at a time, and puts
# each down beside it, until the cup over the item is off; the other arm (C) looks at the stack from its own side
# after each cup. M then takes the item to the plate. The cups and the item are found through O().
# %%
YAWS = (90.0, 0.0, 45.0, -45.0, 135.0)
CUP_HOLD_DZ = 0.015      # a carried cup is lowered until its rim is this far above the table, then let go


def close_grip(arm):
    """Close the gripper; when the API refuses (the fingertips rest on something), close again, which closes
    anyway. Returns the Grip."""
    try:
        return robot.gripper(arm, "close")
    except Exception as e:  # noqa: BLE001
        log("close refused, closing anyway:", str(e)[:80])
        return robot.gripper(arm, "close")


def approach(arm, xyz, yaws=YAWS, pitch=90):
    """Go to ``xyz`` with the first yaw of ``yaws`` the arm reaches it at and can go straight down 6 cm from;
    returns the yaw, or None."""
    for yaw in yaws:
        m = robot.goto(arm, [float(v) for v in xyz], pitch=pitch, yaw=yaw, path="swing", dry_run=True)
        if not m.reached:
            continue
        down = robot.goto(arm, [float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.06], pitch=pitch, yaw=yaw,
                          dry_run=True)
        if not down.reached:
            continue
        if try_goto(arm, xyz, pitch=pitch, yaw=yaw, path="swing", grip="open") is not None:
            return yaw
    return None


def lift_cup(arm, c):
    """Grasp the top cup round its upturned bottom (straight down) and lift it clear of the stack."""
    g = c["grasp"]
    yaw = approach(arm, (g[0], g[1], g[2] + 0.08))
    if yaw is None:
        log("lift_cup: no approach", arm, [round(v, 3) for v in g])
        return False
    if try_goto(arm, g, pitch=90, yaw=yaw, gentle=True) is None:
        return False
    grip = close_grip(arm)
    m = try_goto(arm, (g[0], g[1], g[2] + c["lift"]), gentle=True, path="line")
    log("lift_cup", c["cup"], arm, [round(v, 3) for v in g], "holding", grip.holding, "lifted", m is not None)
    return bool(grip.holding) and m is not None


def put_cup_down(arm, height, grip_depth, xy, table_z, carry_z):
    """Carry the held cup over ``xy``, set it down on its rim and let go."""
    try_goto(arm, (xy[0], xy[1], carry_z), gentle=True)
    z = table_z + height - grip_depth + CUP_HOLD_DZ
    try_goto(arm, (xy[0], xy[1], z), gentle=True)
    robot.gripper(arm, "open")
    try_goto(arm, (xy[0], xy[1], z + 0.10))


def look_at_stack(arm, axis, top_z):
    """The camera arm's wrist camera on the arm's own side of the stack, looking down at its top along a steep
    line (the camera rides behind the grasp point on that line; a few cheap tries)."""
    side = 1.0 if arm == "right" else -1.0
    target = (axis[0], axis[1], top_z - 0.02)
    for elev, dist, (ux, uy) in ((55.0, 0.24, (0.6, -0.8)), (60.0, 0.22, (0.8, -0.6)), (50.0, 0.28, (0.6, -0.8)),
                                 (65.0, 0.20, (1.0, 0.0))):
        e = math.radians(elev)
        eye = (target[0] + dist * math.cos(e) * side * ux, target[1] + dist * math.cos(e) * uy,
               target[2] + dist * math.sin(e))
        ang = dict(pitch=elev, yaw=round(math.degrees(math.atan2(-uy, -side * ux)), 1), roll=0)
        try:
            if robot.goto(arm, [float(v) for v in eye], dry_run=True, **ang).reached:
                try_goto(arm, eye, grip="open", **ang)
                robot.look(f"{arm}_wrist")
                return True
        except Exception:  # noqa: BLE001
            continue
    log("look: no pose", arm)
    return False


def pick_item(arm, it):
    """Grasp the item straight down across its long side, the fingertips clear of what it lies on."""
    x, y, _ = it["center"]
    g = it["grip_yaw"]
    yaw = approach(arm, (x, y, it["top"] + 0.10), yaws=(g, g + 180.0 if g < 0 else g - 180.0))
    if yaw is None:
        return False
    z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), it["bottom"] + 0.015)
    for dz in (0.0, 0.004, 0.008):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    grip = close_grip(arm)
    try_goto(arm, (x, y, it["top"] + 0.12), gentle=True)
    log("pick_item", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", grip.holding)
    return bool(grip.holding)


info = O()
axis = info["cups"][0]["axis"]
M = near_arm(axis[0])
C = other(M)
log("item under cup", info["target_slot"], "of", len(info["cups"]), "M", M, "C", C)
look_at_stack(C, axis, info["cups"][-1]["top"][2])

# %%
info = O()
n_off = 0
for c in info["reveal"]["cups"]:
    if O()["revealed"]:
        break
    info = O()
    for attempt in range(2):
        c = [r for r in O()["reveal"]["cups"] if r["cup"] == c["cup"]][0]
        lifted = lift_cup(M, c)
        log("  item at", [round(v, 3) for v in O()["item"]["center"]])
        if lifted:
            break
        robot.gripper(M, "open")
        try_goto(M, (c["grasp"][0], c["grasp"][1], c["grasp"][2] + 0.12))
    if not lifted:
        continue
    put_cup_down(M, info["cup_height"], c["grip_depth"], info["aside"][n_off], info["table_z"], c["grasp"][2] + c["lift"])
    n_off += 1
    log("  item at", [round(v, 3) for v in O()["item"]["center"]])
    robot.look(f"{C}_wrist")
    log("cup", c["cup"], "off; item revealed", O()["revealed"])

# %%
robot.home(C)
info = O()
for attempt in range(2):
    if pick_item(M, info["item"]):
        break
    robot.gripper(M, "open")
    info = O()
place_top(M, info["plate"], above=0.12, release_dz=0.04)
robot.home(M)
log("done", [round(v, 3) for v in O()["item"]["center"]])
