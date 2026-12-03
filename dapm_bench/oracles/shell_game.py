# shell_game: wait for the shuffle to end; the arm on the side of the cup that now hides the item (M) lifts it,
# puts it down out of the way and takes the item to the plate. The other arm (C) watches the shuffle from above.
# The cup that hides the item comes from O() (the oracle does not track the cups by camera). Run with frozen facts
# (the deletion test) it lifts the cup where the item was before the shuffle: always another cup (the item's cup
# never ends where it began), which fails the game.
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


STEP_T = 0.2                     # simulated seconds of one step of the robot's budget
_CLK = {}


def clock():
    """Simulated time: the oracle facts' t; when the facts stop changing (frozen: the deletion test), that t plus
    the robot's steps since."""
    t = float(O()["t"])
    step = int(robot.task.step or 0)
    if _CLK.get("t") != t:
        _CLK.update(t=t, step=step)
        return t
    return t + (step - _CLK["step"]) * STEP_T


def wait_until(t_goal, limit_s=300.0):
    t0 = clock()
    while clock() < min(t_goal, t0 + limit_s):
        robot.wait(1)


info = O()
log("t", round(info["t"], 1), "shuffle", info["shuffle_start"], "-", round(info["shuffle_end"], 1))
try_goto("left", (-0.12, -0.20, 0.98), pitch=60, yaw=0)
wait_until(info["shuffle_end"] + 1.0)

# %%
info = O()
k = info["target_cup"]
cup = info["cups"][k]
x_cup = cup["axis"][0]
M = near_arm(x_cup) if abs(x_cup) > 0.03 else "right"
C = other(M)
log("freed", info["freed"], "target cup", k, "at", [round(v, 3) for v in cup["axis"]], "M", M)
try_goto(C, (-0.12 if C == "left" else 0.12, -0.20, 0.98), pitch=60, yaw=0)
ok = lift_cup(M, cup["reveal"])
if ok:
    put_cup_down(M, cup["reveal"], info["aside"][M], info["table_z"])
log("cup moved", ok, "guessed", O()["guessed"])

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
log("done", O()["item"]["center"], "guessed", O()["guessed"])
