# pair_matching: the right arm (M, by the plate) takes the two items of one pair to the plate, one at a time;
# first the cup over each is lifted and put down outside the grid, by the left arm (C) for cups on the left half
# and by M for the others.
# Only one item is ever uncovered. Which cups hide a pair comes from O().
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


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def pick_low(arm, it, table_z, now=None):
    """Grasp a small item lying on the table straight down across its long side; True when held (``now()``, the
    item's facts now, checks it came up with the gripper). The cups stand close round it: when the hand is held
    up on the way down (its wrist on a cup), it tries the other way round, then 25 degrees either side."""
    x, y, _ = it["center"]
    g = it["grip_yaw"]
    z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), table_z + 0.004)
    down = None
    for cand in (g, wrap(g + 180.0), wrap(g + 25.0), wrap(g - 25.0)):
        # half open: the fingers stay clear of the cups standing round it
        yaw = approach(arm, (x, y, it["top"] + 0.10), yaws=(cand,), grip=0.55)
        if yaw is None:
            continue
        for dz in (0.0, 0.004, 0.008, 0.012, 0.016, 0.02):
            if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
                down = yaw
                break
        if down is not None:
            break
        try_goto(arm, (x, y, it["top"] + 0.10), gentle=True)
    if down is None:
        return False
    g = robot.gripper(arm, "close")
    try_goto(arm, (x, y, it["top"] + 0.10), gentle=True)
    risen = now()["bottom"] - it["bottom"] if now is not None else None
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding, "risen", risen)
    if risen is not None and risen < 0.03:
        robot.gripper(arm, "open")
        try_goto(arm, (x, y, it["top"] + 0.10))
        return False
    return bool(g.holding)


ASIDE_C = [(-0.26, -0.10), (-0.26, -0.22)]
#: outside the grid and off the plate, where M reaches with a cup held high
ASIDE_M = [(0.24, 0.03), (0.36, 0.0)]


def reach_cup(arm, r):
    g = r["grasp"]
    for yaw in YAWS:
        if robot.goto(arm, [g[0], g[1], g[2]], pitch=90, yaw=yaw, path="swing", dry_run=True).reached:
            return True
    return False


info = O()
M, C = "right", "left"
groups = {}
for i, it in enumerate(info["items"]):
    groups.setdefault((it["kind"], it["model_id"]), []).append(i)
pairs = sorted(groups.values(), key=lambda p: sum(abs(info["items"][i]["center"][0] - 0.1) for i in p))
pair = pairs[0]
log("pair", pair, [info["items"][i]["kind"] for i in pair], "cups", [info["items"][i]["cup"] for i in pair])
DONE = []

# %%
def take(n):
    info = O()
    i = pair[n]
    it = info["items"][i]
    cup = info["cups"][it["cup"]]
    # each arm lifts the cups on its own side and puts them down outside the grid: no cup is carried over others
    lifter = C if cup["axis"][0] < 0.01 and reach_cup(C, cup["reveal"]) else M
    ok = lift_cup(lifter, cup["reveal"])
    if not ok and lifter == C:              # C could not: M lifts it itself
        robot.gripper(C, "open")
        robot.home(C)
        lifter = M
        ok = lift_cup(M, O()["cups"][it["cup"]]["reveal"])
    if ok:
        put_cup_down(lifter, cup["reveal"], (ASIDE_C if lifter == C else ASIDE_M)[n], info["table_z"])
    if lifter == C:
        try_goto(C, (-0.30, -0.05, 0.98), pitch=60, yaw=0)     # look on, out of M's way
    log("cup", it["cup"], "moved by", lifter, ok, "exposed", O()["exposed"])
    info = O()
    for attempt in range(3):
        if pick_low(M, info["items"][i], info["table_z"], now=lambda: O()["items"][i]):
            break
        robot.gripper(M, "open")
        info = O()
    p = info["plate"]
    off = 0.035 if n == 0 else -0.035
    place_top(M, (p[0] + off, p[1], p[2]), above=0.12, release_dz=0.04)
    log("item", i, "on plate", O()["items"][i]["on_plate"], "exposed", O()["exposed"], "broken", O()["broken_at"])


take(0)

# %%
take(1)
robot.home(M)
robot.home(C)
log("done", [it["on_plate"] for it in O()["items"]], "broken", O()["broken_at"])
