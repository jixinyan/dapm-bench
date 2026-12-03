# mug_handle: the camera arm looks at the mug from beside the book; the arm on the mug's side grasps the rim from
# above a quarter turn from the handle (one finger inside, one outside), lifts the mug, turns its wrist until the
# handle points right (+x) - the hand then sits on the mug's near side - and carries it across behind the book onto
# the coaster beside it.
# %%
S = {"held": False, "arm": None, "bottom_dz": None, "yaw": None}


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def fold(a):
    """A pitch-90 yaw in [-90, 90]: the fingers close along the same line half a turn round."""
    a = wrap(a)
    return a - 180.0 if a > 90 else a + 180.0 if a < -90 else a


def ok(m):
    return m is not None and m.ok


def release(arm):
    """Let go of the rim a little at a time, rise straight up, then open fully (the episode wants the hand open)."""
    for f in (0.1, 0.2, 0.3):
        robot.gripper(arm, f)
    go_by(arm, (0, 0, 0.05), path="line")
    robot.gripper(arm, "open")


def turn_to(arm, yaw):
    """Turn the hand to ``yaw`` where it is; the Move, or None when refused."""
    try:
        return robot.goto(arm, None, yaw=float(yaw), gentle=True)
    except (NotExecuted, Blocked, Dropped) as e:
        log("turn failed", arm, round(yaw, 1), type(e).__name__, str(e)[:200])
        return None


info = O()
a, top = info["axis"], info["mug"]["max"][2]
ARM = near_arm(a[0])
EYE = other(ARM)
SIDE = 1.0 if ARM == "right" else -1.0
log("mug axis", np.round(a, 3).tolist(), "handle dir", round(info["handle_dir_deg"], 1), "radius",
    round(info["body_radius"], 4), "arm", ARM, "book", np.round(info["book"]["center"], 3).tolist())
# the eye looks at the mug from the middle of the table, high, over the book
for p, xyz in ((50, (0.0, -0.12, top + 0.22)), (45, (-SIDE * 0.05, -0.15, top + 0.18))):
    if ok(try_goto(EYE, xyz, pitch=p, yaw=-SIDE * 60, dry_run=True)):
        log("eye looks:", ok(try_goto(EYE, xyz, pitch=p, yaw=-SIDE * 60, path="swing")))
        break
robot.home(EYE)

# %%
info = O()
a, top, bottom = info["axis"], info["mug"]["max"][2], info["mug"]["min"][2]
th = info["handle_dir_deg"]
r = info["body_radius"] - 0.004
z = top - 0.018
grasp = None
# the rim about a quarter turn clockwise from the handle: once the handle is turned to +x, the hand is on the near
# side. The wrist ends at yaw - th: keep that inside +-85 deg (at +-90 the hand may flip half a turn and turn the mug)
for off in (-110.0, -70.0, -90.0, 110.0, 70.0, 90.0):
    phi = math.radians(th + off)
    g = (a[0] + r * math.cos(phi), a[1] + r * math.sin(phi), z)
    yaw = fold(th + off)
    if abs(yaw - th) > 85.0:
        continue
    if ok(try_goto(ARM, (g[0], g[1], g[2] + 0.05), pitch=90, yaw=yaw, dry_run=True)) and \
            ok(try_goto(ARM, g, pitch=90, yaw=yaw, dry_run=True)):
        grasp = (g, yaw, off)
        break
log("rim grasp", grasp)
if grasp:
    g, yaw, off = grasp
    try_goto(ARM, (g[0], g[1], g[2] + 0.05), pitch=90, yaw=yaw, grip="open", path="swing")
    try_goto(ARM, g, path="line", gentle=True, contact=True)
    grip = robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.07), path="line", gentle=True, contact=True)
    info = O()
    S["held"] = info["mug"]["min"][2] > bottom + 0.04
    S["arm"], S["bottom_dz"], S["yaw"] = ARM, z - bottom, yaw
    log("holding", grip.holding, "lifted", S["held"], "handle now", round(info["handle_dir_deg"], 1))

# %%
if S["held"]:
    ARM = S["arm"]
    # turn the wrist by -handle_dir (in halves when far), checking the handle after each turn; from the yaw the hand
    # reports (an empty hand asked to point down may have come with its fingers half a turn round)
    S["yaw"] = float(robot.state()[ARM].angles[1])
    for _ in range(4):
        th = O()["handle_dir_deg"]
        if abs(th) < 4:
            break
        step = -th if abs(th) <= 80 else -th / 2
        m = turn_to(ARM, S["yaw"] + step)
        if ok(m):
            S["yaw"] = S["yaw"] + step
        log("turned by", round(step, 1), "handle now", round(O()["handle_dir_deg"], 1), "ok", ok(m))

# %%
if S["held"]:
    ARM = S["arm"]
    info = O()
    hand = robot.state()[ARM].at
    co, a = info["coaster"], info["axis"]
    cx, cy, floor = co["center"][0], co["center"][1], co["max"][2]
    dx, dy = hand[0] - a[0], hand[1] - a[1]
    gz_rest = floor + S["bottom_dz"]

    def note(what):
        log(what, "handle", round(O()["handle_dir_deg"], 1), "hand", robot.state()[ARM].angles)

    try_goto(ARM, (cx + dx, cy + dy, hand[2]), gentle=True)
    note("over the coaster")
    try_goto(ARM, (cx + dx, cy + dy, gz_rest + 0.003), gentle=True, contact=True)
    note("lowered")
    # held by the rim, the mug hangs tilted (~7 deg) with one edge on the coaster: let go of the wall a little at
    # a time, so it settles flat without twisting (opened at once, it turned by 20-50 deg), rise, then open fully
    release(ARM)
    note("opened")
    info = O()
    log("placed; axis", np.round(info["axis"], 3).tolist(), "coaster", np.round([cx, cy], 3).tolist(),
        "handle", round(info["handle_dir_deg"], 1), "tilt", round(info["tilt_deg"], 1))

# %%
# set right: when the handle turned on the way down, take the rim again on the near side and turn it there
for _ in range(2):
    info = O()
    th = info["handle_dir_deg"]
    if not S["held"] or abs(th) < 0.5 * info["max_handle_deg"]:
        break
    a, top, bottom = info["axis"], info["mug"]["max"][2], info["mug"]["min"][2]
    r = info["body_radius"] - 0.004
    again = None
    for off in (-110.0, -70.0, 110.0, 70.0, -90.0, 90.0):
        phi = math.radians(th + off)
        g = (a[0] + r * math.cos(phi), a[1] + r * math.sin(phi), top - 0.018)
        yaw = fold(th + off)
        if abs(yaw - th) <= 85.0 and ok(try_goto(ARM, (g[0], g[1], g[2] + 0.05), pitch=90, yaw=yaw, dry_run=True)) \
                and ok(try_goto(ARM, g, pitch=90, yaw=yaw, dry_run=True)):
            again = (g, yaw)
            break
    if again is None:
        log("cannot take the rim again at handle", round(th, 1))
        break
    g, yaw = again
    try_goto(ARM, (g[0], g[1], g[2] + 0.05), pitch=90, yaw=yaw, grip="open")
    try_goto(ARM, g, path="line", gentle=True, contact=True)
    robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.012), path="line", gentle=True, contact=True)
    turn_to(ARM, float(robot.state()[ARM].angles[1]) - th)
    go_by(ARM, (0, 0, -0.008), path="line", gentle=True, contact=True)
    release(ARM)
    log("set again: handle", round(O()["handle_dir_deg"], 1))
robot.home("both")
wait_s(1.0)
