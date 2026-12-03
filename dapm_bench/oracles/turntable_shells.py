# turntable_shells: the right arm (M, by the plate) waits above the near side of the turntable for the cup that
# hides the item, watching it come round (O() polled: where it is, the turn's speed now, until when that speed
# holds; the turntable stops and goes), goes down to close on it as it arrives, lifts it off and puts it down
# beside the turntable; then it catches the item, still riding, the same way and takes it to the plate. The left
# arm (C) looks on from its side. Which cup hides the item comes from O(). Run with frozen facts (the deletion
# test) it acts on where things were and on the speed then, and misses.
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


def pick_low(arm, it, table_z):
    """Grasp a small item lying on the table straight down across its long side; True when held."""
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
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding)
    return bool(g.holding)


import math

M, C = "right", "left"
#: where M may close on something riding the turntable (deg about its centre; the right arm reaches -120..20)
REACH_AZ = (-110.0, 15.0)
CUP_ASIDE = (0.26, -0.02)        # beside the turntable, short of the plate
HOVER = 0.07                     # how high above the grasp it waits
DESCENT_S = 1.2                  # first guess of a straight 7 cm descent, measured on each one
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


def az_of(xy, c):
    return math.degrees(math.atan2(xy[1] - c[1], xy[0] - c[0]))


def ahead(az_from, az_to, w):
    """Degrees still to turn (in the turning direction) from ``az_from`` to ``az_to``: 0..360."""
    return (az_to - az_from) * (1 if w > 0 else -1) % 360.0


def ring_point(c, r, az):
    return (c[0] + r * math.cos(math.radians(az)), c[1] + r * math.sin(math.radians(az)))


def catch(arm, where, az_goal, z, yaw, grip="open", limit_s=320.0):
    """Hover above ``az_goal`` on the ring of what ``where(info)`` locates, and go straight down to ``z`` so as to
    arrive with it: watch it come (O() polled), and go only while the turntable runs at full speed and will until
    the arrival. Close; returns the Grip, or None."""
    global DESCENT_S
    info = O()
    c, w = info["center"], info["deg_per_s"]
    p = where(info)
    rr = math.hypot(p[0] - c[0], p[1] - c[1])
    xy = ring_point(c, rr, az_goal)
    if approach(arm, (xy[0], xy[1], z + HOVER), yaws=(yaw, yaw + 90.0, yaw - 90.0), grip=grip) is None:
        return None
    t_end = clock() + limit_s
    while clock() < t_end:
        info = O()
        t_now = clock()
        d = ahead(az_of(where(info), c), az_goal, w)
        t_obs, until = info["observed_at"], info["steady_until"]
        running = abs(info["deg_per_s_now"]) > 0.99 * abs(w)
        # facts older than the change they announce can only come from the frozen (deletion) oracle: then act on
        # them as they were, the turn going on at full speed
        stale = t_now > until + 1.0
        t_arr = None
        if running and d < 300.0 and (t_obs + d / abs(w) <= until or stale):
            t_arr = t_obs + d / abs(w)
        elif not running and d < 300.0 and stale:
            t_arr = until + 0.3 + d / abs(w)
        if t_arr is not None:
            if t_arr - DESCENT_S <= t_now + 0.25:
                wait_until(t_arr - DESCENT_S)
                t0 = clock()
                try_goto(arm, (xy[0], xy[1], z), pitch=90, gentle=False)
                took = clock() - t0
                log("descent took", round(took, 2), "s; arrived", round(clock() - t_arr, 2), "s after the plan")
                DESCENT_S = 0.5 * DESCENT_S + 0.5 * took
                return robot.gripper(arm, "close")
        robot.wait(1)
    log("catch: gave up")
    return None


info = O()
c, w = info["center"], info["deg_per_s"]
k = info["target_cup"]
#: close on the cup where it enters M's reach, so that the item rides through all of it afterwards
CUP_AZ = REACH_AZ[0] + 10.0 if w > 0 else REACH_AZ[1] - 10.0
log("t", round(info["t"], 1), "turn", round(w, 1), "deg/s; target cup", k, "clock", clock(), "step", robot.task.step)
try_goto(C, (-0.12, -0.20, 0.98), pitch=60, yaw=0)

# %%
info = O()
g = info["cups"][k]["reveal"]
log("cup at az", round(az_of(info["cups"][k]["axis"], c), 1), "close on it at az", CUP_AZ)
grip = catch(M, lambda f: f["cups"][k]["axis"], CUP_AZ, g["grasp"][2], CUP_AZ)
held = bool(grip is not None and grip.holding)
xy = ring_point(c, info["ring"], CUP_AZ)
try_goto(M, (xy[0], xy[1], g["grasp"][2] + 0.12), gentle=True)
log("cup held", held, "cup now", [round(v, 3) for v in O()["cups"][k]["axis"]], "rim lift",
    round(O()["cups"][k]["rim_lift"], 3))
if held:
    put_cup_down(M, {**g, "grasp": [xy[0], xy[1], g["grasp"][2]]}, CUP_ASIDE, info["table_z"])

# %%
info = O()
it = info["item"]
az = az_of(it["center"], c)
# the next point of M's reach the item comes to, a little ahead of it (time to get there first)
lead = 25.0
lo, hi = REACH_AZ
az_goal = az + lead if w > 0 else az - lead
if not (lo <= az_goal <= hi):
    az_goal = lo + 10.0 if w > 0 else hi - 10.0
yaw = (it["grip_yaw"] + ((az_goal - az + 180.0) % 360.0 - 180.0) + 90.0) % 180.0 - 90.0
z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), info["table_z"] + 0.006)
xy = ring_point(c, math.hypot(it["center"][0] - c[0], it["center"][1] - c[1]), az_goal)
for dz in (0.0, 0.004, 0.008, 0.012):
    if robot.goto(M, [xy[0], xy[1], z + dz], pitch=90, yaw=yaw, dry_run=True).reached:
        z += dz
        break
log("item at az", round(az, 1), "catch at az", round(az_goal, 1), "yaw", round(yaw, 1))
grip = catch(M, lambda f: f["item"]["center"], az_goal, z, yaw, grip=0.55)
held = bool(grip is not None and grip.holding)
try_goto(M, (xy[0], xy[1], z + 0.12), gentle=True)
log("item held", held, "item bottom", round(O()["item"]["bottom"], 3))

# %%
info = O()
place_top(M, info["plate"], above=0.12, release_dz=0.04)
robot.home(M)
robot.home(C)
log("done", [round(v, 3) for v in O()["item"]["center"]])
