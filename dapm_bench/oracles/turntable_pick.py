# turntable_pick: a tracking oracle. The right arm (the screen stands on the left) waits near the part of the ring
# it reaches; it watches the target (where it is now and how fast the turntable turns at this moment) and, when the
# target is about to pass through that arc, moves just behind where it will be, looks again, goes in, corrects once
# and grasps. The turntable turns stop and go, so it only ever predicts a second or two ahead. Time is the robot's
# own clock and "held" the gripper's own sense, so with stale facts (the deletion check) it acts on the old state.
# The left arm looks over the screen.
# %%
ARM, EYE = "right", "left"
PITCH, YAW = 75.0, 0.0           # tilted, pointing away from the robot: reaches the near half of the ring
#: the part of the ring nearest the robot the tilted grasp reaches well (azimuth, degrees; 0 = +x, -90 = -y)
ARC = (-80.0, -55.0)
BACK = 0.08                      # the approach starts this far back along the pointing direction
AHEAD_S = 2.0                    # how far ahead it predicts when it moves in (the move to the hover takes ~1.5 s)
DESCENT_S = 1.0                  # what the last approach takes
POINT = np.array([0.0, math.cos(math.radians(PITCH)), -math.sin(math.radians(PITCH))])
S = {"held": False, "tries": 0, "grip_dz": None}


def now():
    """Simulated time from the robot's step count (0.2 s a step)."""
    return robot.state().step * 0.2


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def target_at(info, t):
    """The target's centre (x, y), bottom and top z, and azimuth (deg) at time t, if the turntable keeps the rate it
    turns at in ``info``."""
    c, b = info["center"], info["target"]
    p = b["center"]
    r = math.hypot(p[0] - c[0], p[1] - c[1])
    a = math.atan2(p[1] - c[1], p[0] - c[0]) + math.radians(info["deg_per_s"]) * (t - info["t"])
    return (c[0] + r * math.cos(a), c[1] + r * math.sin(a)), b["min"][2], b["max"][2], (math.degrees(a) + 180) % 360 - 180


def grasp_point(info, t):
    (x, y), lo, hi, _ = target_at(info, t)
    z = lo + max(0.025, min(0.6 * (hi - lo), hi - lo - 0.025))
    return np.array([x, y, z])


def attempt():
    """One timed grasp as the target comes into the arc: True held, False missed, None not now."""
    info = O()
    a = target_at(info, now() + AHEAD_S)[3]
    if not ARC[0] <= a <= ARC[1]:
        return None
    g = grasp_point(info, now() + AHEAD_S)
    m = try_goto(ARM, g, pitch=PITCH, yaw=YAW, dry_run=True)
    if m is None or not m.ok:
        return None
    if try_goto(ARM, g - BACK * POINT, pitch=PITCH, yaw=YAW, grip="open") is None:
        return False
    info = O()                                   # look again, just before going in
    g = grasp_point(info, now() + DESCENT_S)
    t0 = now()
    log("going in at", round(t0, 2), np.round(g, 3).tolist(), "az", round(target_at(info, t0)[3], 1),
        "rate", round(info["deg_per_s"], 1))
    m = try_goto(ARM, g, pitch=PITCH, yaw=YAW, path="line", contact=True)
    info = O()
    want = grasp_point(info, now() + 0.3)
    at = np.array(m.at) if m is not None else g
    log("descent took", round(now() - t0, 2), "off", np.round(want - at, 3).tolist())
    if np.linalg.norm((want - at)[:2]) > 0.008:
        try_goto(ARM, want, pitch=PITCH, yaw=YAW, path="line", contact=True)
    robot.gripper(ARM, "close")
    S["grip_dz"] = float(want[2] - info["target"]["min"][2])
    go_by(ARM, (0, -0.05, 0.08), path="line", gentle=True, contact=True)      # up and back: the reach ends ahead
    held = robot.state()[ARM].holding is not False      # None: stopped wide open on something wide
    log("closed: holding", held)
    if held:
        return True
    robot.gripper(ARM, "open")
    go_by(ARM, (0, -0.06, 0.06))
    return False


# the eye arm looks at the turntable over the screen, out of the right arm's way; the right arm gets ready in the
# grasp's orientation (a joint swing up high, so the lines after it keep clear of the wrist's singularity)
info = O()
log("target az", round(info["azimuth_deg"], 1), "rate now", info["deg_per_s"], "box", info["target"])
try_goto(EYE, (-0.12, -0.14, TABLE_Z + 0.46), pitch=55, yaw=-15, path="swing")
READY = (0.10, -0.02, TABLE_Z + 0.20)
try_goto(ARM, READY, pitch=PITCH, yaw=YAW, path="swing")
S["deadline"] = now() + 300.0

# %%
while not S["held"] and S["tries"] < 4 and now() < S["deadline"]:
    r = attempt()
    if r is None:
        robot.wait(1)
        continue
    S["tries"] += 1
    S["held"] = r
    if not r:
        try_goto(ARM, READY, pitch=PITCH, yaw=YAW, path="swing")

# %%
if S["held"]:
    info = O()
    p = info["plate"]
    px, py = p["center"][0], p["center"][1]
    floor = p["min"][2] + 0.008
    try_goto(ARM, READY, gentle=True)                 # a waypoint: the straight line from the ring may leave reach
    if try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.12), gentle=True) is None:
        try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.12), gentle=True, path="swing")
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.015), gentle=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, -0.05, 0.08))
    log("placed")
robot.home("both")
robot.wait(5)
