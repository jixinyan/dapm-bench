# which_cup_full: the arm on the target cup's side looks into it from just above its mouth (wrist camera straight
# down), then grasps the cup round its body from above (when that misses, level round its body from the front) and
# stands it on the coaster.
# %%
S = {"held": False, "grip_dz": None, "arm": None}


def ok(m):
    return m is not None and m.ok


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def approach(pitch):
    """From where the hand comes in to a grasp at ``pitch``: 10 cm back along the fingers."""
    rad = math.radians(pitch)
    return np.array([0.0, -math.cos(rad), math.sin(rad)]) * 0.10


def first_ok(arm, xyz, options, **kw):
    """The first (pitch, yaw) of ``options`` whose goto to xyz, and to its approach point, a dry run accepts as
    exact."""
    for pitch, yaw in options:
        for p in (np.asarray(xyz, float) + approach(pitch), xyz):
            m = try_goto(arm, p, pitch=pitch, yaw=yaw, dry_run=True, path="swing", **kw)
            if m is None or not m.ok or any("out of reach" in str(n) for n in (m.notes or [])):
                break
        else:
            return pitch, yaw
    return None


def look_down_at(arm, xyz, height=0.16):
    """Put the arm's wrist camera about ``height`` above ``xyz``, looking straight down (the camera sits ~9 cm
    above and 3 cm behind the grasp point at pitch 67, and looks 23 deg below the fingers); the fingertips stay
    7 cm above the rim (from 3 cm, they caught it and moved the cup)."""
    for dy in (-0.03, -0.06, -0.09):
        g = (xyz[0], xyz[1] + dy, xyz[2] + height - 0.09)
        m = try_goto(arm, g, pitch=67, yaw=0, dry_run=True)
        if m is not None and m.ok:
            return try_goto(arm, g, pitch=67, yaw=0, path="swing")
    return None


info = O()
k = info["target"]
cup = info["cups"][k]
c, top, bottom = cup["center"], cup["max"][2], cup["min"][2]
ARM = near_arm(c[0])
EYE = other(ARM)
log("target cup", k, "at", np.round(c, 3).tolist(), "top", round(top, 3), "arm", ARM)
# the arm on the cup's side looks (the other one would sweep across the row of cups to get there)
m = look_down_at(ARM, (c[0], c[1], top))
log("eye above the cup:", None if m is None else m.ok)
robot.home(ARM)

# %%
info = O()
cup = info["cups"][info["target"]]
c, top, bottom = cup["center"], cup["max"][2], cup["min"][2]
z = top - 0.03
opts = None
for arm in (ARM, EYE):
    opts = first_ok(arm, (c[0], c[1], z), ((90, 0), (90, 90), (80, 0), (70, 0), (60, 0)))
    if opts is not None:
        ARM, EYE = arm, other(arm)
        break
log("grasp", np.round([c[0], c[1], z], 3).tolist(), ARM, opts)
if opts is not None:
    pitch, yaw = opts
    back = approach(pitch)
    g = np.array([c[0], c[1], z])
    try_goto(ARM, g + back, pitch=pitch, yaw=yaw, grip="open", path="swing")
    try_goto(ARM, g, path="line", gentle=True, contact=True)
    grip = robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.10), path="line", gentle=True, contact=True)
    S["held"] = O()["cups"][info["target"]]["min"][2] > bottom + 0.05
    S["grip_dz"] = z - bottom
    S["arm"] = ARM
    log("holding", grip.holding, "lifted", S["held"])

# %%
# the grasp from above missed (the cup's rim is thin): take it level round its body from the front instead
if not S["held"]:
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.08))
    robot.home("both")
    info = O()
    cup = info["cups"][info["target"]]
    c, top, bottom = cup["center"], cup["max"][2], cup["min"][2]
    zl = bottom + 0.55 * (top - bottom)
    for arm in (ARM, EYE):
        if ok(try_goto(arm, (c[0], c[1] - 0.12, zl), pitch=0, yaw=0, dry_run=True, path="swing")) and \
                ok(try_goto(arm, (c[0], c[1], zl), pitch=0, yaw=0, dry_run=True, path="swing")):
            try_goto(arm, (c[0], c[1] - 0.12, zl), pitch=0, yaw=0, grip="open", path="swing")
            try_goto(arm, (c[0], c[1], zl), path="line", gentle=True, contact=True)
            grip = robot.gripper(arm, "close")
            go_by(arm, (0, 0, 0.03), path="line", gentle=True, contact=True)
            S["held"] = O()["cups"][info["target"]]["min"][2] > bottom + 0.015
            S["grip_dz"], S["arm"] = zl - bottom, arm
            log("level grasp", arm, "holding", grip.holding, "lifted", S["held"])
            break

# %%
if S["held"]:
    info = O()
    co = info["coaster"]
    px, py, floor = co["center"][0], co["center"][1], co["max"][2]
    ARM = S["arm"]
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.08), gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.008), gentle=True, contact=True)
    robot.gripper(ARM, "open")
    if robot.state()[ARM].angles[0] < 45:          # held level from the front: back out before rising
        go_by(ARM, (0, -0.10, 0.0), path="line")
    go_by(ARM, (0, 0, 0.08))
    info = O()
    log("placed; cup at", np.round(info["cups"][info["target"]]["center"], 3).tolist(), "tilt",
        round(info["tilt_deg"], 1))
robot.home("both")
wait_s(1.0)
