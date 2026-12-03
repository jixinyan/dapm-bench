# stack_by_size: the camera arm looks at the boxes from the middle of the table; the arm on the boxes' side puts the
# middle box on the biggest, then the smallest on the middle one (grasped from above at half its height, across its
# narrower side unless a finger would come down on another box; carried level, its middle over the target's).
# %%
S = {"arm": None, "done": 0}


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def ok(m):
    return m is not None and m.ok


def fold(a):
    a = (a + 180.0) % 360.0 - 180.0
    return a - 180.0 if a > 90 else a + 180.0 if a < -90 else a


#: an open finger's outer face from the hand's middle (open, the pads stand 9 cm apart)
FINGER = 0.057


def clearance(info, k, y):
    """How far (m) the open fingers, over box k and closing along yaw y, stay outside the other boxes' footprints."""
    c = np.array(info["boxes"][k]["center"][:2])
    d = np.array([math.cos(math.radians(y)), math.sin(math.radians(y))])
    worst = 1.0
    for j, b in enumerate(info["boxes"]):
        if j == k:
            continue
        a = math.radians(info["yaw_deg"][j])
        e1, e2 = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        for s in (-1.0, 1.0):
            w = c + s * FINGER * d - np.array(b["center"][:2])
            worst = min(worst, max(abs(float(w @ e1)) - info["size"][j][0] / 2,
                                   abs(float(w @ e2)) - info["size"][j][1] / 2))
    return worst


def grasp_yaw(info, k):
    """Fingers across one side of the box (pitch 90: yaw Y closes along (cos Y, sin Y)): the narrower side the open
    hand spans, unless its fingers would come down on another box (they stand a few cm apart)."""
    yaw, size = info["yaw_deg"][k], info["size"][k]
    opts = sorted((w, y) for y, w in ((yaw, size[0]), (yaw + 90.0, size[1])) if w <= 0.08)
    if not opts:
        opts = [(min(size[0], size[1]), yaw if size[0] <= size[1] else yaw + 90.0)]
    for w, y in opts:
        if clearance(info, k, y) > 0.01:
            return fold(y)
    return fold(max(opts, key=lambda o: clearance(info, k, o[1]))[1])


def tops():
    return [[round(v, 3) for v in b["center"][:2]] + [round(b["min"][2], 3), round(b["max"][2], 3)]
            for b in O()["boxes"]]


def shift(arm, d, fallback=True, **kw):
    """Move the hand by d along a straight line, else (``fallback``) as the planner likes."""
    m = go_by(arm, d, path="line", gentle=True, **kw)
    if fallback and (m is None or not m.reached):
        at = np.array(robot.state()[arm].at) + np.asarray(d, float)
        m = try_goto(arm, at, gentle=True, **kw)
    return m


def move_onto(arm, k, j):
    """Take box k from above and set it on box j."""
    info = O()
    b = info["boxes"][k]
    c, top, bottom = b["center"], b["max"][2], b["min"][2]
    h = top - bottom
    # the fingers close at the box's half height (it does not turn in them as the hand carries it); the fingertips,
    # ~1.4 cm below, stay clear of the table
    z = max(bottom + h / 2, bottom + 0.016)
    yaw = grasp_yaw(info, k)
    try_goto(arm, (c[0], c[1], top + 0.06), pitch=90, yaw=yaw, grip="open", path="swing")
    try_goto(arm, (c[0], c[1], z), path="line", gentle=True, contact=True)
    g = robot.gripper(arm, "close")
    carry = info["boxes"][j]["max"][2] + 0.07 + (z - bottom)      # its bottom 7 cm over the target's top
    go_by(arm, (0, 0, max(carry, z + 0.10) - z), path="line", gentle=True, contact=True)
    now = O()["boxes"][k]
    held = now["min"][2] > bottom + 0.03
    log("box", k, "yaw", round(yaw, 1), "held", g.holding, held,
        "taller by", round(now["max"][2] - now["min"][2] - h, 3))
    if not held:
        return False
    # carry it level until its middle is over the target's middle (it may hang a little off the hand's middle)
    for _ in range(3):
        info = O()
        now, t = info["boxes"][k], info["boxes"][j]
        d = np.array(t["center"][:2]) - np.array(now["center"][:2])
        if np.linalg.norm(d) < 0.004:
            break
        shift(arm, (d[0], d[1], 0.0))
    # down until its bottom is 8 mm over the target's top, and let go
    info = O()
    now, t = info["boxes"][k], info["boxes"][j]
    shift(arm, (0.0, 0.0, -(now["min"][2] - t["max"][2] - 0.008)), fallback=False, contact=True)
    log("box", k, "set at", tops())
    robot.gripper(arm, "open")
    wait_s(0.3)
    go_by(arm, (0, 0, 0.08), path="line")
    info = O()
    log("box", k, "now", tops(), "bottom", round(info["boxes"][k]["min"][2], 3),
        "on top", round(info["boxes"][j]["max"][2], 3))
    return True


info = O()
big = info["boxes"][2]["center"]
ARM = near_arm(big[0])
EYE = other(ARM)
SIDE = 1.0 if ARM == "right" else -1.0
log("boxes", [np.round(b["center"], 3).tolist() for b in info["boxes"]], "scales", info["scales"], "arm", ARM)
# the eye looks at the boxes from above the middle of the table, pointing to their side (its camera looks 23 deg
# below the fingers)
for xyz, p, yaw in (((SIDE * 0.05, -0.18, 1.05), 20, -SIDE * 90), ((SIDE * 0.02, -0.15, 1.0), 25, -SIDE * 70)):
    if ok(try_goto(EYE, xyz, pitch=p, yaw=yaw, dry_run=True)):
        log("eye looks:", ok(try_goto(EYE, xyz, pitch=p, yaw=yaw, path="swing")))
        break
robot.home(EYE)

# %%
if move_onto(ARM, 1, 2):
    S["done"] = 1

# %%
if S["done"] == 1 and move_onto(ARM, 0, 1):
    S["done"] = 2
robot.home("both")
wait_s(1.0)
