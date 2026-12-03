# find_small_in_clutter: the camera arm looks down behind the occluder that hides the item (from above, where the
# item shows); the arm on the item's side takes it from above, fingers across its narrow side (opened just wider
# than it: the far finger goes into the gap behind the occluder), and puts it on the plate.
# %%
S = {"held": False, "arm": None, "grip_dz": None}


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def ok(m):
    return m is not None and m.ok


info = O()
it = info["item"]
c, top, bottom = it["center"], it["max"][2], it["min"][2]
ARM = near_arm(c[0])
EYE = other(ARM)
log("item", info["item_id"], "at", np.round(c, 3).tolist(), "top", round(top, 3), "arm", ARM)
# the eye looks down at the item from above and in front (wrist camera at pitch 67 looks straight down)
for dy in (-0.03, -0.06, -0.10):
    g = (c[0], c[1] + dy, top + 0.12)
    if ok(try_goto(EYE, g, pitch=67, yaw=0, dry_run=True)):
        log("eye above the item:", ok(try_goto(EYE, g, pitch=67, yaw=0, path="swing")))
        break
robot.home(EYE)

# %%
info = O()
it, shape = info["item"], info["item_shape"]
c, top, bottom = it["center"], it["max"][2], it["min"][2]
z = max(bottom + 0.5 * (top - bottom), top - 0.015)
# pitch <= 90 at yaw Y closes the fingers along (cos Y, sin Y). First across the narrow side, opened a little
# wider than it (the far finger goes into the gap behind the object that hid it); else, for a short item, across
# its length (the fingers then reach out sideways, clear of that object)
def fold(a):
    a = (a + 180.0) % 360.0 - 180.0
    return a - 180.0 if a > 90.0 else a + 180.0 if a <= -90.0 else a


ways = [(fold(shape["long_deg"] + 90.0), shape["width"])]
if shape["length"] <= 0.07:
    ways.append((fold(shape["long_deg"]), shape["length"]))
grasp = None
for arm in (ARM, EYE):
    for yaw, span in ways:
        for pitch in (90, 80, 70, 60):
            if ok(try_goto(arm, (c[0], c[1], z + 0.06), pitch=pitch, yaw=yaw, dry_run=True, path="swing")) and \
                    ok(try_goto(arm, (c[0], c[1], z), pitch=pitch, yaw=yaw, dry_run=True, path="swing")):
                grasp = (arm, pitch, yaw, min(1.0, (span + 0.025) / 0.09))
                break
        if grasp:
            break
    if grasp:
        break
log("grasp", grasp, "shape", {k: round(v, 3) for k, v in shape.items()})
if grasp:
    ARM, pitch, yaw, opening = grasp
    try_goto(ARM, (c[0], c[1], z + 0.06), pitch=pitch, yaw=yaw, path="swing")
    robot.gripper(ARM, opening)
    try_goto(ARM, (c[0], c[1], z), path="line", gentle=True, contact=True)
    g = robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.08), path="line", gentle=True, contact=True)
    S["held"] = O()["item"]["min"][2] > bottom + 0.04
    S["arm"], S["grip_dz"] = ARM, z - bottom
    log("holding", g.holding, "lifted", S["held"])

# %%
if S["held"]:
    ARM = S["arm"]
    p = O()["plate"]
    px, py, floor = p["center"][0], p["center"][1], p["min"][2] + 0.012
    hz = robot.state()[ARM].at[2]
    try_goto(ARM, (px, py, max(hz, floor + S["grip_dz"] + 0.05)), gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.012), gentle=True, contact=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.06))
    log("placed; item at", np.round(O()["item"]["center"], 3).tolist())
robot.home("both")
wait_s(1.0)
