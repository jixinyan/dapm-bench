# tallest_bottle: the camera arm looks along the bottle tops from the front, level with them; the arm on the tallest
# bottle's side grasps it level round its body from the front (the bottles stand 10+ cm apart, so the open hand
# passes between those in front), lifts it a little, backs out and stands it on the plate.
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
k = info["target"]
b = info["bottles"][k]
c, top, bottom = b["center"], b["max"][2], b["min"][2]
log("heights", [round(h, 3) for h in info["heights"]], "target", k, "at", np.round(c, 3).tolist())
ARM = near_arm(c[0])
EYE = other(ARM)
SIDE = 1.0 if EYE == "right" else -1.0
# the eye looks at the tops from the front, a little above them (its camera looks 23 deg below the fingers)
xs = [bb["center"][0] for bb in info["bottles"]]
tops = max(bb["max"][2] for bb in info["bottles"])
for xyz in ((float(np.mean(xs)), -0.12, tops + 0.02), (SIDE * 0.1, -0.15, tops + 0.0)):
    if ok(try_goto(EYE, xyz, pitch=-10, yaw=0, dry_run=True)):
        log("eye looks along the tops:", ok(try_goto(EYE, xyz, pitch=-10, yaw=0, path="swing")))
        break
robot.home(EYE)

# %%
info = O()
b = info["bottles"][k]
c, top, bottom = b["center"], b["max"][2], b["min"][2]
z = bottom + min(0.12, 0.45 * (top - bottom))
grasp = None
for arm in (ARM, EYE):
    for dz in (0.0, 0.03, -0.02):
        # both poses reachable (a dry run plans from where the hand is now, so as joint swings)
        if ok(try_goto(arm, (c[0], c[1] - 0.12, z + dz), pitch=0, yaw=0, dry_run=True, path="swing")) and \
                ok(try_goto(arm, (c[0], c[1], z + dz), pitch=0, yaw=0, dry_run=True, path="swing")):
            grasp = (arm, dz)
            break
    if grasp:
        break
log("level grasp", grasp, np.round([c[0], c[1], z], 3).tolist())
if grasp:
    ARM, dz = grasp
    z += dz
    try_goto(ARM, (c[0], c[1] - 0.12, z), pitch=0, yaw=0, grip="open", path="swing")
    try_goto(ARM, (c[0], c[1], z), path="line", gentle=True, contact=True)
    g = robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.02), path="line", gentle=True, contact=True)
    S["held"] = O()["bottles"][k]["min"][2] > bottom + 0.01
    S["arm"], S["grip_dz"] = ARM, z - bottom
    log("holding", g.holding, "lifted", S["held"])

# %%
if S["held"]:
    ARM = S["arm"]
    p = O()["plate"]
    px, py, floor = p["center"][0], p["center"][1], p["min"][2] + 0.01
    hz = robot.state()[ARM].at
    go_by(ARM, (0, -0.15, 0.0), path="line", gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.03), gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.012), gentle=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, -0.10, 0.0), path="line")
    info = O()
    log("placed; bottle at", np.round(info["bottles"][k]["center"], 3).tolist(), "tilt", round(info["tilt_deg"][k], 1))
robot.home("both")
wait_s(1.0)
