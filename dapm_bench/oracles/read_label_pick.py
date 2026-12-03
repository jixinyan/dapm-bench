# read_label_pick: the arm on the target can's side takes it from above (fingers closing front to back, clear of
# its neighbours), lifts it and turns it about half round so its label faces the head camera (the picture is saved
# as label_view.npy: proof that turning a can shows the label), then stands it on the plate.
# %%
S = {"held": False, "arm": None, "grip_dz": None, "yaw": None}


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def ok(m):
    return m is not None and m.ok


def turn_to(arm, yaw):
    """Turn the hand to ``yaw`` where it is; the Move, or None when refused."""
    try:
        return robot.goto(arm, None, yaw=float(yaw), gentle=True)
    except (NotExecuted, Blocked, Dropped) as e:
        log("turn failed", arm, round(yaw, 1), type(e).__name__, str(e)[:200])
        return None


info = O()
k = info["target"]
c = info["cans"][k]
ctr, top, bottom = c["center"], c["max"][2], c["min"][2]
log("target", k, "id", info["ids"][k], "at", np.round(ctr, 3).tolist(), "face", round(info["face_dir_deg"][k], 1))
z = top - 0.03
grasp = None
for arm in (near_arm(ctr[0]), other(near_arm(ctr[0]))):
    for pitch, yaw in ((90, 90), (90, 0), (80, 90), (70, 90)):
        if ok(try_goto(arm, (ctr[0], ctr[1], z + 0.05), pitch=pitch, yaw=yaw, dry_run=True)) and \
                ok(try_goto(arm, (ctr[0], ctr[1], z), pitch=pitch, yaw=yaw, dry_run=True)):
            grasp = (arm, pitch, yaw)
            break
    if grasp:
        break
log("grasp", grasp)
if grasp:
    ARM, pitch, yaw = grasp
    try_goto(ARM, (ctr[0], ctr[1], z + 0.05), pitch=pitch, yaw=yaw, grip="open", path="swing")
    try_goto(ARM, (ctr[0], ctr[1], z), path="line", gentle=True, contact=True)
    g = robot.gripper(ARM, "close")
    go_by(ARM, (0, 0, 0.08), path="line", gentle=True, contact=True)
    S["held"] = O()["cans"][k]["min"][2] > bottom + 0.04
    S["arm"], S["grip_dz"], S["yaw"] = ARM, z - bottom, yaw
    log("holding", g.holding, "lifted", S["held"])

# %%
if S["held"]:
    # turn the can half round (two quarter turns of the wrist) so the label faces the robot, and look
    ARM = S["arm"]
    # turn in small steps, each planned from where the label points now: near yaw +-90 the wrist may flip half a
    # turn (the same finger pose) and turn the can the other way; the label shows within ~70 deg of the camera
    for _ in range(8):
        f = O()["face_dir_deg"][k]
        left = (-90.0 - f + 180.0) % 360.0 - 180.0          # still to turn for the label to face the robot
        if abs(left) < 20.0:
            break
        yaw_now = robot.state()[ARM].angles[1]
        step = max(-30.0, min(30.0, left))
        if abs(yaw_now + step) > 88.0:                      # the other way round stays inside the wrist's range
            step = -math.copysign(30.0, step)
        if not ok(turn_to(ARM, yaw_now + step)):
            break
        log("turned", round(step, 1), "face now", round(O()["face_dir_deg"][k], 1), "hand", robot.state()[ARM].angles)
    try:
        img = robot.image("head")
        with open("label_view.npy", "wb") as f:
            np.save(f, np.asarray(img))
        log("saved head picture", np.asarray(img).shape)
    except Exception as e:  # noqa: BLE001 - the proof picture is optional
        log("no picture:", type(e).__name__, str(e)[:120])

# %%
if S["held"]:
    ARM = S["arm"]
    p = O()["plate"]
    px, py, floor = p["center"][0], p["center"][1], p["min"][2] + 0.012
    hz = robot.state()[ARM].at[2]
    try_goto(ARM, (px, py, max(hz, floor + S["grip_dz"] + 0.05)), gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.01), gentle=True, contact=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.06))
    log("placed; can at", np.round(O()["cans"][k]["center"], 3).tolist())
robot.home("both")
wait_s(1.0)
