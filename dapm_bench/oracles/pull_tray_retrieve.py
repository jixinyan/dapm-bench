# pull_tray_retrieve: one arm hooks its closed fingers inside the tray's near rim and pulls the tray towards the robot
# until the object is within reach; the arm on whichever side the object then is takes it (upright or tipped over)
# to the plate; the other arm looks.
# %%
S = {"held": False, "grip_dz": None, "arm": None}
NEAR_Y = 0.04                    # pull until the object is about here
info = O()
log("tray", info["tray"], "object", info["object"], "tilt", round(info["object_tilt_deg"], 1))
PULLER = near_arm(info["tray"]["center"][0])
SIDE = 1.0 if PULLER == "right" else -1.0


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def first_ok(arm, xyz, options, **kw):
    """The first (pitch, yaw) of ``options`` whose goto to xyz a dry run accepts."""
    for pitch, yaw in options:
        m = try_goto(arm, xyz, pitch=pitch, yaw=yaw, dry_run=True, **kw)
        if m is not None and m.ok:
            return pitch, yaw
    return None


# the other arm looks at the tray from its side, high up
try_goto(other(PULLER), (-SIDE * 0.25, -0.05, TABLE_Z + 0.35), pitch=50, yaw=SIDE * 20, path="swing")

# %%
info = O()
tray, obj, plate = info["tray"], info["object"], info["plate"]
x_hook = tray["center"][0] + SIDE * 0.03
y_hook = tray["min"][1] + 0.045                     # inside the near rim (its wall is 2 cm thick)
z_hook = tray["min"][2] + 0.036                     # the fingertips just above the floor (2 cm thick), below the rim
MAX_PULL = 0.30
try_goto(PULLER, (x_hook, y_hook - 0.10, z_hook + 0.15), pitch=60, yaw=0, grip="close", path="swing")
log("hook", [round(x_hook, 3), round(y_hook, 3), round(z_hook, 3)])
try_goto(PULLER, (x_hook, y_hook, z_hook + 0.06), pitch=60, yaw=0)
m = try_goto(PULLER, (x_hook, y_hook, z_hook), path="line", contact=True)
# slowly, a few cm at a time, watching the object: until it is within reach (the hook slips a little on the rim,
# so how far is not known beforehand), the tray's near edge kept off the plate
done = 0.0
while done < MAX_PULL:
    i = O()
    room = i["tray"]["min"][1] - (plate["max"][1] + 0.025)
    step = min(0.04, room, i["object"]["center"][1] - NEAR_Y, MAX_PULL - done)
    if step < 0.005:
        break
    if try_goto(PULLER, (x_hook, y_hook - done - step, z_hook), path="line", gentle=True, contact=True) is None:
        break
    done += step
    i = O()
    log("pulled", round(done, 3), "tray", np.round(i["tray"]["center"], 3).tolist(), "obj",
        np.round(i["object"]["center"], 3).tolist(), "tilt", round(i["object_tilt_deg"], 1))
go_by(PULLER, (0, -0.03, 0.12), path="line")
robot.gripper(PULLER, "open")
robot.home(PULLER)
robot.wait(5)
info = O()
log("after pull: tray", np.round(info["tray"]["center"], 3).tolist(), "object", np.round(info["object"]["center"], 3).tolist(),
    "tilt", round(info["object_tilt_deg"], 1))

# %%
info = O()
obj = info["object"]
c = obj["center"]
ARM = near_arm(c[0])
S["arm"] = ARM
try_goto(other(ARM), (-(1.0 if ARM == "right" else -1.0) * 0.25, -0.05, TABLE_Z + 0.35), pitch=50, yaw=0, path="swing")
h = obj["max"][2] - obj["min"][2]
if info["object_tilt_deg"] < 30 and h < 0.15:
    # upright and short (a can): from above if it can, else tilted
    z = obj["min"][2] + max(0.03, min(h - 0.03, 0.12))
    opts = first_ok(ARM, (c[0], c[1], z), ((90, 0), (75, 0), (60, 0), (45, 0)))
    log("upright grasp", ARM, np.round([c[0], c[1], z], 3).tolist(), opts)
elif info["object_tilt_deg"] < 30:
    # upright and tall (a bottle): from the robot's side, low on its body, the hand about level (a tilted pinch on
    # a standing cylinder slips down along the fingers)
    z = obj["min"][2] + 0.07
    opts = first_ok(ARM, (c[0], c[1], z), ((15, 0), (0, 0), (30, 0), (45, 0)))
    log("tall grasp", ARM, np.round([c[0], c[1], z], 3).tolist(), opts)
else:
    # lying: across its axis, at its middle
    up = info["object_up"]
    axis = math.degrees(math.atan2(up[1], up[0]))
    across = ((axis + 90) + 90) % 180 - 90           # pitch 90: yaw 0 closes the fingers along x
    z = c[2]
    opts = first_ok(ARM, (c[0], c[1], z), ((90, across), (75, 0), (60, 0)))
    log("lying grasp", ARM, np.round([c[0], c[1], z], 3).tolist(), "axis", round(axis, 1), opts)
if opts is not None:
    pitch, yaw = opts
    rad = math.radians(pitch)
    back = np.array([0.0, -math.cos(rad), math.sin(rad)]) * 0.10
    g = np.array([c[0], c[1], z])
    try_goto(ARM, g + back * 0.8, pitch=pitch, yaw=yaw, grip="open", path="swing")
    try_goto(ARM, g, path="line", gentle=True, contact=True)
    grip = robot.gripper(ARM, "close")
    before = obj["min"][2]
    go_by(ARM, (0, -0.04, 0.10), path="line", gentle=True, contact=True)
    S["held"] = robot.state()[ARM].holding is not False      # None: stopped wide open on something wide
    S["grip_dz"] = z - before
    # where the object's own origin is from the grasp (what "on the plate" measures; a lying bottle's is at one end)
    S["origin_dxy"] = (info["object_xyz"][0] - c[0], info["object_xyz"][1] - c[1])
    log("grip holding", grip.holding, "after lift", S["held"], "origin off", np.round(S["origin_dxy"], 3).tolist())

# %%
if S["held"]:
    ARM = S["arm"]
    info = O()
    p = info["plate"]
    off = np.array(S["origin_dxy"])
    if info["object_tilt_deg"] >= 30 and np.linalg.norm(off) > 0.03 and opts is not None and opts[0] == 90:
        # lying: turn the hand so the object's origin end points at the robot; set down with that end on the plate,
        # its body over the table beyond the plate (not hanging off the table's front edge)
        turn = -90.0 - math.degrees(math.atan2(off[1], off[0]))
        turn = (turn + 180) % 360 - 180
        yaw2 = opts[1] + turn
        go_by(ARM, (0, 0, 0.05), path="line", gentle=True)
        m = try_goto(ARM, (p["center"][0], p["center"][1] + 0.12, p["max"][2] + S["grip_dz"] + 0.14), pitch=90,
                     yaw=yaw2, gentle=True)
        if m is not None:
            off = np.linalg.norm(off) * np.array([0.0, -1.0])
        log("turned the hand by", round(turn, 1), "to yaw", round(yaw2, 1), "done", m is not None)
    px, py = p["center"][0] - off[0], p["center"][1] - off[1]
    floor = p["min"][2] + 0.008
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.12), gentle=True)
    try_goto(ARM, (px, py, floor + S["grip_dz"] + 0.015), gentle=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.08))
    log("placed; object at", np.round(O()["object"]["center"], 3).tolist())
robot.home("both")
robot.wait(5)
