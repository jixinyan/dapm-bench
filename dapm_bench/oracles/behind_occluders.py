# behind_occluders: the arm on the hiding book's side lifts that book by its top edge, carries it out of the row
# towards the robot and sets it down to the side (its neighbours stay standing), then takes the item to the plate;
# the other arm looks over the row.
# %%
S = {"moved": False, "held": False, "grip_dz": None}
info = O()
K = info["slot"]
RV = info["reveal"]
book = info["books"][K]
ARM = near_arm(book["center"][0])
EYE = other(ARM)
SIDE = 1.0 if ARM == "right" else -1.0
log("slot", K, "books", len(info["books"]), "item", info["item"], "reveal", RV)


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def first_ok(arm, xyz, options, **kw):
    for pitch, yaw in options:
        m = try_goto(arm, xyz, pitch=pitch, yaw=yaw, dry_run=True, **kw)
        if m is not None and m.ok:
            return pitch, yaw
    return None


g = np.array(RV["grasp"])
# the arm that reaches the book's top edge from just above it (the nearer one first)
for a in (ARM, other(ARM)):
    m1 = try_goto(a, g + [0, 0, 0.05], pitch=90, yaw=90, dry_run=True)
    m2 = try_goto(a, g, pitch=90, yaw=90, dry_run=True)
    if m1 is not None and m1.ok and m2 is not None and m2.ok:
        ARM = a
        break
EYE = other(ARM)
SIDE = 1.0 if ARM == "right" else -1.0
log("book arm", ARM)
# the other arm looks down over the row from its own side
try_goto(EYE, (-SIDE * 0.22, -0.12, TABLE_Z + 0.40), pitch=65, yaw=0, path="swing")

# %%
try_goto(ARM, g + [0, 0, 0.05], pitch=90, yaw=90, grip="open", path="swing")
m = try_goto(ARM, g, path="line", gentle=True)
grip = robot.gripper(ARM, "close")
log("book grip", grip.holding, grip.width_m)
if grip.holding:
    go_by(ARM, (0, 0, RV["lift"]), path="line", gentle=True, contact=True)
    go_by(ARM, RV["motion"], path="line", gentle=True, contact=True)
    here = O()["books"][K]
    park = (SIDE * info["park"][0], info["park"][1])
    z_hold = g[2] + RV["lift"]
    try_goto(ARM, (park[0], park[1], z_hold), path="line", gentle=True, contact=True)
    go_by(ARM, (0, 0, -RV["lift"] + 0.008), path="line", gentle=True, contact=True)
    robot.gripper(ARM, "open")
    go_by(ARM, (0, 0, 0.10), path="line")
    S["moved"] = True
info = O()
log("after move: moved_m", np.round(info["moved_m"], 3).tolist(), "tilt", np.round(info["tilt_deg"], 1).tolist())

# %%
info = O()
it = info["item"]
c = it["center"]
lo, hi = it["min"][2], it["max"][2]
z = max(hi - 0.015, lo + 0.012)
ARM2 = near_arm(c[0]) if S["moved"] else ARM
opts = first_ok(ARM2, (c[0], c[1], z), ((90, 90), (90, 0), (75, 0), (60, 0)))
log("item grasp", ARM2, np.round([c[0], c[1], z], 3).tolist(), opts)
if opts is not None:
    pitch, yaw = opts
    rad = math.radians(pitch)
    back = np.array([0.0, -math.cos(rad), math.sin(rad)]) * 0.10
    gi = np.array([c[0], c[1], z])
    try_goto(ARM2, gi + back * 0.8, pitch=pitch, yaw=yaw, grip="open", path="swing")
    try_goto(ARM2, gi, path="line", gentle=True, contact=True)
    grip = robot.gripper(ARM2, "close")
    go_by(ARM2, (0, -0.04, 0.10), path="line", gentle=True, contact=True)
    S["held"] = robot.state()[ARM2].holding is not False      # None: stopped wide open on something wide
    S["grip_dz"] = z - lo
    S["arm"] = ARM2
    log("item holding", grip.holding, "after lift", S["held"])

# %%
if S["held"]:
    A = S["arm"]
    p = O()["plate"]
    px, py = p["center"][0], p["center"][1]
    floor = p["min"][2] + 0.008
    try_goto(A, (px, py, floor + S["grip_dz"] + 0.12), gentle=True)
    try_goto(A, (px, py, floor + S["grip_dz"] + 0.015), gentle=True)
    robot.gripper(A, "open")
    go_by(A, (0, 0, 0.08))
info = O()
log("end: item", np.round(info["item"]["center"], 3).tolist(), "tilt", np.round(info["tilt_deg"], 1).tolist())
robot.home("both")
robot.wait(5)
