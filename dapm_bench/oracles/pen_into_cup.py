# pen_into_cup: the arm on the pen's side grasps the marker from above across its middle, lifts it, turns the
# gripper level (in place, slowly) so the marker stands in its fingers, and carries it over the cup on the other
# side. The grasp slips as it lifts (the marker pivots between the finger pads), so held level the marker leans:
# the oracle looks at it in the hand (the facts now), tilts the hand by the lean so the marker stands vertical,
# puts its lower end over the cup's mouth, lowers it to the bottom and lets go. The other arm first looks at the cup
# from beside it, then makes way.
# With the facts of the start only (the frozen oracle), the marker is not seen in the hand: it assumes no lean,
# and the lower end misses the mouth.
# %%
o = O()
pen, cup = o["pen"], o["cup"]
table = float(o["table_z"])
arm = near_arm(pen["center"][0])
cam = other(arm)
c, a = np.array(pen["center"]), np.array(pen["axis"])
# the end that points up once the gripper is level: the third axis of a top grasp at yaw Y is (-sin Y, cos Y)
u = a if abs(math.degrees(math.atan2(-a[0], a[1]))) <= 90 else -a
Y = math.degrees(math.atan2(-u[0], u[1]))
below = pen["length"] / 2                      # grasp at the middle: no turning moment while the hand turns
g = c
rim = np.array(cup["rim"])
log("arm", arm, "pen", [round(v, 3) for v in c], "yaw", round(Y, 1), "below", round(below, 3),
    "rim", rim.round(3).tolist(), "table", round(table, 3))


def reaches(arm_, p, **kw):
    try:
        return bool(robot.goto(arm_, [float(v) for v in p], dry_run=True, **kw).reached)
    except Exception:  # noqa: BLE001
        return False


def go_by(arm_, d, **kw):
    try:
        return robot.goto(arm_, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm_, [round(float(v), 3) for v in d], type(e).__name__, str(e)[:200])
        return None


# a level pose over the cup that this arm reaches: the marker stays vertical for any yaw at pitch 0, roll 0
above_cup = [float(rim[0]), float(rim[1]), float(rim[2] + below + 0.03)]
in_cup = [float(rim[0]), float(rim[1]), float(rim[2] + below - 0.045)]
YAWS = (0, -20, 20, -40, 40, -60, 60)
level = next((yw for yw in YAWS if reaches(arm, above_cup, pitch=0, yaw=yw, roll=0)
              and reaches(arm, in_cup, pitch=0, yaw=yw, roll=0)), 0)
# where to turn the marker upright: between the pen and the cup, high enough for its lower end to clear the table
turn = None
for z_turn in (table + below + 0.05, table + below + 0.08):
    for f in (0.0, 0.2, 0.4, 0.6, 0.8):
        p = [float(g[0] + f * (rim[0] - g[0])), float(g[1] + f * (rim[1] - g[1])), float(z_turn)]
        if reaches(arm, p, pitch=0, yaw=level, roll=0) and reaches(arm, p, pitch=90, yaw=Y):
            turn = p
            break
    if turn is not None:
        break
log("level yaw", level, "turn at", turn)

# the camera arm: beside the cup on its outer side, looking at the rim
s = 1.0 if rim[0] > 0 else -1.0
for dx, dy, dz, pitch in ((0.13, -0.10, 0.12, 35), (0.10, -0.14, 0.15, 40), (0.06, -0.16, 0.18, 45)):
    p = [float(rim[0] + s * dx), float(rim[1] + dy), float(rim[2] + dz)]
    yaw = math.degrees(math.atan2(-(rim[0] - p[0]), rim[1] - p[1]))
    if reaches(cam, p, pitch=pitch, yaw=yaw):
        try_goto(cam, p, pitch=pitch, yaw=yaw)
        log("camera arm at", [round(v, 3) for v in p], "pitch", pitch, "yaw", round(yaw, 1))
        break

# %%
top = float(pen["top_z"])
# the fingers close on the marker's middle line, or as low as the fingertips clear the table (~1.4 cm above it)
z_grip = max(float(c[2]), table + 0.0145)
try_goto(arm, (float(g[0]), float(g[1]), top + 0.10), pitch=90, yaw=Y, grip="open")
try_goto(arm, (float(g[0]), float(g[1]), z_grip), pitch=90, yaw=Y, gentle=True)
held = robot.gripper(arm, "close").holding
log("held", held, "at", round(z_grip, 3))
try_goto(arm, (float(g[0]), float(g[1]), top + 0.12), gentle=True)

# %%
if turn is not None:
    try_goto(arm, (turn[0], turn[1], top + 0.12), pitch=90, yaw=Y, gentle=True)
    try_goto(arm, turn, pitch=90, yaw=Y, gentle=True)
    for k in (1, 2, 3):           # turn level in three steps, the marker swinging less
        try_goto(arm, turn, pitch=90 - 30 * k, yaw=Y + (level - Y) * k / 3, roll=0, gentle=True, path="swing")
    wait_s(0.5)


def in_hand():
    """The marker's middle, upward axis and length from the facts now, when they show it in this hand."""
    p = O()["pen"]
    centre, hand = np.array(p["center"]), np.array(robot.state()[arm].at)
    if np.linalg.norm(centre - hand) > 0.06:
        return None
    ax = np.array(p["axis"])
    return centre, (ax if ax[2] > 0 else -ax), float(p["length"])


def lean_deg(up, yaw):
    """How far the marker's top leans along the fingers' pointing direction (deg); pitching the hand down by d
    turns the marker's top that way by d (pitch turns about the fingers' closing axis, which is its pivot)."""
    h = math.radians(yaw)
    fwd = np.array([-math.sin(h), math.cos(h), 0.0])
    return math.degrees(math.atan2(float(up @ fwd), float(up[2])))


# %%
# the camera arm makes way (the carrying hand, tilted, passes where it stood); look at the marker in the hand and
# stand it vertical: tilt the hand against its lean
robot.home(cam)
pitch, yaw = 0.0, float(level)
seen = in_hand()
if seen is not None:
    angles = robot.state()[arm].angles
    lean = lean_deg(seen[1], angles[1])
    want = float(angles[0]) - lean
    log("in hand: lean", round(lean, 1), "hand", [round(float(v), 1) for v in angles], "pitch to", round(want, 1))
    # as much of the correction as the arm reaches over the cup; the rest of the lean is left to the aim below
    found = None
    yaws = sorted({float(level + d) for d in (0, -20, 20, -40, 40)} | {0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0},
                  key=lambda v: abs(v - level))
    for part in (1.0, 0.9, 0.8, 0.7, 0.55, 0.4):
        for yw in yaws:
            if reaches(arm, above_cup, pitch=want * part, yaw=yw, roll=0) and \
                    reaches(arm, in_cup, pitch=want * part, yaw=yw, roll=0):
                found = (want * part, float(yw))
                break
        if found:
            break
    if found:
        pitch, yaw = found
        log("hand pitch", round(pitch, 1), "yaw", yaw)
else:
    log("the marker is not seen in the hand: assume it hangs straight")
try_goto(arm, above_cup, pitch=pitch, yaw=yaw, roll=0, gentle=True)
wait_s(0.3)

# %%
# put the lower end over the mouth (seen again now), then lower it in along the marker
seen = in_hand()
if seen is not None:
    centre, up, length = seen
    low = centre - up * length / 2
    # the lower end 3 cm above the rim, the marker's line crossing the rim's height at the mouth's middle
    shift = rim + up * (0.03 / max(up[2], 0.2)) - low
    log("lower end", low.round(3).tolist(), "tilt", round(math.degrees(math.acos(min(1.0, up[2]))), 1),
        "shift", shift.round(3).tolist())
    go_by(arm, shift, path="line", gentle=True)
    # along the marker, from 3 cm above the rim down to the cup's bottom (the move stops on touching it), or as
    # deep as the arm reaches (at least 4.5 cm below the rim): a marker let go deep in the cup leans at most against
    # the rim
    for depth in (0.10, 0.09, 0.08, 0.075):
        down = up * (depth / max(up[2], 0.2))
        try:
            reach = robot.goto(arm, None, by=[float(v) for v in -down], path="line", dry_run=True).reached
        except Exception:  # noqa: BLE001
            reach = False
        if reach:
            break
    log("down along the marker by", round(depth, 3), "reachable", reach)
    go_by(arm, -down, path="line", gentle=True, contact=True)
else:
    try_goto(arm, in_cup, gentle=True, contact=True)
robot.gripper(arm, "open")
wait_s(0.5)
h = math.radians(robot.state()[arm].angles[1])
back = np.array([math.sin(h), -math.cos(h), 0.0]) * 0.08     # away from where the fingers point
go_by(arm, back)
go_by(arm, (0, 0, 0.10))
wait_s(1.0)
log("done", O()["pen"], "low", round(O()["pen_low_z"], 3))
