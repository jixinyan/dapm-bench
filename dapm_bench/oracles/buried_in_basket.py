# buried_in_basket: the other arm (C) looks into the box from its own side and goes home; the arm on the box's side
# (M) takes out, one at a time, the highest object lying over the target and puts it down beside the box, until
# nothing lies over the target (and, if the fingers cannot reach the target, the object nearest it), then takes the
# target to the plate. The pile and the target are found through O().
# %%
OPEN_MAX = 0.09         # m between the pads, fully open
OPEN_MARGIN = 0.02      # opened this much wider than the object


def close_grip(arm):
    """Close the gripper; when the API refuses (the fingertips rest on something), close again, which closes
    anyway. Returns the Grip."""
    try:
        return robot.gripper(arm, "close")
    except Exception as e:  # noqa: BLE001
        log("close refused, closing anyway:", str(e)[:80])
        return robot.gripper(arm, "close")


def approach(arm, xyz, yaws, pitch=90):
    """Go to ``xyz`` with the first yaw of ``yaws`` the arm reaches it at and can go straight down 6 cm from;
    returns the yaw, or None."""
    for yaw in yaws:
        m = robot.goto(arm, [float(v) for v in xyz], pitch=pitch, yaw=yaw, path="swing", dry_run=True)
        if not m.reached:
            continue
        down = robot.goto(arm, [float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.06], pitch=pitch, yaw=yaw,
                          dry_run=True)
        if not down.reached:
            continue
        if try_goto(arm, xyz, pitch=pitch, yaw=yaw, path="swing", grip="open") is not None:
            return yaw
    return None


def grasp(arm, it, above_z):
    """Grasp an object straight down across its narrow side, at half its height (fingertips clear of what it
    lies on), and lift it to ``above_z``; returns the height of the grasp point over its bottom, or None."""
    x, y, _ = it["center"]
    g = it["grip_yaw"]
    yaw = approach(arm, (x, y, max(it["top"] + 0.08, above_z)), (g, g + 180.0 if g < 0 else g - 180.0))
    if yaw is None:
        return None
    # open only as wide as the object needs (fully open, the fingers hit the walls and the objects beside it)
    robot.gripper(arm, min(1.0, (2.0 * it["half_across"] + OPEN_MARGIN) / OPEN_MAX))
    z = max(it["bottom"] + 0.5 * (it["top"] - it["bottom"]), it["bottom"] + 0.015)
    for dz in (0.0, 0.006, 0.012):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            z += dz
            break
    g = close_grip(arm)
    try_goto(arm, (x, y, max(it["top"] + 0.08, above_z)), gentle=True)
    log("grasp", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding)
    return (z - it["bottom"]) if g.holding else None


def look_into_box(arm, box):
    """The camera arm's wrist camera beside the box, on the arm's own side, looking down into it (a few tries)."""
    c, rim = box["center"], box["rim_z"]
    side = 1.0 if arm == "right" else -1.0
    for dx, dy, dz in ((0.22, -0.14, 0.14), (0.18, -0.18, 0.18), (0.26, -0.10, 0.12), (0.20, -0.22, 0.22)):
        eye = (c[0] + side * dx, c[1] + dy, rim + dz)
        d = (c[0] - eye[0], c[1] - eye[1], box["floor_z"] - eye[2])
        ang = dict(pitch=round(math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1]))), 1),
                   yaw=round(math.degrees(math.atan2(d[1], d[0])), 1), roll=0)
        try:
            if robot.goto(arm, [float(v) for v in eye], dry_run=True, **ang).reached:
                try_goto(arm, eye, grip="open", **ang)
                robot.look(f"{arm}_wrist")
                return True
        except Exception:  # noqa: BLE001
            continue
    log("look: no pose", arm)
    return False


info = O()
box = info["box"]
M = near_arm(box["center"][0])
C = other(M)
log("target", info["target_name"], "under", len(info["reveal"]["over"]), "objects; M", M, "C", C)
look_into_box(C, box)
robot.home(C)            # out of the way of M, which works over the box

# %%
n_out, failed = 0, {}
for step in range(10):
    info = O()
    if info["revealed"] or n_out >= len(info["aside"]):
        break
    # the highest object over the target, the ones a grasp failed on last
    it = sorted(info["reveal"]["over"], key=lambda o: failed.get(o["index"], 0))[0]
    held = grasp(M, it, info["box"]["rim_z"] + 0.10)
    if held is None:
        failed[it["index"]] = failed.get(it["index"], 0) + 1
        robot.gripper(M, "open")
        continue
    ax, ay = info["aside"][n_out]
    place_top(M, (ax, ay, info["table_z"] + held), above=0.10, release_dz=0.02)
    n_out += 1
    log("took out", it["index"], "target revealed", O()["revealed"])

# %%
def nearest_in_box(info):
    """(index, footprint) of the pile object still in the box nearest the target, or None."""
    box, t = info["box"], info["target"]["center"]
    near = []
    for i, f in enumerate(box["pile"]):
        c = f["center"]
        if (abs(c[0] - box["center"][0]) < box["half"] and abs(c[1] - box["center"][1]) < box["half"]
                and c[2] < box["rim_z"]):
            near.append((math.hypot(c[0] - t[0], c[1] - t[1]), i, f))
    return min(near)[1:] if near else None


robot.home(C)
for attempt in range(4):
    info = O()
    if grasp(M, info["target"], info["box"]["rim_z"] + 0.10) is not None:
        break
    robot.gripper(M, "open")
    # what lies beside the target may stop the fingers: take the nearest object out too
    near = nearest_in_box(info)
    if near is None or n_out >= len(info["aside"]):
        continue
    i, f = near
    held = grasp(M, f, info["box"]["rim_z"] + 0.10)
    if held is None:
        robot.gripper(M, "open")
        continue
    ax, ay = info["aside"][n_out]
    place_top(M, (ax, ay, info["table_z"] + held), above=0.10, release_dz=0.02)
    n_out += 1
    log("took out", i, "from beside the target")
info = O()
place_top(M, info["plate"], above=0.12, release_dz=0.04)
robot.home(M)
log("done", [round(v, 3) for v in O()["target"]["center"]])
