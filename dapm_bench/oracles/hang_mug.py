# hang_mug: the arm on the mug's side takes the mug round its body, pointing at the handle (so the handle sticks out
# beyond the fingertips), turns it about the vertical so the handle's opening faces along the hook, brings the
# opening just beyond the hook's tip and slides it down the hook to its middle, then lets go: the mug hangs. The
# other arm looks along the hook from beyond its tip, above the mug's path. The mug keeps the pitch it was grasped
# at, so it stays upright. The mug twists and slides in the fingers when lifted: after the lift the oracle looks again at
# where the handle's opening is relative to the hand. A reading that disagrees with where the held mug can be (more
# than 7 cm from the grasp-time estimate carried along by the hand) is not of the held mug: the oracle then keeps the
# grasp-time estimate (so the frozen-facts run is the open-loop plan).
# %%
o = O()
mug, hook = o["mug"], o["hook"]
arm = o["side"]
cam = other(arm)
s = 1.0 if arm == "right" else -1.0
root, tip = np.array(hook["root"]), np.array(hook["tip"])
d = (tip - root) / np.linalg.norm(tip - root)
dxy = d[:2] / np.linalg.norm(d[:2])
h = np.array([dxy[1], -dxy[0]]) if s > 0 else np.array([-dxy[1], dxy[0]])   # the handle's way, across the hook
body = np.array(mug["center"])
hole = np.array(mug["handle"])
hd = np.array(mug["handle_dir"][:2]) / np.linalg.norm(mug["handle_dir"][:2])
grasp = [float(body[0]), float(body[1]), float(mug["bottom_z"]) + 0.4 * float(mug["height"])]
a = float(np.dot(hole[:2] - body[:2], hd))          # the opening's distance from the body's axis
dz = float(hole[2] - grasp[2])                      # and its height above the grasp point
yaw_pick = math.degrees(math.atan2(-hd[0], hd[1]))
yaw_hang = math.degrees(math.atan2(-h[0], h[1]))
mid = root + (tip - root) * 0.5
start_hole = tip + d * 0.035


def hand_for(hole_at):
    return [float(hole_at[0] - h[0] * a), float(hole_at[1] - h[1] * a), float(hole_at[2] - dz)]


g_start, g_end = hand_for(start_hole), hand_for(mid)
g_pre = [g_start[0] + dxy[0] * 0.06, g_start[1] + dxy[1] * 0.06, g_start[2] + 0.02]
log("arm", arm, "yaw pick", round(yaw_pick, 1), "yaw hang", round(yaw_hang, 1), "a", round(a, 3), "dz", round(dz, 3),
    "hook root", root.round(3).tolist(), "tip", tip.round(3).tolist(), "g_start", [round(v, 3) for v in g_start],
    "g_end", [round(v, 3) for v in g_end])


def reaches(arm_, p, **kw):
    try:
        return bool(robot.goto(arm_, [float(v) for v in p], dry_run=True, **kw).reached)
    except Exception:  # noqa: BLE001
        return False


def pointing(pitch, yaw):
    p, y = math.radians(pitch), math.radians(yaw)
    return np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])


def back_off(p, pitch, yaw, dist):
    return [float(v) for v in np.array(p) - pointing(pitch, yaw) * dist]


def pre_grasp(pt, yw):
    """In front of the mug and above it, so the hand comes down onto the body from front and above."""
    p = back_off(grasp, pt, yw, 0.08)
    return [p[0], p[1], p[2] + 0.05]


# the plan: a pitch (the hand points at the handle as it grasps). The mug twists in the fingers when lifted and the
# hand turns by as much to bring the handle across the hook, so prefer the pitch that leaves most headings around
# yaw_hang reachable at the hook. (Pointing off the handle by some angle beta, tried too, brings the mug's body against
# the rack's pole on the way in.)
best = None
for beta in (0,):
    for pt in (0, 10, 20, 30, 40):
        if not (reaches(arm, grasp, pitch=pt, yaw=yaw_pick + beta)
                and reaches(arm, pre_grasp(pt, yaw_pick + beta), pitch=pt, yaw=yaw_pick + beta)
                and reaches(arm, g_start, pitch=pt, yaw=yaw_hang + beta)
                and reaches(arm, g_end, pitch=pt, yaw=yaw_hang + beta)):
            continue
        room = sum(reaches(arm, g, pitch=pt, yaw=yaw_hang + beta + dy, path="swing")
                   for dy in (-40, -20, 20, 40) for g in (g_start, g_end))
        key = (room, -abs(beta), -pt)
        if best is None or key > best[0]:
            best = (key, pt, beta)
pitch, beta = (best[1], best[2]) if best is not None else (None, 0)
yaw_pick += beta
log("pitch", pitch, "beta", beta, "room", best[0][0] if best else None)

# %%
pitch = 20 if pitch is None else pitch
try_goto(arm, pre_grasp(pitch, yaw_pick), pitch=pitch, yaw=yaw_pick, grip="open")
try_goto(arm, grasp, pitch=pitch, yaw=yaw_pick, gentle=True, path="line")
log("holding", robot.gripper(arm, "close").holding)
# the opening relative to the hand as grasped (the mug has not moved yet)
off0 = np.array(O()["mug"]["handle"], float) - np.array(robot.state()[arm].at, float)
try_goto(arm, [grasp[0], grasp[1], grasp[2] + 0.10], gentle=True)
wait_s(0.6)

# %%
# the camera arm: beyond the hook's tip and above the mug's way, looking back along the hook
for dist, up in ((0.20, 0.12), (0.16, 0.16), (0.24, 0.10), (0.12, 0.20)):
    p = [float(mid[0] + dxy[0] * dist), float(mid[1] + dxy[1] * dist), float(mid[2] + up)]
    cyaw = math.degrees(math.atan2(dxy[0], -dxy[1]))
    cpitch = math.degrees(math.atan2(up, dist))
    if reaches(cam, p, pitch=cpitch, yaw=cyaw):
        try_goto(cam, p, pitch=cpitch, yaw=cyaw)
        log("camera arm at", [round(v, 3) for v in p], "pitch", round(cpitch), "yaw", round(cyaw))
        break

# %%
# where the handle's opening is relative to the hand now (the grasp is never exactly as planned), and the yaw that
# turns it across the hook: the hand turns about the vertical, so the offset turns with it
st = robot.state()[arm]
gp = np.array(st.at, float)
seen = np.array(O()["mug"]["handle"], float)
fresh = float(np.linalg.norm(seen - (gp + off0))) < 0.07
off = seen - gp if fresh else off0
log("opening seen", seen.round(3).tolist(), "fresh", fresh, "moved in the hand by", (off - off0).round(3).tolist())
turn = math.degrees(math.atan2(h[1], h[0]) - math.atan2(off[1], off[0]))
yaw_hang = float(st.angles[1]) + turn


def rot(v, deg):
    c_, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1], v[2]])


off_h = rot(off, turn)


def hand_for(hole_at):
    return [float(v) for v in np.array(hole_at) - off_h]


g_start, g_end = hand_for(start_hole), hand_for(mid)
g_pre = [g_start[0] + dxy[0] * 0.06, g_start[1] + dxy[1] * 0.06, g_start[2] + 0.02]
log("offset", off.round(3).tolist(), "yaw hang", round(yaw_hang, 1), "g_start", [round(v, 3) for v in g_start])
if reaches(arm, [g_pre[0], g_pre[1], g_pre[2] + 0.04], pitch=pitch, yaw=yaw_hang):
    try_goto(arm, [g_pre[0], g_pre[1], g_pre[2] + 0.04], pitch=pitch, yaw=yaw_hang, gentle=True)
try_goto(arm, g_pre, pitch=pitch, yaw=yaw_hang, gentle=True)
try_goto(arm, g_start, gentle=True, path="line")
for _ in range(3):                                  # corrections from what the opening's true place is
    err = np.array(O()["mug"]["handle"]) - start_hole
    log("at the tip: off by", err.round(3).tolist())
    if not 0.006 < np.linalg.norm(err) < 0.08:      # close enough, or not a reading of the held mug
        break
    g_start = [float(v) for v in np.array(g_start) - err]
    g_end = [float(v) for v in np.array(g_end) - err]
    try_goto(arm, g_start, gentle=True, path="line")
try_goto(arm, g_end, gentle=True, path="line", contact=True)
log("on the hook", round(O()["handle_to_hook"], 3))
robot.gripper(arm, "open")
wait_s(0.6)
log("let go", {k: O()[k] for k in ("handle_to_hook", "hanging")})

# %%
try_goto(arm, back_off(g_end, pitch, yaw_hang, 0.08), path="line")
try_goto(arm, back_off(g_end, pitch, yaw_hang, 0.08), by=(0, 0, 0.06))
wait_s(1.0)
log("done", {k: O()[k] for k in ("handle_to_hook", "hanging")})
