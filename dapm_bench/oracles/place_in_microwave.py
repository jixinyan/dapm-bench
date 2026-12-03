# place_in_microwave: the right arm comes down over the cup with its hand level and takes it round its middle,
# lifts it, and looks at where the cup now sits in the hand (the grasp slips: the cup slides back towards the palm). It
# carries the cup to the opening and in, over the coaster by where the cup's axis now is in the hand, and presses it
# down onto the coaster (the press stands a cup that hangs tilted upright on the pads). It looks at where the cup now
# stands on the coaster and, if it is off the middle, lifts it a little, shifts it and sets it down again; then it
# lets go.
# The left arm (the door is on its side) looks into the microwave from beside the opening while the cup goes down.
# A reading of the cup that disagrees with where the held cup can be (more than 6.5 cm from the grasp-time estimate
# carried along by the hand) is not of the held cup: the oracle then keeps the grasp-time estimate (so the
# frozen-facts run is the open-loop plan, and it sets the cup down once, uncorrected).
# %%
o = O()
mw, cup, coaster = o["microwave"], o["cup"], o["coaster"]
arm, cam = "right", "left"
inside = mw["inside"]
front = float(mw["front_y"])
cc, kc = np.array(cup["center"]), np.array(coaster["center"])
r_cup, h_cup = 0.5 * float(cup["diameter"]), float(cup["height"])
k_top = float(coaster["top_z"])
lift = 0.015                                              # carry the cup this far above where it is set down
# grasp the cup a little above its middle, and with the hand 3.5 cm over the table (lower, it touches it)
hold = max(0.55 * h_cup, float(o["table_z"]) + 0.035 - float(cup["bottom_z"]))
grasp = [float(cc[0]), float(cc[1]), float(cup["bottom_z"]) + hold]
log("cup", [round(v, 3) for v in grasp], "coaster", kc.round(3).tolist(), "inside", inside, "front", round(front, 3))


def reaches(arm_, p, **kw):
    """The arm can hold this pose (wherever it is now: a joint swing is allowed for the check)."""
    try:
        return bool(robot.goto(arm_, [float(v) for v in p], dry_run=True, **{"path": "swing", **kw}).reached)
    except Exception:  # noqa: BLE001
        return False


def can_go(arm_, p, **kw):
    """The arm can move there from where it is now, on a straight line (or a swing close to it)."""
    try:
        return bool(robot.goto(arm_, [float(v) for v in p], dry_run=True, **{"path": "auto", **kw}).reached)
    except Exception:  # noqa: BLE001
        return False


def go(arm_, p, swing=True, **kw):
    """To p: straight if it can, else via a point 8 cm above it (each leg straight), else on a joint swing."""
    if can_go(arm_, p, **kw):
        return try_goto(arm_, p, **kw)
    up = [p[0], p[1], p[2] + 0.08]
    if can_go(arm_, up, **kw):
        try_goto(arm_, up, **kw)
        rest = {k: v for k, v in kw.items() if k != "grip"}
        if can_go(arm_, p, path="line", **rest):
            return try_goto(arm_, p, path="line", **rest)
    return try_goto(arm_, p, **{**kw, "path": "swing"}) if swing else None


def rot(v, deg):
    c_, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1], v[2]])


def hand_place(rel_bottom, low_rel_z, u=None, tilt=0.0):
    """The hand over the coaster, the cup's lowest point 4 mm above it, for a cup standing upright in the hand with
    its base centre ``rel_bottom`` from the hand (a tilted cup is stood upright by the press that sets it down: it
    turns back on the pads)."""
    return [float(kc[0] - rel_bottom[0]), float(kc[1] - rel_bottom[1]), float(k_top + 0.004 - low_rel_z)]


def outside(p, rel_bottom):
    """Straight back from ``p`` until the cup is clear in front of the opening, ``lift`` higher."""
    return [p[0], float(front - 0.06 - r_cup - max(0.0, rel_bottom[1])), p[2] + lift]


# plan with the cup upright in the hand: a level pick from above, a level place
upright = (np.array([0.0, 0.0, -hold]), -hold, np.zeros(3), 0.0)
pick_yaw = next((yw for yw in (0, 15, -15, 30) if reaches(arm, grasp, pitch=0, yaw=yw)
                 and reaches(arm, [grasp[0], grasp[1], grasp[2] + 0.10], pitch=0, yaw=yw)), 0)
p0 = hand_place(*upright)
place_yaw = next((yw for yw in (0, 10, -10, 20, -20) if reaches(arm, p0, pitch=0, yaw=yw)
                  and reaches(arm, outside(p0, upright[0]), pitch=0, yaw=yw)), 0)
log("pick yaw", pick_yaw, "place yaw", place_yaw, "place (upright)", [round(v, 3) for v in p0])

# %%
go(arm, [grasp[0], grasp[1], grasp[2] + 0.10], pitch=0, yaw=pick_yaw, grip="open")
if try_goto(arm, grasp, pitch=0, yaw=pick_yaw, gentle=True, path="line") is None:
    try_goto(arm, grasp, pitch=0, yaw=pick_yaw, gentle=True, path="swing")
log("holding", robot.gripper(arm, "close").holding)
st0 = robot.state()[arm]
at0, yaw0 = np.array(st0.at, float), float(st0.angles[1])
c0 = O()["cup"]
rel_c0 = np.array(c0["center"], float) - at0              # the cup as grasped (it has not moved yet)
up_pt = [float(at0[0]), float(at0[1]), float(at0[2] + 0.08)]
if try_goto(arm, up_pt, gentle=True, path="line") is None:
    try_goto(arm, up_pt, gentle=True, path="swing")
wait_s(0.6)

# %%
# how the cup hangs in the hand now
st = robot.state()[arm]
at, yaw_now = np.array(st.at, float), float(st.angles[1])
seen = O()["cup"]
fresh = float(np.linalg.norm(np.array(seen["center"], float) - (at + rel_c0))) < 0.065
if fresh:
    up = np.array(seen["up"], float)
    rel_c = np.array(seen["center"], float) - at
    low_rel = float(seen["bottom_z"]) - at[2]
else:
    up, rel_c = np.array([0.0, 0.0, 1.0]), rel_c0
    low_rel = float(c0["bottom_z"]) - at0[2]
tilt = math.acos(max(-1.0, min(1.0, float(up[2]))))
# the press that sets the cup down turns it upright on the pads (about the grasp point): where its axis and base are
# then, from the hand
along = float(rel_c @ up)
perp = rel_c - along * up                                  # from the grasp point to the cup's axis, square to it
k = np.cross(up, [0.0, 0.0, 1.0])
if np.linalg.norm(k) > 1e-6:
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    perp = (np.eye(3) + math.sin(tilt) * K + (1.0 - math.cos(tilt)) * (K @ K)) @ perp
rel_b = perp + np.array([0.0, 0.0, along - 0.5 * h_cup])  # the base centre from the hand, the cup upright
low_up = float(rel_b[2])
log("in hand: fresh", fresh, "tilt", round(math.degrees(tilt), 1), "base from hand (upright)", rel_b.round(3).tolist(),
    "low now", round(low_rel, 3))

# the hand turns from yaw_now to the place yaw: what it holds turns with it
for yw in [place_yaw] + [v for v in (0, 10, -10, 20, -20) if v != place_yaw]:
    d = yw - yaw_now
    target = hand_place(rot(rel_b, d), low_up)
    # carried in with the cup as it hangs now: its lowest point ``lift`` over the coaster
    out = outside([target[0], target[1], target[2] + max(0.0, low_up - low_rel)], rot(rel_b, d))
    if reaches(arm, target, pitch=0, yaw=yw) and reaches(arm, out, pitch=0, yaw=yw):
        place_yaw = yw
        break
log("place yaw", place_yaw, "hand at", [round(v, 3) for v in target], "outside", [round(v, 3) for v in out])
go(arm, out, pitch=0, yaw=place_yaw, gentle=True)

# the camera arm: on the door's side of the opening, above the open door's top edge (lower, its links meet the door),
# looking in and down through the opening at the coaster


def aim(p, t):
    dx, dy, dz = t[0] - p[0], t[1] - p[1], t[2] - p[2]
    return math.degrees(math.atan2(-dz, math.hypot(dx, dy))), math.degrees(math.atan2(-dx, dy))


x_left = float(inside["min"][0]) + 0.03
floor, top = float(inside["min"][2]), float(inside["max"][2])
look = [float(kc[0]), float(kc[1]), k_top]
cands = [[x_left - 0.02, front - 0.28, top + 0.04], [x_left + 0.02, front - 0.30, top + 0.08],
         [x_left + 0.04, front - 0.26, top + 0.06]]
for p in cands:
    cpitch, cyaw = aim(p, look)
    try:
        m = robot.goto(cam, p, pitch=cpitch, yaw=cyaw, dry_run=True, path="swing")
    except Exception:  # noqa: BLE001
        continue
    if not m.reached or any("next to" in n for n in m.notes):
        continue
    m = go(cam, p, swing=False, pitch=cpitch, yaw=cyaw)
    if m is not None and m.ok:
        log("camera arm at", [round(v, 3) for v in p], "pitch", round(cpitch), "yaw", round(cyaw))
        break

# %%
# in over the coaster, then down onto it with a light press (6 mm past touching), which stands a tilted cup upright
try_goto(arm, [target[0], target[1], out[2]], gentle=True, path="line")
try_goto(arm, [target[0], target[1], target[2] - 0.01], gentle=True, contact=True)
# where the cup stands on the coaster now (its base's middle): if off the coaster's middle, lift it 1 cm, shift it by
# as much and set it down again. A reading of a cup more than 6.5 cm from the hand is not of the held cup.
for _ in range(2):
    hand = np.array(robot.state()[arm].at, float)
    c = O()["cup"]
    base = np.array(c["center"], float) - np.array(c["up"], float) * (0.5 * h_cup)
    if float(np.linalg.norm(base[:2] - hand[:2])) > 0.065:
        break
    err = kc[:2] - base[:2]
    log("on the coaster: off by", err.round(4).tolist())
    if not 0.003 < float(np.linalg.norm(err)) < 0.04:
        break
    try_goto(arm, [float(hand[0]), float(hand[1]), float(hand[2] + 0.01)], gentle=True, path="line")
    try_goto(arm, [float(hand[0] + err[0]), float(hand[1] + err[1]), float(hand[2] + 0.01)], gentle=True,
             path="line")
    try_goto(arm, [float(hand[0] + err[0]), float(hand[1] + err[1]), float(hand[2] - 0.006)], gentle=True,
             contact=True)
robot.gripper(arm, "open")
wait_s(0.8)
log("released", {k: O()[k] for k in ("offset", "on_coaster")}, "tilt", round(O()["cup"]["tilt_deg"], 1))

# %%
try_goto(arm, out, path="line")
robot.home(cam)
wait_s(1.0)
log("done", {k: O()[k] for k in ("offset", "on_coaster")})
