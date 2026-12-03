# Cover primitives of the generic oracle: lift the cup over a place and set it aside (the two steps of an upturned
# cup's ``reveal`` fact). Copied from the demo's oracles/shell_game.py (vendor/SOURCES.md); the item under it is
# taken with prim_core's pick "low". Runs after prim_core.py; defines functions only.
# %%
CUP_HOLD_DZ = 0.008      # a carried cup is put down with its rim this far above the table, then let go


def lift_cup(arm, r, lift=None):
    """Grasp an upside-down cup round its upturned bottom (straight down) and lift it; True when held.
    (oracles/shell_game.py; the close through prim_core.close_grip)"""
    g = r["grasp"]
    yaw = approach(arm, (g[0], g[1], g[2] + 0.10))
    if yaw is None:
        return False
    if try_goto(arm, g, pitch=90, yaw=yaw, gentle=True) is None:
        return False
    held = close_grip(arm)
    m = try_goto(arm, (g[0], g[1], g[2] + (lift or r["lift"])), gentle=True)
    log("lift_cup", arm, [round(v, 3) for v in g], "holding", held, "lifted", m is not None)
    return held and m is not None


def put_cup_down(arm, r, xy, table_z, carry=0.17):
    """Carry the held cup ``carry`` above where it was grasped (clear of the other cups) over ``xy``, put it down
    on its rim and let go. (oracles/shell_game.py)"""
    g = r["grasp"]
    z_grip = table_z + r["height"] - 0.02 + CUP_HOLD_DZ
    for c in (carry, carry - 0.03, carry - 0.06, 0.09):          # as high as the arm reaches, here and there
        if robot.goto(arm, [g[0], g[1], g[2] + c], dry_run=True).reached and \
                robot.goto(arm, [xy[0], xy[1], g[2] + c], dry_run=True).reached:
            carry = c
            break
    try_goto(arm, (g[0], g[1], g[2] + carry), gentle=True)
    # straight across at that height (a joint swing could dip the cup onto the others)
    if try_goto(arm, (xy[0], xy[1], g[2] + carry), gentle=True, path="line") is None:
        try_goto(arm, (xy[0], xy[1], g[2] + carry), gentle=True)
    try_goto(arm, (xy[0], xy[1], z_grip), gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (xy[0], xy[1], z_grip + 0.10))


def op_lift_cover(args, facts):
    """Lift the cup at a place with the arm on its side (the right one for the middle cup). A blind "place"
    policy lifts the cup at its guessed place instead."""
    if BLIND.get("policy") == "place":
        S["guess"] = int(BLIND["place"])
        args = dict(facts["covers"][S["guess"]]["reveal"][0]["args"])
    x = float(args["grasp"][0])
    arm = near_arm(x) if abs(x) > 0.03 else "right"
    if S["holding"] == arm:
        arm = other(arm)
    if lift_cup(arm, args):
        S["cover"] = (arm, dict(args))
    else:
        robot.gripper(arm, "open")
        S["cover"] = None


def op_set_aside(args, facts):
    """Put the lifted cup down on the table beside the row, on its arm's side."""
    held = S.get("cover")
    if not held:
        log("set_aside: no cup held")
        return
    arm, lifted = held
    put_cup_down(arm, lifted, facts["aside"][arm], float(facts.get("table_z", TABLE_Z)))
    S["cover"] = None


def guessed_place(obj, facts):
    """A blind guess: the item where the cup at the guessed place stands."""
    ax = facts["covers"][S.get("guess", BLIND["place"])]["axis"]
    return shifted(obj, ax[0] - obj["center"][0], ax[1] - obj["center"][1])


BLIND_TARGET["place"] = guessed_place
OPS["lift_cover"] = op_lift_cover
OPS["set_aside"] = op_set_aside
