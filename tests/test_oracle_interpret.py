"""The generic oracle's interpreter (dapm_bench/oracles/areas/interpret.py) run on a fake robot: it re-reads the
facts before every step, so live facts steer it and frozen ones do not."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ORACLES = Path(__file__).resolve().parents[1] / "dapm_bench" / "oracles"


class NotExecuted(Exception):
    pass


class Blocked(Exception):
    pass


class Dropped(Exception):
    pass


class FakeRobot:
    def __init__(self, facts_seq, frozen=False, close_raises=None):
        self.facts_seq, self.frozen, self.close_raises = list(facts_seq), frozen, close_raises
        self.oracle_calls, self.calls = 0, []
        self.task = SimpleNamespace(step=0)

    def _call(self, op, args, kw):
        assert op == "oracle"
        i = 0 if self.frozen else min(self.oracle_calls, len(self.facts_seq) - 1)
        self.oracle_calls += 1
        return self.facts_seq[i]

    def goto(self, arm, xyz, **kw):
        self.calls.append(("goto", arm, xyz, kw))
        return SimpleNamespace(ok=True, reached=True, notes=[], at=xyz)

    def gripper(self, arm, cmd):
        self.calls.append(("gripper", arm, cmd))
        if cmd == "close" and self.close_raises:
            raise Blocked(self.close_raises)
        return SimpleNamespace(holding=True)

    def wait(self, n):
        self.task.step += n

    def home(self, arm):
        self.calls.append(("home", arm))

    def look(self, cam):
        self.calls.append(("look", cam))


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                    # oracle.log goes here


def fake_namespace(robot):
    return {"robot": robot, "np": np, "math": math, "NotExecuted": NotExecuted, "Blocked": Blocked,
            "Dropped": Dropped}


def run_script(facts_seq, frozen=False, ops=None, robot=None):
    robot = robot or FakeRobot(facts_seq, frozen)
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py"):
        exec((ORACLES / part).read_text(), ns)
    seen = []
    for op in ops or ():
        ns["OPS"][op] = lambda args, facts, op=op: seen.append((op, args))
    exec((ORACLES / "areas/interpret.py").read_text(), ns)
    return ns, seen


F0 = {"t": 0.0, "plan": [{"op": "a", "args": {"v": 0}}, {"op": "b", "args": {"v": 0}}]}
F1 = {"t": 5.0, "plan": [{"op": "a", "args": {"v": 1}}, {"op": "b", "args": {"v": 1}}]}


def test_steps_run_in_order_with_fresh_facts():
    _, seen = run_script([F0, F0, F0, F1], ops=("a", "b"))     # _common's log, plan length, step 0, step 1
    assert seen == [("a", {"v": 0}), ("b", {"v": 1})]


def test_frozen_facts_keep_the_first_plan():
    _, seen = run_script([F0, F1, F1, F1], frozen=True, ops=("a", "b"))
    assert seen == [("a", {"v": 0}), ("b", {"v": 0})]


def test_unknown_op_ends_the_run_and_logs(tmp_path):
    _, seen = run_script([{"t": 0.0, "plan": [{"op": "nope", "args": {}}, {"op": "a", "args": {}}]}], ops=("a",))
    assert "unknown op nope" in (tmp_path / "oracle.log").read_text() and seen == []


def test_a_failing_step_is_logged_and_the_run_goes_on(tmp_path):
    robot = FakeRobot([F0])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py"):
        exec((ORACLES / part).read_text(), ns)
    seen = []
    ns["OPS"]["a"] = lambda args, facts: (_ for _ in ()).throw(NotExecuted("unreachable"))
    ns["OPS"]["b"] = lambda args, facts: seen.append("b")
    exec((ORACLES / "areas/interpret.py").read_text(), ns)
    assert seen == ["b"] and "step failed 0 a" in (tmp_path / "oracle.log").read_text()
    assert ("home", "left") in robot.calls and ("home", "right") in robot.calls


def test_a_blocked_close_does_not_end_the_run():
    plan = [{"op": "grab", "args": {}}, {"op": "after", "args": {}}]
    robot = FakeRobot([{"t": 0.0, "plan": plan}], close_raises="NOT closed")
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py"):
        exec((ORACLES / part).read_text(), ns)
    seen = []
    ns["OPS"]["grab"] = lambda args, facts: seen.append(("grab", ns["close_grip"]("left")))
    ns["OPS"]["after"] = lambda args, facts: seen.append(("after", None))
    exec((ORACLES / "areas/interpret.py").read_text(), ns)
    assert seen == [("grab", False), ("after", None)]


def test_core_ops_are_registered_and_the_prims_do_not_ask_for_facts_at_load():
    robot = FakeRobot([F0])
    ns = fake_namespace(robot)
    exec((ORACLES / "_common.py").read_text(), ns)
    calls = robot.oracle_calls
    exec((ORACLES / "areas/prim_core.py").read_text(), ns)
    assert robot.oracle_calls == calls
    assert {"look", "pick", "place", "wait_until", "observe_held", "home"} <= set(ns["OPS"])
    assert {"top", "low"} <= set(ns["PICKERS"])


def test_pick_then_place_uses_the_holding_arm():
    facts = {"t": 0.0, "plan": [{"op": "pick", "args": {"object": {"center": [0.2, 0.0, 0.76], "min": [0.18, -0.02, 0.74],
                                                                   "max": [0.22, 0.02, 0.78]}, "how": "top"}},
                                {"op": "place", "args": {"at": [-0.1, -0.2, 0.75], "how": "top"}}]}
    ns, _ = run_script([facts])
    grips = [c for c in ns["robot"].calls if c[0] == "gripper"]
    assert grips[0][1] == "right" and ("gripper", "right", "open") in grips[1:]
    assert ns["S"]["holding"] is None


def _last_goto_before_open(calls, arm):
    i = max(k for k, c in enumerate(calls) if c[:3] == ("gripper", arm, "open"))
    return next(c for c in reversed(calls[:i]) if c[0] == "goto" and c[1] == arm)


def test_place_lowers_by_the_grasp_height_and_clears_the_rim():
    obj = {"center": [0.2, 0.0, 0.76], "min": [0.18, -0.02, 0.74], "max": [0.22, 0.02, 0.78]}
    facts = {"t": 0.0, "destination": {"rim_z": 0.85},
             "plan": [{"op": "pick", "args": {"object": obj, "how": "top"}},
                      {"op": "place", "args": {"at": [-0.1, -0.2, 0.75], "how": "top"}}]}
    ns, _ = run_script([facts])
    calls = ns["robot"].calls
    release = _last_goto_before_open(calls, "right")
    assert release[2][2] == pytest.approx(0.75 + 0.025 + 0.01)     # grasped 1.5 cm under a 4 cm tall top
    carried = [c[2][2] for c in calls if c[0] == "goto" and c[1] == "right" and c[2] is not None
               and c[2][:2] == [-0.1, -0.2]]
    assert max(carried) - 0.025 >= 0.85 + 0.02                      # the item's bottom passes over the rim


DRAWER = {"handle": [0.13, -0.01, 0.95], "face_y": -0.01, "inside": {"center": [0.13, 0.05, 0.93],
          "min": [0.08, 0.0, 0.91], "max": [0.18, 0.1, 0.96], "centre": [0.13, 0.05, 0.93]},
          "pull": {"handle_half_span": 0.07, "motion": [0.0, -0.16, 0.0], "front_top_z": 0.97, "front_y": -0.01},
          "reveal": [{"op": "open_drawer", "args": {"place": 0}}]}


def run_with_drawer_prims(facts):
    robot = FakeRobot([facts])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_drawer.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    return ns, robot


def test_open_drawer_pulls_with_the_far_arm_and_homes_it():
    ns, robot = run_with_drawer_prims({"t": 0.0, "places": [DRAWER], "target_place": 0,
                                       "plan": DRAWER["reveal"]})
    assert "open_drawer" in ns["OPS"] and "from_drawer" in ns["PICKERS"]
    closes = [c for c in robot.calls if c[0] == "gripper" and c[2] == "close"]
    assert closes and closes[0][1] == "left"                        # the cabinet is right of the middle
    pulls = [c for c in robot.calls if c[0] == "goto" and c[1] == "left" and c[3].get("contact")]
    assert pulls and pulls[0][2][1] == pytest.approx(-0.01 - 0.006 - 0.16)
    assert ("home", "left") in robot.calls[robot.calls.index(closes[0]):]


def test_pick_from_drawer_records_the_grasp_height():
    item = {"center": [0.13, 0.04, 0.925], "min": [0.12, 0.0, 0.91], "max": [0.14, 0.08, 0.94]}
    ns, robot = run_with_drawer_prims({"t": 0.0, "places": [DRAWER], "target_place": 0,
                                       "plan": [{"op": "pick", "args": {"object": item, "how": "from_drawer"}}]})
    assert ns["S"]["holding"] == "right" and ns["S"]["below"] == pytest.approx(0.94 - 0.012 - 0.91)


def test_lift_cover_then_set_aside_with_the_near_arm():
    cover = {"reveal": [{"op": "lift_cover", "args": {"cover": 2, "grasp": [0.15, -0.04, 0.81], "lift": 0.12,
                                                       "height": 0.089}},
                        {"op": "set_aside", "args": {"cover": 2}}]}
    facts = {"t": 60.0, "table_z": 0.741, "covers": [{}, {}, cover], "cover_of_item": 2,
             "aside": {"left": [-0.24, -0.16], "right": [0.24, -0.16]}, "plan": cover["reveal"]}
    robot = FakeRobot([facts])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_cups.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    grips = [c for c in robot.calls if c[0] == "gripper"]
    assert grips[0] == ("gripper", "right", "close") and grips[-1] == ("gripper", "right", "open")
    down = _last_goto_before_open(robot.calls, "right")
    assert down[2][:2] == [0.24, -0.16] and down[2][2] == pytest.approx(0.741 + 0.089 - 0.02 + 0.008)


TRAY = {"center": [0.05, 0.22, 0.76], "min": [-0.1, 0.12, 0.741], "max": [0.2, 0.32, 0.78]}


def tray_facts(obj_y, tray_dy=0.0, reach=False):
    tray = {k: [v[0], v[1] + tray_dy, v[2]] for k, v in TRAY.items()}
    return {"t": 0.0, "tray": tray, "near_y": 0.04, "target": {"center": [0.06, obj_y, 0.8], "min": [0.03, obj_y - 0.03, 0.776],
                                                                "max": [0.09, obj_y + 0.03, 0.9]},
            "destination": {"box": {"min": [-0.09, -0.34, 0.741], "max": [0.09, -0.16, 0.76]}},
            "conds": {"within_reach": reach},
            "plan": [{"op": "hook_pull", "args": {"until": "within_reach", "max_pull": 0.30}}]}


def test_hook_pull_stops_when_the_condition_holds():
    seq = [tray_facts(0.25)] * 4 + [tray_facts(0.21, -0.04), tray_facts(0.17, -0.08),
                                     tray_facts(0.04, -0.21, reach=True)]
    robot = FakeRobot(seq)
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_tray.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    pulls = [c for c in robot.calls if c[0] == "goto" and c[1] == "right" and c[3].get("contact")
             and c[3].get("gentle")]
    assert 1 <= len(pulls) < 8                         # stopped on within_reach, not at max_pull
    assert ("gripper", "right", "open") in robot.calls and ("home", "right") in robot.calls


def test_hook_pull_with_frozen_facts_pulls_to_its_limit():
    robot = FakeRobot([tray_facts(0.25)], frozen=True)
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_tray.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    pulls = [c for c in robot.calls if c[0] == "goto" and c[1] == "right" and c[3].get("contact")
             and c[3].get("gentle")]
    assert sum(1 for _ in pulls) >= 5                  # it never sees the object come within reach
    assert {"upright", "tipped"} <= set(ns["PICKERS"])


def test_in_drawer_pick_reaches_straight_down_first_with_a_narrow_opening():
    item = {"center": [0.23, 0.05, 0.86], "min": [0.205, 0.04, 0.85], "max": [0.255, 0.062, 0.872]}
    drawer = dict(DRAWER, inside={"center": [0.23, 0.08, 0.88], "min": [0.13, 0.0, 0.845], "max": [0.33, 0.2, 0.95],
                                  "centre": [0.23, 0.08, 0.865]}, face_y=0.18)
    ns, robot = run_with_drawer_prims({"t": 0.0, "places": [drawer], "target_place": 0,
                                       "plan": [{"op": "pick", "args": {"object": item, "how": "in_drawer"}}]})
    reach = [c for c in robot.calls if c[0] == "goto" and c[3].get("pitch") is not None and c[3].get("grip") is not None]
    assert reach and reach[0][3]["pitch"] == 90 and reach[0][3]["grip"] < 0.75
    assert ns["S"]["holding"] == "right"


class StateRobot(FakeRobot):
    def state(self):
        return {a: SimpleNamespace(at=[0.15, -0.02, 0.9], angles=[0.0, 0.0, 0.0], holding=True)
                for a in ("left", "right")}


def test_insert_without_the_held_facts_goes_straight_into_the_mouth(tmp_path):
    pen = {"center": [0.17, -0.03, 0.756], "axis": [0.0, 1.0, 0.0], "length": 0.192, "top_z": 0.77}
    facts = {"t": 0.0, "table_z": 0.741, "pen": pen, "held": None,
             "target": {"center": pen["center"], "min": [0.16, -0.13, 0.741], "max": [0.18, 0.07, 0.77]},
             "receptacle": {"mouth": [-0.15, 0.03, 0.83]},
             "plan": [{"op": "pick", "args": {"object": {"center": pen["center"], "min": [0.16, -0.13, 0.741],
                                                         "max": [0.18, 0.07, 0.77]}, "how": "across"}},
                      {"op": "insert", "args": {"held": None, "mouth": [-0.15, 0.03, 0.83]}}]}
    robot = StateRobot([facts])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_insert.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    assert "assume it hangs straight" in (tmp_path / "oracle.log").read_text()
    release = _last_goto_before_open(robot.calls, "right")
    assert release[2] == pytest.approx([-0.15, 0.03, 0.83 + 0.096 - 0.045])
    assert ns["S"]["holding"] is None


class PullBlockedRobot(FakeRobot):
    """The left arm's pull is blocked (it raises); opening the right gripper is refused once."""
    def __init__(self, facts):
        super().__init__(facts)
        self.refused = False

    def goto(self, arm, xyz, **kw):
        if arm == "left" and kw.get("contact"):
            raise Blocked("held up from below")
        return super().goto(arm, xyz, **kw)

    def gripper(self, arm, cmd):
        if arm == "right" and cmd == "open" and not self.refused:
            self.refused = True
            raise Blocked("Grip right: open 0.49")
        return super().gripper(arm, cmd)


def test_open_drawer_falls_back_to_the_near_arm_when_the_far_one_is_blocked(tmp_path):
    robot = PullBlockedRobot([{"t": 0.0, "places": [DRAWER], "target_place": 0, "plan": DRAWER["reveal"]}])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_drawer.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    log = (tmp_path / "oracle.log").read_text()
    assert "step failed" not in log and "pulled right" in log


# -- blind policies (core/blind.py): the prims follow BLIND, set by the blind script's own cell, never looking ----
def run_blind(facts, prims, settings, robot=None):
    robot = robot or FakeRobot([facts], frozen=True)
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", *(f"areas/{p}" for p in prims)):
        exec((ORACLES / part).read_text(), ns)
    exec("BLIND.update(" + json.dumps(settings) + ")", ns)
    exec((ORACLES / "areas/interpret.py").read_text(), ns)
    return ns, robot


def test_blind_place_policy_lifts_the_guessed_cup_and_picks_there():
    def cover(k):
        x = -0.15 + 0.15 * k
        return {"axis": [x, -0.04, 0.74], "reveal": [
            {"op": "lift_cover", "args": {"cover": k, "grasp": [x, -0.04, 0.81], "lift": 0.12, "height": 0.089}},
            {"op": "set_aside", "args": {"cover": k}}]}
    covers = [cover(k) for k in range(3)]
    item = {"center": [0.15, -0.04, 0.75], "min": [0.14, -0.05, 0.741], "max": [0.16, -0.03, 0.76]}
    facts = {"t": 0.0, "table_z": 0.741, "covers": covers, "cover_of_item": 2, "target": item,
             "aside": {"left": [-0.24, -0.16], "right": [0.24, -0.16]},
             "plan": [*covers[2]["reveal"], {"op": "pick", "args": {"object": item, "how": "low"}}]}
    ns, robot = run_blind(facts, ("prim_cups.py",), {"policy": "place", "place": 0})
    lifts = [c for c in robot.calls if c[0] == "goto" and c[3].get("pitch") == 90 and c[2][2] == pytest.approx(0.81)]
    assert lifts and lifts[0][2][:2] == [-0.15, -0.04]              # the cup at place 0, not at the item's place
    picks = [c for c in robot.calls if c[0] == "goto" and c[2] is not None and c[2][2] < 0.77]
    assert picks and all(abs(c[2][0] - (-0.15)) < 0.02 for c in picks[-2:])


def test_blind_fixed_pull_pulls_what_the_start_needs_and_picks_where_the_object_rode():
    facts = dict(tray_facts(0.25))
    item = facts["target"]
    facts["plan"] = [*facts["plan"], {"op": "pick", "args": {"object": item, "how": "upright"}}]
    ns, robot = run_blind(facts, ("prim_tray.py",), {"policy": "fixed_pull"})
    assert ns["S"]["pulled"] == pytest.approx(0.25 - 0.04)           # the object's y less near_y, not max_pull
    after = robot.calls[robot.calls.index(("home", "right")) + 1:]          # the puller went home: the pick
    pick = [c for c in after if c[0] == "goto" and c[3].get("contact")]
    assert pick and pick[0][2][1] == pytest.approx(0.25 - 0.21, abs=1e-6)


def test_blind_lean_policy_pitches_against_the_assumed_slip():
    pen = {"center": [0.17, -0.03, 0.756], "axis": [0.0, 1.0, 0.0], "length": 0.192, "top_z": 0.77}
    obj = {"center": pen["center"], "min": [0.16, -0.13, 0.741], "max": [0.18, 0.07, 0.77]}
    facts = {"t": 0.0, "table_z": 0.741, "pen": pen, "held": None, "target": obj,
             "receptacle": {"mouth": [-0.15, 0.03, 0.83]},
             "plan": [{"op": "pick", "args": {"object": obj, "how": "across"}},
                      {"op": "insert", "args": {}}]}
    ns, robot = run_blind(facts, ("prim_insert.py",), {"policy": "lean", "lean_deg": 36.0},
                          robot=StateRobot([facts], frozen=True))
    above = [c for c in robot.calls if c[0] == "goto" and not c[3].get("dry_run")
             and c[2] == pytest.approx([-0.15, 0.03, 0.83 + 0.096 + 0.03])]
    assert above and above[0][3]["pitch"] == pytest.approx(-36.0)


def test_pick_low_with_frozen_facts_trusts_the_grip_not_the_stale_target():
    item = {"center": [0.15, -0.04, 0.75], "min": [0.14, -0.05, 0.741], "max": [0.16, -0.03, 0.76]}
    facts = {"t": 30.0, "table_z": 0.741, "target": item, "plan": [{"op": "pick", "args": {"object": item, "how": "low"}}]}
    ns, robot = run_blind(facts, (), {})                 # the frozen oracle: no policy, the start's facts only
    assert ns["S"]["holding"] == "right"
    assert ("gripper", "right", "open") not in robot.calls[robot.calls.index(("gripper", "right", "close")):]


def test_pick_low_with_live_facts_lets_go_of_an_item_that_did_not_come_up():
    item = {"center": [0.15, -0.04, 0.75], "min": [0.14, -0.05, 0.741], "max": [0.16, -0.03, 0.76]}
    seq = [{"t": 30.0 + k, "table_z": 0.741, "target": item, "plan": [{"op": "pick", "args": {"object": item, "how": "low"}}]}
           for k in range(40)]
    robot = FakeRobot(seq)
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    assert ns["S"]["holding"] is None and ("gripper", "right", "open") in robot.calls


def test_pick_across_grasps_toward_the_upper_end_when_told_and_hangs_the_rest_below():
    pen = {"center": [0.17, -0.03, 0.756], "axis": [0.0, 1.0, 0.0], "length": 0.192, "top_z": 0.77, "grasp_at": 0.15}
    obj = {"center": pen["center"], "min": [0.16, -0.13, 0.741], "max": [0.18, 0.07, 0.77]}
    facts = {"t": 0.0, "table_z": 0.741, "pen": pen, "held": None, "target": obj,
             "receptacle": {"mouth": [-0.15, 0.03, 0.83]}, "plan": [{"op": "pick", "args": {"object": obj, "how": "across"}}]}
    ns, robot = run_blind(facts, ("prim_insert.py",), {}, robot=StateRobot([facts], frozen=True))
    grasp = [c for c in robot.calls if c[0] == "goto" and c[3].get("gentle") and c[3].get("pitch") == 90][0]
    assert grasp[2][1] == pytest.approx(-0.03 + 0.35 * 0.192)        # the end that points up once level: +y here
    assert ns["S"]["insert"]["below"] == pytest.approx(0.85 * 0.192)


def test_the_marker_held_by_its_end_is_seen_in_the_hand():
    held = {"center": [0.15, -0.02, 0.83], "axis": [0.0, 0.0, 1.0], "length": 0.192}      # the hand 6.7 cm above it
    facts = {"t": 0.0, "held": held, "plan": []}
    robot = StateRobot([facts])
    robot.state = lambda: {a: SimpleNamespace(at=[0.15, -0.02, 0.897], angles=[0.0, 0.0, 0.0], holding=True)
                           for a in ("left", "right")}
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_insert.py"):
        exec((ORACLES / part).read_text(), ns)
    assert ns["in_hand"]("right") is not None


def _held_by_its_end_run():
    """A marker grasped near its upper end (15 % of its length), picked and inserted with live facts."""
    pen = {"center": [0.17, -0.03, 0.756], "axis": [0.0, 1.0, 0.0], "length": 0.192, "top_z": 0.77, "grasp_at": 0.15}
    obj = {"center": pen["center"], "min": [0.16, -0.13, 0.741], "max": [0.18, 0.07, 0.77]}
    facts = {"t": 0.0, "table_z": 0.741, "pen": pen, "held": None, "target": obj,
             "receptacle": {"mouth": [-0.15, 0.03, 0.83]},
             "plan": [{"op": "pick", "args": {"object": obj, "how": "across"}}, {"op": "insert", "args": {}}]}
    robot = StateRobot([facts])
    ns = fake_namespace(robot)
    for part in ("_common.py", "areas/prim_core.py", "areas/prim_insert.py", "areas/interpret.py"):
        exec((ORACLES / part).read_text(), ns)
    return robot.calls


def test_a_marker_that_may_hang_straight_down_is_carried_clear_of_the_table():
    calls = _held_by_its_end_run()
    close = calls.index(("gripper", "right", "close"))
    turn = next(i for i, c in enumerate(calls) if c[0] == "goto" and c[3].get("path") == "swing"
                and not c[3].get("dry_run"))
    carried = [c[2][2] for c in calls[close:turn] if c[0] == "goto" and c[1] == "right" and c[2] is not None
               and not c[3].get("dry_run")]
    below = 0.85 * 0.192                                     # grasped 15 % from its upper end: the rest hangs below
    assert carried and min(carried) - below >= 0.741 + 0.03 - 1e-9


def test_the_other_arm_makes_way_before_the_carrying_hand_turns_level():
    calls = _held_by_its_end_run()
    turn = next(i for i, c in enumerate(calls) if c[0] == "goto" and c[3].get("path") == "swing"
                and not c[3].get("dry_run"))
    assert ("home", "left") in calls[:turn]


def test_in_drawer_pick_near_the_back_still_reaches_in_at_roll_0_first():
    """Measured (T03 back slot, 2026-11-24): roll 180 near the back held 1 of 11 seeds, roll 0 about half."""
    item = {"center": [0.23, 0.14, 0.86], "min": [0.205, 0.13, 0.85], "max": [0.255, 0.152, 0.872]}
    drawer = dict(DRAWER, inside={"center": [0.23, 0.08, 0.88], "min": [0.13, 0.0, 0.845], "max": [0.33, 0.2, 0.95],
                                  "centre": [0.23, 0.08, 0.865]}, face_y=0.18)
    ns, robot = run_with_drawer_prims({"t": 0.0, "places": [drawer], "target_place": 0,
                                       "plan": [{"op": "pick", "args": {"object": item, "how": "in_drawer"}}]})
    reach = next(c for c in robot.calls if c[0] == "goto" and c[3].get("path") == "swing" and not c[3].get("dry_run"))
    assert reach[3]["roll"] == 0


def test_from_drawer_pick_near_the_back_keeps_the_demos_roll_180():
    item = {"center": [0.23, 0.14, 0.86], "min": [0.205, 0.13, 0.85], "max": [0.255, 0.152, 0.872]}
    drawer = dict(DRAWER, inside={"center": [0.23, 0.08, 0.88], "min": [0.13, 0.0, 0.845], "max": [0.33, 0.2, 0.95],
                                  "centre": [0.23, 0.08, 0.865]}, face_y=0.18)
    ns, robot = run_with_drawer_prims({"t": 0.0, "places": [drawer], "target_place": 0,
                                       "plan": [{"op": "pick", "args": {"object": item, "how": "from_drawer"}}]})
    reach = next(c for c in robot.calls if c[0] == "goto" and c[3].get("path") == "swing" and not c[3].get("dry_run"))
    assert reach[3]["roll"] == 180
