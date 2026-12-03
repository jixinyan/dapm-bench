"""Replay a sim test's "goal made true" case and print each goal term and the target's pose (a debugging aid).

    $ROBOTWIN_PY scripts/r1/probe_goal.py TASK TIER STRATUM_INDEX
"""
import sys

sys.path.insert(0, "tests/sim")
sys.path.insert(0, ".")

import test_templates as T  # noqa: E402

from dapm_bench.backends.robotwin import predicates  # noqa: E402
from dapm_bench.sim.world import RealtimeTwin, prepare  # noqa: E402

task, tier, index = sys.argv[1], sys.argv[2], int(sys.argv[3])
prepare()
w = RealtimeTwin()
seed, v = T._build(w, task, tier, index)
env = w.env
role = env.draft.layout["target"]
print("SEED", seed, v.ok, v.code)
print("DEST", env.facts()["destination"])
print("BEFORE", env.box(env.actor(role)))
T._after_change(w)
T._onto_destination(env, role)
print("TELEPORTED", env.box(env.actor(role)))
T._settle(w)
print("SETTLED", env.box(env.actor(role)))
for term in env.area.goal(env.draft).terms:
    print("TERM", term, predicates.holds(env, term))
print("SUCCESS", env.check_success())
w.close()
