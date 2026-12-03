"""The common checks of every v1 task that has been built (a module in dapm_bench/tasks and a test solution in
tests/sim/solve/<task>.py): builds in both tiers, not solved at the start, solved after the test solution, and
seeds whose start hides the key information exist."""

import importlib
import importlib.util

import pytest

from dapm_bench.tasks import BENCH_V1, TIERS, get_task, is_built
from test_tasks import built_seeds

pytestmark = pytest.mark.sim

#: v1 tasks the first demo's tests (test_tasks.py) already cover with their teleports
OLD = {"mug_handle", "pen_into_cup", "pull_tray_retrieve", "turntable_pick"}
BUILT = [t for t in BENCH_V1 if t not in OLD and is_built(t) and importlib.util.find_spec(f"solve.{t}")]


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("task", BUILT)
def test_v1_builds_and_not_success_at_start(task, tier):
    for _, world in built_seeds(task, tier, want=2):
        assert world.instruction and world.env.bench_tier == tier
        assert world.env.check_success() is False


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("task", BUILT)
def test_v1_success_after_test_solution(task, tier):
    solve = importlib.import_module(f"solve.{task}")
    for _, world in built_seeds(task, tier, want=1):
        solve.solve(world)
        world.wait_until(world.status()["sim_time"] + getattr(solve, "SETTLE_S", 0.6))
        assert world.env.check_success() is True


@pytest.mark.parametrize("task", BUILT)
def test_v1_passive_check(task):
    from dapm_bench.validate.seeds import check_episode

    results = [check_episode(world) for _, world in built_seeds(task, "easy", want=4, tries=10)]
    if get_task(task).passive_check:
        # at least half the seeds hide the key information by construction; a solve module may lower it
        # (PASSIVE_MIN) when the seed search is known to reject more (it does: dev seeds all pass the check)
        need = getattr(importlib.import_module(f"solve.{task}"), "PASSIVE_MIN", 2)
        assert sum(ok for ok, _ in results) >= need, results
    else:
        assert all(r == (True, "n/a") for r in results)


@pytest.mark.parametrize("task", BUILT)
def test_v1_oracle_info_is_plain_json(task):
    import json

    for _, world in built_seeds(task, "easy", want=1):
        info = world.oracle()
        assert json.loads(json.dumps(info)) == info and len(info) > 1
