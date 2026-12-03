"""The common checks every DAPM-Bench task passes (spec §5.3 tables, plan's Tasks 6–8 conventions)."""

import pytest

from dapm_bench.tasks import BENCH_V0, TIERS, get_task
from helpers import opened
from teleports import NO_SETTLE, SOLVE

pytestmark = pytest.mark.sim

BUILT = [t for t in BENCH_V0 if t in SOLVE]


def built_seeds(task: str, tier: str, want: int, tries: int = 8):
    """Open seeds 0, 1, ... and yield each opened (paused) world until ``want`` have built. A seed whose
    scene fails RoboTwin's stability check is skipped, as seed validation rejects it (and RoboTwin's own
    evaluation skips such seeds); more than half failing is a defect of the task."""
    from robotwin.envs.utils.create_actor import UnStableError

    built, unstable = 0, []
    for seed in range(tries):
        try:
            with opened(task, seed, tier) as world:
                world.start("paused", 1.0)
                yield seed, world
        except UnStableError:
            unstable.append(seed)
            continue
        built += 1
        if built == want:
            break
    assert built == want and len(unstable) <= tries // 2, f"built {built}/{want}; unstable seeds {unstable}"


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("task", BUILT)
def test_builds_and_not_success_at_start(task, tier):
    for _, world in built_seeds(task, tier, want=2):
        assert world.instruction and world.env.bench_tier == tier
        assert world.env.check_success() is False
        images = world.observe(["head", "left_wrist"], robot_mask=False, depth=False)["images"]
        assert images["head"].shape == (480, 640, 3) and images["left_wrist"].shape == (480, 640, 3)


@pytest.mark.parametrize("task", BUILT)
def test_success_after_teleport(task):
    for _, world in built_seeds(task, "easy", want=1):
        SOLVE[task](world)
        if task not in NO_SETTLE:
            world.wait_until(0.6)
        assert world.env.check_success() is True


@pytest.mark.parametrize("task", BUILT)
def test_passive_check(task):
    from dapm_bench.validate.seeds import check_episode

    cls = get_task(task)
    results = [check_episode(world) for _, world in built_seeds(task, "easy", want=5, tries=10)]
    if cls.passive_check:
        assert any(ok for ok, _ in results), results
    else:
        assert all(r == (True, "n/a") for r in results)
