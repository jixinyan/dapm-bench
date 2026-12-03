import sys

import pytest

from dapm_bench.tasks import AREAS, BENCH_V0, BENCH_V1, TIERS, V1, bench_tasks, is_built, registered_names
from dapm_bench.tasks.base import MAX_VISIBLE_PX, BenchTask


def test_bench_v0_names():
    assert TIERS == ("easy", "hard")
    assert len(BENCH_V0) == 8 and set(BENCH_V0) <= set(registered_names())


def test_demo_tasks_cover_the_five_areas():
    assert len(AREAS) == 5 and len(BENCH_V1) >= 30 and set(V1.values()) == set(AREAS)
    assert all(sum(a == area for a in V1.values()) >= 3 for area in AREAS)


def test_bench_v1_expands_to_the_tasks_built_so_far():
    built = bench_tasks(["bench_v1"])
    assert built and all(is_built(t) for t in built) and set(built) <= set(BENCH_V1)
    assert bench_tasks(["bench_v0", "x"]) == list(BENCH_V0) + ["x"]


def test_registry_import_is_light():
    assert "sapien" not in sys.modules and "robotwin" not in sys.modules


class Search(BenchTask):
    name = "search"


class Dynamic(BenchTask):
    name = "dynamic"
    passive_check = False


def test_passive_ok_rejects_visible_pixels():
    ok, why = Search().passive_ok({"head": MAX_VISIBLE_PX, "left_wrist": 0}, {})
    assert not ok and why == f"passive:head={MAX_VISIBLE_PX}"


def test_passive_ok_rejects_visible_point():
    ok, why = Search().passive_ok({"head": 0}, {"right_wrist": [False, True]})
    assert not ok and why == "point:right_wrist"


def test_passive_ok_accepts_hidden():
    assert Search().passive_ok({"head": MAX_VISIBLE_PX - 1}, {"head": [False]}) == (True, "ok")


def test_passive_check_not_applicable():
    assert Dynamic().passive_ok({"head": 10_000}, {"head": [True]}) == (True, "n/a")


def test_time_limit_per_tier_default():
    assert Search.time_limit_s == {"easy": 600.0, "hard": 600.0}


def test_trace_hooks_default_to_nothing_and_changes_are_drained():
    t = Search()
    assert t.stages() == {} and t.key_positions() == {} and t.hider_states() == {}
    t.note_change("pulled", by="left")
    assert t.take_changes() == [{"kind": "pulled", "by": "left"}] and t.take_changes() == []


def test_the_task_base_declares_an_empty_goal_for_each_task_to_fill():
    assert BenchTask.goal == "" and Search.goal == ""


def _tasks_without_goal(*, source_only: bool = False) -> dict[str, str]:
    """Built V1 tasks whose class declares no non-empty ``goal``, with what was found. The class is imported where
    RoboTwin is, else (or with ``source_only``) its module's source is read with ``ast``: the class whose
    ``name =`` is the task."""
    from dapm_bench.validate.feasible import declared, declared_in_source

    out = {}
    for task in (t for t in V1 if is_built(t)):
        try:
            goal = declared_in_source(task, "goal") if source_only else declared(task, "goal")
        except Exception as exc:  # noqa: BLE001 - a module a builder is half-way through: reported, not a crash
            out[task] = f"unreadable: {type(exc).__name__}: {exc}"
            continue
        if not (isinstance(goal, str) and goal.strip()):
            out[task] = repr(goal)
    return out


#: read at collection from the sources only: collecting must not import SAPIEN (test_registry_import_is_light)
_NO_GOAL = _tasks_without_goal(source_only=True)


# the builders are adding goal to their modules now; the xfail goes once they all have it
@pytest.mark.xfail(bool(_NO_GOAL), strict=False,
                   reason=f"builders still adding goal; no goal yet: {', '.join(_NO_GOAL) or 'none'}")
def test_every_built_v1_task_class_declares_a_non_empty_goal():
    """Design §20: each task declares its success predicate (``goal``), which its ``check_success`` implements."""
    missing = _tasks_without_goal()
    assert not missing, f"built V1 tasks without a non-empty goal: {missing}"
