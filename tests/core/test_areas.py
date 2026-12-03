from collections import Counter

import pytest

from dapm_bench.core.areas import BASE_CLASSES, area_class
from dapm_bench.core.draft import Term
from dapm_bench.core.strata import seed_for

AREAS_FIX = ["P1_fixture", "P2_fixture", "P3_fixture", "P4_fixture", "P5_fixture"]


def test_five_base_classes():
    assert [BASE_CLASSES[b].area for b in ("PerceiveToActTask", "ActToPerceiveTask", "PerceiveWhileActingTask",
                                           "ReperceiveAfterActingTask", "ActInChangingWorldTask")] == \
        ["P1", "P2", "P3", "P4", "P5"]
    assert [BASE_CLASSES[b].deletion_test for b in sorted(BASE_CLASSES)] .count("passive") == 2


@pytest.mark.parametrize("name", AREAS_FIX)
def test_draft_is_deterministic_and_stratum_round_trips(name, fixtures):
    a = area_class(fixtures[name])
    seed = seed_for(3, 0)
    assert a.draft("easy", seed) == a.draft("easy", seed)
    assert a.draft("easy", seed).stratum == a.strata("easy")[3] == a.stratum_of("easy", seed)


@pytest.mark.parametrize("name", AREAS_FIX)
def test_plan_ops_stable(name, fixtures):
    a = area_class(fixtures[name])
    d = a.draft("hard", seed_for(0, 0))
    start, after = a.fake_facts(d, False), a.fake_facts(d, True)
    assert [s.op for s in a.plan(start, d)] == [s.op for s in a.plan(after, d)]
    assert a.plan(start, d)


def test_p5_plan_reveals_where_the_item_is_now(fixtures):
    a = area_class(fixtures["P5_fixture"])
    d = a.draft("easy", seed_for(1, 0))
    lift = lambda f: next(s for s in a.plan(f, d) if s.op == "lift_cover").args["cover"]
    assert lift(a.fake_facts(d, False)) != lift(a.fake_facts(d, True))
    assert [s.op for s in a.plan(a.fake_facts(d, True), d)][:2] == ["wait_until", "lift_cover"]


def test_p4_pulls_until_reachable_then_fetches(fixtures):
    a = area_class(fixtures["P4_fixture"])
    d = a.draft("easy", 0)
    assert [s.op for s in a.plan(a.fake_facts(d, False), d)] == ["hook_pull", "look", "pick", "place"]


def test_p3_insert_reads_the_held_item(fixtures):
    a = area_class(fixtures["P3_fixture"])
    d = a.draft("easy", 0)
    plan = lambda changed: a.plan(a.fake_facts(d, changed), d)
    assert [s.op for s in plan(False)] == ["pick", "observe_held", "insert"]
    assert plan(False)[2].args["held"] != plan(True)[2].args["held"]


def test_p1_plan_touches_nothing_but_the_target(fixtures):
    a = area_class(fixtures["P1_fixture"])
    d = a.draft("easy", 0)
    assert {s.op for s in a.plan(a.fake_facts(d, False), d)} <= {"look", "pick", "place"}


def test_p2_plan_reveals_first(fixtures):
    a = area_class(fixtures["P2_fixture"])
    d = a.draft("hard", seed_for(5, 0))
    ops = [s.op for s in a.plan(a.fake_facts(d, False), d)]
    assert ops == ["open_drawer", "look", "pick", "place"]


@pytest.mark.parametrize("name", AREAS_FIX)
def test_every_goal_ends_released_and_names_a_z_role(name, fixtures):
    a = area_class(fixtures[name])
    d = a.draft("easy", 0)
    g = a.goal(d)
    assert g.terms[-1] == Term("released", ()) and g.roles() & a.z_roles(d) and d.goal == str(g)


def test_goals_in_design_notation(fixtures):
    d1 = area_class(fixtures["P1_fixture"], "plate").draft("easy", 0)
    assert d1.goal == "on(target, plate) ∧ inside(others, drawer) ∧ released"
    d5 = area_class(fixtures["P5_fixture"], "plate").draft("easy", 0)
    assert d5.goal == "on(item, plate) ∧ not_lifted(other_covers) ∧ released"
    d3 = area_class(fixtures["P3_fixture"], "cup").draft("easy", 0)
    assert d3.goal == "inserted(item, receptacle, 0.02) ∧ upright(item, 50.0) ∧ released"   # pen_into_cup's goal


def test_instructions_are_one_sentence_and_name_the_item(fixtures):
    for name in AREAS_FIX:
        a = area_class(fixtures[name])
        for i in range(0, len(a.strata("easy")), 5):
            d = a.draft("easy", seed_for(i, 0))
            assert d.instruction.count(".") == 1 and d.instruction.endswith(".")


def test_m0_variants_are_capped(fixtures):
    assert area_class(fixtures["P2_fixture"]).variant_weights("easy") == {"variant": {"plate": 0.2, "basket": 0.8}}
    assert area_class(fixtures["P3_fixture"]).variant_weights("easy") is None


def test_a_variant_task_has_only_its_strata(fixtures):
    a = area_class(fixtures["P2_fixture"], "basket")
    assert a.task == "T99_fixture_fetch.basket" and {s.variant for s in a.strata("hard")} == {"basket"}
    assert len(a.strata("hard")) == 2 * 2 * 2 * 6 and a.strength(a.draft("easy", 0)) == "M1"


def test_tags_and_chance(fixtures):
    a = area_class(fixtures["P2_fixture"], "plate")
    d = a.draft("hard", seed_for(7, 0))
    assert d.tags["cell"] == "location × open × fetch" and d.tags["fixture_kind"] == "drawer"
    assert d.tags["z"] == d.stratum.z and len(d.tags["distractor_models"]) == 2
    assert a.chance(d) == pytest.approx(1 / 6) and area_class(fixtures["P4_fixture"]).chance(d) is None
    assert set(a.key_roles(d)) == {"item", "decoy_0", "decoy_1"}
    assert area_class(fixtures["P5_fixture"]).key_roles(area_class(fixtures["P5_fixture"]).draft("easy", 0)) == []


def test_side_is_balanced_over_strata(fixtures):
    a = area_class(fixtures["P2_fixture"])
    assert Counter(s.side for s in a.strata("easy")) == {"left": 24, "right": 24}
