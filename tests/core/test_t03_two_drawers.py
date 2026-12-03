"""T03's in-drawer variants after demo v0.2 (in_drawer_pick, tag demo-bench-v0.2): two cabinets, one per side,
their middle drawers pulled out alike; three batteries per drawer, the described one across the middle of one
drawer, the other drawer without its kind. Nothing at the start says which drawer holds it (rule 2026-11-24)."""

from collections import Counter

from dapm_bench.core.registry import area_task
from dapm_bench.core.strata import allocate, seed_for

TASKS = ("T03_choose_by_marking.in_drawer_plate", "T03_choose_by_marking.in_drawer_basket")
LOOKALIKE = {0: 3, 3: 0}


def drafts(task, tier, n=40):
    a = area_task(task)
    strata = a.strata(tier)
    picks = allocate(strata, n, key=f"{task}/{tier}/test")
    return a, [a.draft(tier, seed_for(strata.index(s), k)) for k, s in enumerate(picks)]


def test_two_middle_drawers_stand_open_alike():
    for task in TASKS:
        a = area_task(task)
        d = a.draft("easy", 0)
        assert a.plugins("easy", d.stratum.variant)["concealment"].place_states(d) == ["closed", "open", "closed"] * 2


def test_the_target_drawer_is_on_either_side():
    for task in TASKS:
        for tier in ("easy", "hard"):
            _, ds = drafts(task, tier)
            sides = Counter(d.layout["cabinet_sides"][d.hidden["target_place"]] for d in ds)
            assert sides[-1.0] == sides[1.0] == len(ds) // 2
            assert all(d.layout["cabinet_sides"][d.hidden["target_place"]] == (-1.0 if d.stratum.side == "left" else 1.0)
                       for d in ds)


def test_each_drawer_holds_three_and_the_other_one_never_the_targets_kind():
    for task in TASKS:
        for tier in ("easy", "hard"):
            _, ds = drafts(task, tier)
            for d in ds:
                mine, theirs = d.hidden["place_slots"]
                assert len(mine) == len(theirs) == 3 and mine[0] == "target"
                kinds = {r: d.roles[r]["id"] for r in d.roles if r == "target" or r.startswith("other_")}
                assert kinds["target"] not in [kinds[r] for r in mine[1:] + theirs]
                rival = kinds[theirs[0]]
                if tier == "hard":
                    assert kinds["target"] in LOOKALIKE and rival == LOOKALIKE[kinds["target"]]
                else:
                    assert rival != LOOKALIKE.get(kinds["target"])


def test_the_instruction_says_out_of_the_drawers_and_to_leave_the_others():
    for task in TASKS:
        d = area_task(task).draft("hard", 0)
        assert "out of the drawers" in d.instruction or d.stratum.form == "referring"
        assert "leave the other batteries in their drawers" in d.instruction
