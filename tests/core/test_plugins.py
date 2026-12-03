import pytest

from dapm_bench.core.draft import Step
from dapm_bench.core.plugins import PLUGINS, make, plan_swaps
from dapm_bench.core.rng import Rng

SWAP_HARD = {"n": 4, "dur": 2.0, "gap": 0.6, "far": 0.06, "near": 0.028, "involve": 2}
FIXTURE_CFG = {
    ("items", "Pool"): {"type": "Pool", "pool": "drawer_items"},
    ("concealment", "ClosedPlace"): {"type": "ClosedPlace", "kind": "drawer", "size": 0.7,
                                     "cabinets": {"easy": 1, "hard": 2}},
    ("concealment", "InsideTall"): {"type": "InsideTall", "kind": "open_drawer", "others_stay": "drawer"},
    ("concealment", "Cover"): {"type": "Cover", "kind": "upturned_cup", "n": 3, "one_guess": True},
    ("change", "Swap"): {"type": "Swap", "t_lower": 40.0, "lower_s": 1.5, "t_shuffle": 45.0,
                         "swaps": {"easy": {"n": 2, "dur": 3.5, "gap": 1.5, "far": 0.09, "near": 0.035, "involve": 1},
                                   "hard": SWAP_HARD}},
    ("change", "PullTray"): {"type": "PullTray", "near_y": 0.04, "max_pull": 0.30},
    ("offsets", "GraspSlip"): {"type": "GraspSlip", "slip_deg": {"easy": [32.0, 40.0], "hard": [26.0, 31.0]}},
    ("decision", "Fetch"): {"type": "Fetch"},
    ("decision", "ChooseByProperty"): {"type": "ChooseByProperty", "property": "marking", "pool": "batteries",
                                       "n": {"easy": 3, "hard": 4}, "lookalike_pair": [0, 3]},
    ("decision", "PlacePrecisely"): {"type": "PlacePrecisely"},
    ("skill", "PickPlace"): {"type": "PickPlace"},
    ("skill", "Insert"): {"type": "Insert", "receptacle": "cup"},
    ("destination", "Plate"): {"type": "Plate"},
    ("destination", "Basket"): {"type": "Basket"},
    ("destination", "Box"): {"type": "Box"},
    ("destination", "Coaster"): {"type": "Coaster"},
    ("distractors", "NoDistractors"): {"type": "NoDistractors"},
    ("distractors", "OtherCategory"): {"type": "OtherCategory", "n": {"easy": 0, "hard": 2}},
}


def _base(draft_factory, z):
    """A draft as the area builds it before a plugin samples: an item, six places, the target role."""
    d = draft_factory(z=z, plugins={"concealment": {"type": "Cover", "n": 3}, "items": {"pool": "drawer_items"}},
                      layout={"n_places": 6, "target": "item"})
    make("items", FIXTURE_CFG[("items", "Pool")], "hard").sample(d, Rng("base/items"))
    return d


def test_every_registered_plugin_has_a_fixture():
    assert set(PLUGINS) == set(FIXTURE_CFG)


@pytest.mark.parametrize("key", sorted(FIXTURE_CFG))
def test_sample_puts_z_dependence_only_in_hidden(key, draft_factory):
    p = make(key[0], FIXTURE_CFG[key], "hard")
    a, b = _base(draft_factory, 0), _base(draft_factory, 1)
    p.sample(a, Rng("s"))
    p.sample(b, Rng("s"))
    assert a.public() == b.public()


@pytest.mark.parametrize("key", sorted(FIXTURE_CFG))
def test_steps_read_only_declared_facts(key, draft_factory):
    p = make(key[0], FIXTURE_CFG[key], "easy")
    d = _base(draft_factory, 1)
    p.sample(d, Rng("s"))
    facts = p.fake_facts(d, changed=False)
    assert set(facts) <= set(p.facts) | {"conds"}
    assert all(isinstance(s, Step) for s in p.steps({**_all_facts(d), **facts}, d))


def _all_facts(d):
    out = {}
    for key, cfg in FIXTURE_CFG.items():
        if key[0] in ("concealment", "change", "skill", "destination", "decision", "offsets"):
            p = make(key[0], cfg, "easy")
            p.sample(d, Rng("all"))
            out.update({k: v for k, v in p.fake_facts(d, False).items() if k not in out})
    return out


def test_plan_swaps_ends_at_final_and_moves_the_item():
    for s in range(50):
        for start in range(3):
            for final in (f for f in range(3) if f != start):
                sw = plan_swaps(Rng(str(s)), 4, 2, start, final, 45.0, 2.0, 0.6, 0.06, 0.028)
                at, moved = start, 0
                for x in sw:
                    if at in (x["a"], x["b"]):
                        moved, at = moved + 1, (x["b"] if at == x["a"] else x["a"])
                assert at == final and moved >= 2 and sw[0]["t0"] == 45.0 and len(sw) == 4
                assert all(abs(x["a"] - x["b"]) == 1 for x in sw)


def test_destination_strengths_and_terms(draft_factory):
    assert [PLUGINS[("destination", t)].strength for t in ("Plate", "Basket", "Box", "Coaster")] == \
        ["M0", "M1", "M1", "M1"]
    d = _base(draft_factory, 0)
    assert [str(t) for t in make("destination", {"type": "Coaster"}, "easy").goal_terms(d)] == \
        ["on(item, coaster)", "upright(item)"]
    assert PLUGINS[("skill", "Insert")].strength == "M2"


def test_cover_steps_splice_the_reveal_of_the_cover_over_the_item_now(draft_factory):
    p = make("concealment", FIXTURE_CFG[("concealment", "Cover")], "easy")
    d = _base(draft_factory, 2)
    p.sample(d, Rng("s"))
    facts = p.fake_facts(d, changed=False)
    reveal = facts["covers"][facts["cover_of_item"]]["reveal"]
    steps = p.steps(facts, d)
    assert [s.op for s in steps] == [r["op"] for r in reveal] == ["lift_cover", "set_aside"]
    assert [s.args for s in steps] == [r["args"] for r in reveal]


def test_swap_hides_where_the_item_ends(draft_factory):
    p = make("change", FIXTURE_CFG[("change", "Swap")], "hard")
    d = _base(draft_factory, 2)
    p.sample(d, Rng("s"))
    assert d.hidden["final_place"] == 2 and d.hidden["start_place"] != 2 and len(d.hidden["swaps"]) == 4
    assert d.dynamics["end"] == pytest.approx(45.0 + 4 * 2.0 + 3 * 0.6) and p.z_values() == [0, 1, 2]


def test_one_guess_adds_its_rule_and_term(draft_factory):
    p = make("concealment", FIXTURE_CFG[("concealment", "Cover")], "easy")
    d = _base(draft_factory, 0)
    p.sample(d, Rng("s"))
    assert "fails" in p.public(d)["rule"] and [str(t) for t in p.goal_terms(d)] == ["not_lifted(other_covers)"]


def test_choose_by_property_keeps_the_lookalike_pair_in_hard(draft_factory):
    for s in range(20):
        p = make("decision", FIXTURE_CFG[("decision", "ChooseByProperty")], "hard")
        d = _base(draft_factory, s % 2)
        p.sample(d, Rng(str(s)))
        ids = {d.roles[r]["id"] for r in d.roles if r == "target" or r.startswith("other_")}
        assert {0, 3} <= ids and d.roles["target"]["id"] in (0, 3) and len(ids) == 4
        assert d.hidden["slots"][s % 2] == "target"


def test_plan_swaps_on_six_places_carries_the_item_any_distance_with_neighbour_swaps():
    for s in range(30):
        for start, final in ((0, 5), (5, 0), (2, 3), (4, 1)):
            sw = plan_swaps(Rng(f"six{s}"), 5, 2, start, final, 45.0, 3.5, 1.5, 0.09, 0.035, ncups=6)
            at, moved = start, 0
            for x in sw:
                assert abs(x["a"] - x["b"]) == 1 and max(x["a"], x["b"]) < 6
                if at in (x["a"], x["b"]):
                    moved, at = moved + 1, (x["b"] if at == x["a"] else x["a"])
            assert at == final and moved >= 2 and len(sw) == 5


def test_six_cups_start_anywhere_but_the_final_place(draft_factory):
    cfg = {**FIXTURE_CFG[("change", "Swap")], "places": 6,
           "swaps": {"easy": {"n": 5, "dur": 3.5, "gap": 1.5, "far": 0.09, "near": 0.035, "involve": 2},
                     "hard": {"n": 7, "dur": 2.0, "gap": 0.6, "far": 0.06, "near": 0.028, "involve": 3}}}
    starts = set()
    for s in range(60):
        p = make("change", cfg, "easy")
        d = _base(draft_factory, 0)
        d.plugins["concealment"] = {"type": "Cover", "n": 6}
        p.sample(d, Rng(f"s{s}"))
        starts.add(d.hidden["start_place"])
    assert starts == {1, 2, 3, 4, 5} and p.z_values() == list(range(6))


def test_the_swap_places_must_match_the_number_of_covers(draft_factory):
    p = make("change", {**FIXTURE_CFG[("change", "Swap")], "places": 6}, "easy")
    d = _base(draft_factory, 0)
    d.plugins["concealment"] = {"type": "Cover", "n": 3}
    with pytest.raises(ValueError, match="places"):
        p.sample(d, Rng("s"))


def test_insert_narrows_its_receptacle_only_when_asked(draft_factory):
    plain = make("skill", {"type": "Insert", "receptacle": "pencup"}, "easy")
    narrow = make("skill", {"type": "Insert", "receptacle": "pencup", "receptacle_width": {"easy": 0.6, "hard": 0.5}},
                  "hard")
    d1, d2 = _base(draft_factory, 0), _base(draft_factory, 0)
    plain.sample(d1, Rng("s"))
    narrow.sample(d2, Rng("s"))
    assert "width_scale" not in d1.roles["receptacle"]          # the other variants' drafts stay as they were
    assert d2.roles["receptacle"]["width_scale"] == 0.5
    assert {k: v for k, v in d2.roles["receptacle"].items() if k != "width_scale"} == d1.roles["receptacle"]
