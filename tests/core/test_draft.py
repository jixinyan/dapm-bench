from dataclasses import replace

from dapm_bench.core.assets import CONTEXT_DRESSING, DESTINATIONS, LEXICON, POOLS, pool
from dapm_bench.core.draft import Draft, Goal, Step, Term


def test_public_view_hides_z_and_sha_ignores_text(draft_factory):
    d = draft_factory(z=2, hidden={"place": 2})
    assert "hidden" not in d.public() and d.public()["stratum"]["z"] is None
    assert d.sha() == replace(d, instruction="x").sha() and d.sha() != replace(d, hidden={"place": 1}).sha()


def test_draft_json_round_trip(draft_factory):
    d = draft_factory(z=1, hidden={"place": 1}, u={"a": 0.25}, roles={"item": {"model": "048_stapler", "id": 2}})
    assert Draft.from_json(d.to_json()) == d


def test_goal_renders_in_design_notation():
    g = Goal((Term("on", ("item", "plate")), Term("released", ())))
    assert str(g) == "on(item, plate) ∧ released" and g.roles() == {"item", "plate"}
    assert Step("pick", {"object": 1}, "critical").as_dict() == {"op": "pick", "args": {"object": 1},
                                                                 "phase": "critical"}


def test_pools_are_scaled_and_named():
    assert set(POOLS) >= {"drawer_items", "batteries", "small_items", "tray_objects", "markers"}
    for name in POOLS:
        for spec in pool(name):
            assert spec.scale is not None and spec.noun
            if name != "batteries":
                assert spec.noun in LEXICON and spec.noun not in LEXICON[spec.noun]


def test_context_dressing_and_destinations():
    from dapm_bench.tasks._dressing import STABLE
    assert set(CONTEXT_DRESSING) == {"desk", "kitchen_counter", "shelf", "workbench"}
    assert all(set(models) <= set(STABLE) and len(models) >= 4 for models in CONTEXT_DRESSING.values())
    assert set(DESTINATIONS) == {"Plate", "Basket", "Box", "Coaster"}
