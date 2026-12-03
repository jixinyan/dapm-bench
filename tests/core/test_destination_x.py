"""A destination's ``x`` option: where along the front strip's x range it stands (0: by the middle, 1: the far end,
away from the stratum's side), as a range its draw is mapped into. In a one-cabinet drawer scene a box near the
middle lies under the far arm's path to the bottom drawer's handle (T11 drawer_box easy, left bottom drawer: 0 of 4
seeds with the box at x 0.05-0.06 solved, 2 of 2 at x 0.10-0.12)."""

from types import SimpleNamespace

import dataclasses

from dapm_bench.core import registry
from dapm_bench.core.lint import lint
from dapm_bench.core.plugins import make
from dapm_bench.core.registry import area_task
from dapm_bench.core.rng import Rng


def _sample(cfg, tier="easy", key="k"):
    d = SimpleNamespace(roles={}, u={})
    make("destination", cfg, tier).sample(d, Rng(key))
    return d.u


def test_default_range_keeps_the_raw_draw():
    r = Rng("k")
    first, second = r.random(), r.random()
    assert _sample({"type": "Box"}) == {"dest.x": first, "dest.id": second}


def test_a_range_maps_the_draw_and_leaves_the_stream_alone():
    raw = _sample({"type": "Box"})
    u = _sample({"type": "Box", "x": [0.9, 1.0]})
    assert u["dest.x"] == 0.9 + 0.1 * raw["dest.x"]
    assert u["dest.id"] == raw["dest.id"]


def test_a_tier_mapping_picks_its_tiers_range():
    cfg = {"type": "Box", "x": {"easy": [0.9, 1.0], "hard": [0.0, 1.0]}}
    raw = _sample({"type": "Box"}, "hard")
    assert _sample(cfg, "hard") == raw
    assert 0.9 <= _sample(cfg, "easy")["dest.x"] < 1.0


def test_t11_box_stands_at_the_far_end_in_one_cabinet_scenes():
    a = area_task("T11_fetch_from_closed.drawer_box_far")
    for seed in range(40):
        assert a.draft("easy", seed).u["dest.x"] >= 0.9


def _t11_with(dest: dict):
    t = registry.templates()["T11_fetch_from_closed"]
    return dataclasses.replace(t, variants={"drawer_plate": {}, "v": {"destination": dest}})


def test_lint_flags_a_box_by_the_middle_in_a_one_cabinet_drawer_scene():
    assert "tall_destination_blocks_drawers" in lint(_t11_with({"type": "Box"}))
    assert "tall_destination_blocks_drawers" not in lint(
        _t11_with({"type": "Box", "x": {"easy": [0.9, 1.0], "hard": [0.0, 1.0]}}))
