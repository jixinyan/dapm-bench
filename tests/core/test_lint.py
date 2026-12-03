from dapm_bench.core.lint import lint
from dapm_bench.core.plugins import PLUGINS
from dapm_bench.core.plugins.destination import Plate
from dapm_bench.core.template import load_template
import pytest

AREAS_FIX = ["P1_fixture", "P2_fixture", "P3_fixture", "P4_fixture", "P5_fixture"]


#: P1's only concealment so far is T03's old one: the drawer holding the items starts open, the others closed
EXPECTED = {"P1_fixture": ["start_state_singles_out_place"]}


@pytest.mark.parametrize("name", AREAS_FIX)
def test_v0_lint_passes_fixtures(name, fixtures):
    assert lint(fixtures[name]) == EXPECTED.get(name, [])


class LeakyPlate(Plate):
    """Writes Z into a public field and says it: what V0 must catch."""

    def sample(self, d, rng):
        super().sample(d, rng)
        d.layout["leak"] = d.stratum.z

    def public(self, d):
        return {"dest": f"on plate number {d.layout['leak']}"}


def test_lint_catches_a_leaky_instruction(fixtures, monkeypatch):
    monkeypatch.setitem(PLUGINS, ("destination", "Plate"), LeakyPlate)
    assert "instr_leak" in lint(fixtures["P2_fixture"])


def test_lint_rejects_a_change_before_30_s(fixtures, tmp_path):
    text = fixtures["P5_fixture"].path.read_text().replace("t_shuffle: 45.0", "t_shuffle: 20.0")
    (tmp_path / "early.yaml").write_text(text)
    assert "change_too_early" in lint(load_template(tmp_path / "early.yaml"))


def test_lint_names_an_unknown_plugin(fixtures, tmp_path):
    text = fixtures["P2_fixture"].path.read_text().replace("type: Fetch", "type: Fetchh")
    (tmp_path / "t.yaml").write_text(text)
    assert "unknown_plugin:decision:Fetchh" in lint(load_template(tmp_path / "t.yaml"))


def test_lint_flags_a_tall_container_in_front_of_drawers_that_must_be_pulled(fixtures, tmp_path):
    # T11 drawer_basket, 0.1.1: every seed with the item in a bottom drawer failed V7 — the arm pulling it reaches
    # across from the far side with its forearm below a 17.6 cm basket's rim (the destination may not move with Z)
    text = fixtures["P2_fixture"].path.read_text()
    assert "ClosedPlace" in text
    (tmp_path / "t.yaml").write_text(text.replace("type: Box,", "type: Basket,"))
    assert "tall_destination_blocks_drawers" in lint(load_template(tmp_path / "t.yaml"))


def test_lint_rejects_a_start_that_singles_out_one_place(fixtures, monkeypatch):
    # user ruling 2026-11-24: no concealment may start with one candidate place in a state of its own (one drawer
    # open among closed ones, one lid ajar): the head camera then sees where the item is
    from dapm_bench.core.plugins.concealment import ClosedPlace

    assert "start_state_singles_out_place" in lint(fixtures["P1_fixture"])       # one open drawer, two closed
    assert "start_state_singles_out_place" not in lint(fixtures["P2_fixture"])   # every drawer closed
    assert "start_state_singles_out_place" not in lint(fixtures["P5_fixture"])   # every cup down
    monkeypatch.setattr(ClosedPlace, "place_states", lambda self, d: ["closed", "ajar"] + ["closed"] * 4)
    assert "start_state_singles_out_place" in lint(fixtures["P2_fixture"])
    # two drawers open alike among closed ones (demo v0.2 in_drawer_pick): no place stands out
    monkeypatch.setattr(ClosedPlace, "place_states", lambda self, d: ["closed", "open", "closed"] * 2)
    assert "start_state_singles_out_place" not in lint(fixtures["P2_fixture"])


def test_lint_asks_a_concealment_to_declare_how_its_places_start(fixtures, monkeypatch):
    from dapm_bench.core.plugins.concealment import Cover

    monkeypatch.setattr(Cover, "place_states", lambda self, d: None)
    assert "start_state_undeclared" in lint(fixtures["P5_fixture"])


def test_lint_flags_a_goal_condition_the_instruction_leaves_out(fixtures, monkeypatch):
    # rule 2026-11-24: the instruction states every condition success checks beyond finishing the placement
    from dapm_bench.core.plugins.concealment import Cover, InsideTall

    assert not [c for c in lint(fixtures["P5_fixture"]) if c.startswith("goal_unstated")]   # "lifting a cup ... fails"
    assert not [c for c in lint(fixtures["P1_fixture"]) if c.startswith("goal_unstated")]   # "leave the other ..."
    monkeypatch.setattr(Cover, "public", lambda self, d: {"where": "under one of the cups"})
    assert "goal_unstated:not_lifted" in lint(fixtures["P5_fixture"])
    monkeypatch.setattr(InsideTall, "public", lambda self, d: {"where": "in the open drawer"})
    assert "goal_unstated:inside(others)" in lint(fixtures["P1_fixture"])


def test_lint_flags_a_distractor_the_description_also_fits(fixtures, monkeypatch):
    # rule 2026-11-24: the description is true of exactly one thing that can appear
    from dapm_bench.core.plugins.distractors import OtherCategory

    assert not [c for c in lint(fixtures["P2_fixture"]) if c.startswith("distractor_named")]
    sample = OtherCategory.sample

    def same_noun(self, d, rng):
        sample(self, d, rng)
        for r in [r for r in d.roles if r.startswith("decoy_")]:
            d.roles[r] = {**d.roles[r], "noun": d.roles["item"]["noun"]}
    monkeypatch.setattr(OtherCategory, "sample", same_noun)
    assert any(c.startswith("distractor_named") for c in lint(fixtures["P2_fixture"]))
