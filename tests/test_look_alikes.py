"""Look-alike sets: an instruction that describes one member must be true of that member only."""

from dapm_bench.tasks._detail import RED_CANS


def test_every_red_can_is_a_possible_target_with_its_own_description():
    # can 1 ("Can Beer" in white script on red, gold frame) reads as a Coca-Cola logo at a glance, so a distractor
    # that is only a look-alike made "the red can with the white Coca-Cola logo" fit two cans
    assert RED_CANS.extra_ids == ()
    assert set(RED_CANS.ids) == {3, 6}


def test_red_can_descriptions_name_what_only_that_can_shows():
    d = RED_CANS.descriptions
    assert "Coca-Cola" in d[3] and "grapes" in d[6]
    # every can in the set is red: "red" tells none apart
    assert all("red" not in text for text in d.values())
