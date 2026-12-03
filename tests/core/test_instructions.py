import pytest

from dapm_bench.core.assets import LEXICON
from dapm_bench.core.instructions import render

PH = {"object": "stapler", "where": "in one of the drawers", "dest": "on the plate"}


def _one_sentence(text):
    return text.count(".") == 1 and text.endswith(".") and "\n" not in text and text[0].isupper()


def test_forms_render_one_sentence():
    direct = render("direct", "fetch", {}, PH)
    indirect = render("indirect", "fetch", {}, PH)
    assert _one_sentence(direct) and _one_sentence(indirect)
    assert LEXICON["stapler"] in indirect and "stapler" not in indirect and "stapler" in direct


def test_a_rule_joins_the_same_sentence():
    text = render("direct", "fetch", {}, {**PH, "rule": "lifting a cup that does not hide it fails"})
    assert _one_sentence(text) and "; lifting a cup" in text


def test_choose_and_place_precisely_and_referring():
    assert _one_sentence(render("direct", "choose", {}, {"object": "blue battery", "where": "in the open drawer",
                                                         "dest": "on the plate"}))
    assert _one_sentence(render("direct", "place_precisely", {}, {"object": "marker",
                                                                  "dest": "into the cup so that it stands in it"}))
    assert "the can on the tray" in render("referring", "fetch", {}, {**PH, "referring": "the can on the tray"})


def test_missing_phrases_raise():
    with pytest.raises(KeyError):
        render("direct", "fetch", {}, {"object": "stapler"})
    with pytest.raises(KeyError):
        render("referring", "fetch", {}, PH)
    with pytest.raises(ValueError):
        render("direct", "fetch", {}, {**PH, "where": "in a drawer. Hint"})
