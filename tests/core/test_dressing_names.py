"""Dressing leaves out every model the instruction could name (rule 2026-11-24: one success per instruction): a
glue bottle beside "the glue stick", a tissue box when the item goes "into the box"."""

import numpy as np

from dapm_bench.core.assets import CONTEXT_DRESSING, DRESSING_NAMES, choose_dressing, named_by


def test_every_dressing_model_says_what_it_may_be_called():
    assert {m for ms in CONTEXT_DRESSING.values() for m in ms} <= set(DRESSING_NAMES)


def test_named_by_matches_whole_words_singular_or_plural():
    assert named_by("Put the glue stick that is in one of the drawers onto the plate.", "095_glue")
    assert named_by("Put the battery into the box.", "023_tissue-box")
    assert named_by("Stack the boxes.", "038_milk-box")
    assert named_by("Put the wooden block that is under one of the cups into the box.", "004_fluted-block")
    assert not named_by("Put the battery into the toolbox.", "023_tissue-box")
    assert not named_by("Put the marker into the pen cup so that it stands in it.", "074_displaystand")


def test_dressing_drops_named_models_after_the_draw():
    stable = {m: (0, 1) for m in CONTEXT_DRESSING["desk"]}
    names = list(CONTEXT_DRESSING["desk"])
    plain = choose_dressing(np.random.default_rng(5), names, (4, 4), stable, "")
    rng = np.random.default_rng(5)
    named = choose_dressing(rng, names, (4, 4), stable, "Put the glue stick onto the plate.")
    assert named == [m for m in plain if m[0] != "095_glue"]
    rng_plain = np.random.default_rng(5)
    choose_dressing(rng_plain, names, (4, 4), stable, "")
    assert rng.random() == rng_plain.random()           # the draws after it (spots, turns) are unchanged
