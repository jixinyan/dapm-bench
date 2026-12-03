"""Scene dressing: where everyday objects may stand (pure placement logic; no simulator)."""

import numpy as np

from dapm_bench.tasks._dressing import NAMES, STABLE, choose_dressing, choose_models, free_spots, named_by


def test_spots_avoid_prohibited_areas_and_each_other():
    rng = np.random.default_rng(0)
    prohibited = [[-0.2, -0.2, 0.2, 0.1]]                # the task's working area
    radii = [0.05] * 5
    spots = free_spots(rng, radii, prohibited, xlim=(-0.5, 0.5), ylim=(-0.2, 0.3))
    assert len(spots) == 5
    for (x, y), r in zip(spots, radii):
        assert -0.5 + r <= x <= 0.5 - r and -0.2 + r <= y <= 0.3 - r
        assert not (-0.2 - r < x < 0.2 + r and -0.2 - r < y < 0.1 + r)
    for i in range(5):
        for j in range(i):
            assert np.hypot(*(np.subtract(spots[i], spots[j]))) >= radii[i] + radii[j]


def test_spots_stop_when_the_table_is_full():
    rng = np.random.default_rng(1)
    spots = free_spots(rng, [0.2] * 10, [], xlim=(-0.5, 0.5), ylim=(-0.2, 0.3))
    assert 1 <= len(spots) < 10


def test_models_skip_the_tasks_own_categories():
    rng = np.random.default_rng(2)
    picks = choose_models(rng, 6, exclude={"048_stapler", "047_mouse"})
    assert len(picks) == 6 and len({name for name, _ in picks}) == 6
    assert all(name in STABLE and mid in STABLE[name] for name, mid in picks)
    assert not {"048_stapler", "047_mouse"} & {name for name, _ in picks}


def test_every_dressing_model_has_the_names_it_goes_by():
    assert set(NAMES) == set(STABLE)
    assert all(NAMES[m] for m in STABLE)


def test_an_instruction_names_dressing_by_its_kind():
    assert named_by("Stand the bottle upright on the coaster.", "115_perfume")
    assert named_by("Stand the bottle upright on the coaster.", "109_hydrating-oil")
    assert named_by("Stand the bottle upright on the coaster.", "095_glue")
    assert named_by("Three boxes stand on the right of the table.", "038_milk-box")      # plural
    assert named_by("Catch the toy car and put it in the box.", "023_tissue-box")
    assert named_by("The wooden block is under one of the cups.", "004_fluted-block")


def test_an_instruction_does_not_name_other_dressing():
    assert not named_by("Stand the bottle upright on the coaster.", "048_stapler")
    assert not named_by("Stand the bottle upright on the coaster.", "078_phonestand")    # "stand", the verb
    assert not named_by("Put the thing that stands on the table into the pot.", "074_displaystand")
    assert not named_by("Put the marker into the pen cup.", "047_mouse")
    assert not named_by("Hang the mug on the rack's hook by its handle.", "119_mini-chalkboard")
    assert not named_by("Catch the toy car and put it in the boxer.", "038_milk-box")   # whole words only


def test_dressing_leaves_out_what_the_instruction_names_and_keeps_the_rest_as_drawn():
    plain = choose_models(np.random.default_rng(5), 8)
    assert choose_dressing(np.random.default_rng(5), 8, instruction="Put the marker into the cup.") == plain
    bottles = choose_dressing(np.random.default_rng(5), 8, instruction="Stand the bottle upright on the coaster.")
    assert bottles == [p for p in plain if p[0] not in ("115_perfume", "109_hydrating-oil", "095_glue")]
    assert len(bottles) < len(plain)          # seed 5 draws at least one bottle (else the test proves nothing)
