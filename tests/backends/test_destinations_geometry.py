"""Pure geometry of the destinations realizer (no SAPIEN): footprints of turned models, free spots, place points."""

import pytest

pytest.importorskip("numpy")


def _mod():
    from dapm_bench.backends.robotwin.realizers import destinations     # light: SAPIEN only inside build()

    return destinations


def test_upright_models_lay_model_x_along_world_y_and_a_quarter_turn_puts_it_along_x():
    m = _mod()
    raw = (1.92, 1.46, 1.2)                     # 110_basket model 0: x long, y up, z the short side
    assert m.footprint_half(raw, 0.12, turned=False) == pytest.approx((0.072, 0.1152))
    assert m.footprint_half(raw, 0.12, turned=True) == pytest.approx((0.1152, 0.072))


def test_place_points_lie_along_the_long_side_beside_the_handle():
    m = _mod()
    box = {"min": [-0.115, -0.272, 0.741], "max": [0.115, -0.128, 0.916], "center": [0.0, -0.2, 0.83]}
    left, right = m.beside_handle(box, toward_x=-0.3), m.beside_handle(box, toward_x=0.3)
    assert left[0] < -0.04 and right[0] > 0.04 and left[1] == right[1] == pytest.approx(-0.2)
    deep = {"min": [-0.072, -0.315, 0.741], "max": [0.072, -0.085, 0.916], "center": [0.0, -0.2, 0.83]}
    p = m.beside_handle(deep, toward_x=0.3, toward_y=-0.1)
    assert p[0] == pytest.approx(0.0) and p[1] > -0.2 + 0.04


def test_group_terms_go_to_the_realizers():
    from types import SimpleNamespace

    from dapm_bench.backends.robotwin import predicates
    from dapm_bench.core.draft import Term

    class R:
        def holds(self, term):
            return term.args == ("others", "drawer")

    task = SimpleNamespace(name="t", realizers=[R()], actor_or_none=lambda role: None)
    assert predicates.holds(task, Term("inside", ("others", "drawer"))) is True


def test_a_plate_between_two_cabinets_goes_in_front_of_both_pull_out_lanes():
    m = _mod()
    lanes = [[-0.22, -0.213, -0.04, 0.17], [0.04, -0.213, 0.22, 0.17]]       # two cabinets' pulled footprints
    x, y = m.choose_xy((0.092, 0.092), 0.0, lanes)
    assert y + 0.092 <= -0.213 + 0.03 + 1e-9                                 # clear of both lanes
    assert -0.30 <= y


def test_without_a_free_spot_the_least_overlapping_one_is_taken():
    m = _mod()
    wall = [[-1.0, -0.40, 0.0, 0.5], [0.0, -0.40, 1.0, 0.5]]                 # a 6 cm gap once shrunk by 3 cm
    x, y = m.choose_xy((0.05, 0.05), 0.15, wall)
    rect = lambda cx: (cx - 0.05, y - 0.05, cx + 0.05, y + 0.05)
    assert m._overlap(rect(x), wall) == pytest.approx(min(m._overlap(rect(c / 100), wall) for c in range(-20, 21)))


def test_a_free_spot_in_the_near_band_beats_a_cheaper_one_further_out():
    m = _mod()
    lane = [[-0.05, -0.213, 0.30, 0.17]]                     # only the left is free in the near band
    x, y = m.choose_xy((0.06, 0.06), 0.05, lane)
    assert y >= m.NEAR_BAND_Y0 and x <= -0.11 + 1e-9


#: hard T11 seed 2000 in the simulator: two cabinets' bodies and pulled-out lanes, as the destination saw them
HARD_CLAIMS = [[-0.3, -0.024, 0.045, 0.178], [-0.209, -0.216, -0.047, 0.159], [-0.045, -0.024, 0.3, 0.178],
               [0.047, -0.216, 0.209, 0.159]]


def test_a_destination_stays_where_both_arms_reach_its_place_point():
    m = _mod()
    x, y = m.choose_xy((0.092, 0.092), 0.0498, HARD_CLAIMS)    # no free spot: the least overlap within reach
    assert abs(x) <= m.X_REACH + 1e-9                           # was 0.25: the left arm carrying could not reach


def test_the_collision_footprint_of_a_plate_fits_in_front_of_two_lanes():
    m = _mod()
    x, y = m.choose_xy((0.077, 0.077), 0.0498, HARD_CLAIMS)    # 003_plate's collision box, 15.4 cm across
    assert m._overlap((x - 0.077, y - 0.077, x + 0.077, y + 0.077), HARD_CLAIMS) == 0.0
    assert x == pytest.approx(0.0498, abs=0.005)


def test_a_destination_never_reaches_into_a_drawer_lane_across():
    m = _mod()
    lane = [[0.049, -0.213, 0.211, 0.17]]            # a cabinet's footprint pulled out: no margin across (x)
    x, y = m.choose_xy((0.115, 0.072), -0.065, lane)  # a basket put on the cabinet's far side
    assert x + 0.115 <= 0.049 + 1e-9 or y + 0.072 <= -0.213 + 1e-9


def test_the_palm_fits_a_deep_drawer_only_near_its_centre_line():
    from dapm_bench.backends.robotwin.grasp import palm_clear

    inside = {"min": [-0.0985, 0.0, 0.80], "max": [0.0985, 0.197, 0.901]}     # full-size drawer: 19.7 cm, 10 cm walls
    low = {"min": [-0.025, 0.05, 0.80], "max": [0.025, 0.072, 0.822]}         # a battery lying across it
    assert palm_clear(low, inside)
    off = {"min": [-0.005, 0.05, 0.80], "max": [0.045, 0.072, 0.822]}         # 2 cm off the centre line
    assert not palm_clear(off, inside)
    shallow = {"min": [-0.069, 0.0, 0.80], "max": [0.069, 0.138, 0.8707]}     # 0.7 drawer: palm above its walls
    assert palm_clear({"min": [0.0, 0.05, 0.80], "max": [0.04, 0.07, 0.818]}, shallow)


def test_cup_rows_keep_the_demo_row_for_three_and_space_six_evenly():
    from dapm_bench.backends.robotwin.realizers import cups

    assert cups.row_x(3) == (-0.15, 0.0, 0.15)
    six = cups.row_x(6)
    assert len(six) == 6 and six[0] == pytest.approx(-six[-1]) and abs(six[-1]) <= 0.24
    gaps = [b - a for a, b in zip(six, six[1:])]
    assert min(gaps) >= 0.084 + 0.01                     # the widest cup rim (8.4 cm) and a centimetre between


def test_the_set_aside_spots_are_claimed_before_the_destination_is_placed():
    from dapm_bench.backends.robotwin.realizers import cups

    claims = cups.aside_claims()
    for arm, (x, y) in cups.ASIDE.items():
        assert any(r[0] < x - 0.04 and r[2] > x + 0.04 and r[1] < y - 0.04 and r[3] > y + 0.04 for r in claims)


def test_a_tray_scene_starts_with_its_object_standing_on_the_tray():
    from dapm_bench.backends.robotwin.realizers.tray import tray_start_codes

    tray = {"min": [-0.10, 0.12, 0.72], "max": [0.20, 0.33, 0.76], "center": [0.05, 0.225, 0.74]}
    can = lambda x, y: {"min": [x - 0.033, y - 0.033, 0.73], "max": [x + 0.033, y + 0.033, 0.85], "center": [x, y, 0.79]}
    assert tray_start_codes(can(0.05, 0.26), tray, [0.0, 0.0, 1.0]) == []
    # tray_coaster easy 2000: the can rolled off the tray's far rim while the scene settled, lying at y = 0.35
    assert tray_start_codes(can(-0.046, 0.35), tray, [0.0, 1.0, 0.0]) == ["object_off_tray", "object_lying"]
    assert tray_start_codes(can(0.05, 0.26), tray, [0.0, 0.5, 0.866]) == ["object_lying"]          # 30 deg


def test_a_hand_holds_a_marker_anywhere_along_it():
    from dapm_bench.backends.robotwin.realizers.insert import distance_to_marker

    centre, axis = [0.15, -0.02, 0.83], [0.0, 0.0, 1.0]
    assert distance_to_marker([0.15, -0.02, 0.897], centre, axis, 0.192) == pytest.approx(0.0)   # near its top end
    assert distance_to_marker([0.15, 0.03, 0.83], centre, axis, 0.192) == pytest.approx(0.05)
    assert distance_to_marker([0.15, -0.02, 0.976], centre, axis, 0.192) == pytest.approx(0.05)  # past the end
