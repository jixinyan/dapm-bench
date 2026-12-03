from dapm_bench.core.factors import AREA_KEY, BASES, Cell, check_cell, check_composition


def test_area_keys_match_the_task_registry():
    from dapm_bench.tasks import AREAS as KEYS
    assert tuple(AREA_KEY[a] for a in ("P1", "P2", "P3", "P4", "P5")) == KEYS
    assert BASES["ActToPerceiveTask"] == "P2" and len(BASES) == 5


def test_every_catalog_cell_is_compatible():
    from dapm_bench.tasks.catalog import CATALOG
    inv = {v: k for k, v in AREA_KEY.items()}
    for info in CATALOG.values():
        assert check_cell(inv[info.area], Cell(info.unknown, info.means, info.decision)) == [], info


def test_incompatible_cells_are_named():
    assert check_cell("P2", Cell("location", "look_around", "fetch")) == ["incompatible_cell:area_means"]
    assert "incompatible_cell:unknown_decision" in check_cell("P2", Cell("quantity", "open", "fetch"))
    assert "incompatible_cell:area_unknown" in check_cell("P5", Cell("outcome", "track", "verify_then_act"))
    assert check_composition(Cell("current_position", "look_around", "place_precisely"), ("insert",), "M1", {}) \
        == ["incompatible_cell:decision_strength"]
    assert check_composition(Cell("location", "open", "fetch"), ("pick_place",), "M1",
                             {"concealment": "Cover"}) == ["incompatible_cell:means_plugin"]
    assert check_composition(Cell("location", "open", "fetch"), ("pick_place",), "M1",
                             {"concealment": "ClosedPlace"}) == []
