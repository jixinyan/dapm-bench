import pytest

from dapm_bench.core.template import load_template, plugins_for, split_task, structural_lint, tier_value


def test_loads_fixture_and_names_tasks(fixture_dir):
    t = load_template(fixture_dir / "P2_fixture.yaml")
    assert t.area == "P2" and t.task_name == "T99_fixture_fetch" and t.key == "T99@0.0.1"
    assert t.variant_names == ("plate", "basket") and t.forms == ("direct", "indirect")
    assert split_task("T11_fetch_from_closed.drawer_basket") == ("T11_fetch_from_closed", "drawer_basket")
    assert split_task("T11_fetch_from_closed") == ("T11_fetch_from_closed", None)


def test_variant_overrides_merge_one_level(fixture_dir):
    t = load_template(fixture_dir / "P2_fixture.yaml")
    assert plugins_for(t, "basket")["destination"] == {"type": "Box", "x": {"easy": [0.9, 1.0], "hard": [0.0, 1.0]}}
    assert plugins_for(t, "plate")["concealment"]["size"] == 0.7
    assert tier_value({"easy": 1, "hard": 2}, "hard") == 2 and tier_value(0.7, "hard") == 0.7
    with pytest.raises(KeyError):
        plugins_for(t, "nope")


def test_a_variant_keeps_the_other_keys_of_a_plugin_it_overrides(fixture_dir, tmp_path):
    text = (fixture_dir / "P2_fixture.yaml").read_text().replace(
        "basket: {destination: {type: Box, x: {easy: [0.9, 1.0], hard: [0.0, 1.0]}}}", "basket: {concealment: {size: 0.9}}")
    (tmp_path / "t.yaml").write_text(text)
    c = plugins_for(load_template(tmp_path / "t.yaml"), "basket")["concealment"]
    assert c == {"type": "ClosedPlace", "kind": "drawer", "size": 0.9, "cabinets": {"easy": 1, "hard": 2}}


def test_structural_lint_codes(fixture_dir, tmp_path):
    bad = (fixture_dir / "P2_fixture.yaml").read_text().replace("means: open", "means: look_around")
    (tmp_path / "bad.yaml").write_text(bad)
    assert "incompatible_cell:area_means" in structural_lint(load_template(tmp_path / "bad.yaml"),
                                                              strength_of=lambda p: "M1")
    assert structural_lint(load_template(fixture_dir / "P2_fixture.yaml"),
                           strength_of=lambda p: "M0") == ["no_m1_variant"]
    assert structural_lint(load_template(fixture_dir / "P2_fixture.yaml"), strength_of=lambda p: "M1") == []


def test_structural_lint_names_missing_and_unknown_fields(fixture_dir, tmp_path):
    text = (fixture_dir / "P2_fixture.yaml").read_text()
    text = text.replace("family: F2.1", "family: F1.1").replace("instruction_forms: [direct, indirect]",
                                                                "instruction_forms: [direct, shouted]")
    text = text.replace("real_analog: desk drawers holding small tools", "colour: red").replace("variants:", "vars:")
    (tmp_path / "t.yaml").write_text(text)
    codes = structural_lint(load_template(tmp_path / "t.yaml"), strength_of=lambda p: "M1")
    assert {"family_area:F1.1", "bad_form:shouted", "spec_incomplete:unknown_key:colour",
            "spec_incomplete:unknown_key:vars", "spec_incomplete:variants"} <= set(codes)


def test_a_template_held_out_of_the_release_says_why(fixture_dir, tmp_path):
    why = "start state reveals the location (one drawer pre-opened); redesign pending"
    (tmp_path / "t.yaml").write_text((fixture_dir / "P2_fixture.yaml").read_text() + f'withheld: "{why}"\n')
    t = load_template(tmp_path / "t.yaml")
    assert t.withheld == why and not t.problems
    assert load_template(fixture_dir / "P2_fixture.yaml").withheld == ""
