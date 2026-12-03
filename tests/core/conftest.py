"""Fixtures of the core tests: small template configurations, one per area (tests/core/fixtures/)."""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURES


@pytest.fixture
def draft_factory():
    """A Draft with defaults; ``z`` sets the stratum's Z value."""
    from dapm_bench.core.draft import Draft
    from dapm_bench.core.strata import Stratum

    def make(z=0, hidden=None, **kw):
        base = dict(task="T99_fixture_fetch", template="T99@0.0.1", tier="easy", seed=0,
                    stratum=Stratum("plate", "left", "desk", "direct", z), plugins={}, params={}, roles={},
                    layout={}, u={}, dynamics=None, hidden=dict(hidden or {}))
        base.update(kw)
        return Draft(**base)

    return make


@pytest.fixture
def fixtures() -> dict:
    """The five area fixtures, by file stem (P1_fixture ... P5_fixture)."""
    from dapm_bench.core.template import load_template

    return {p.stem: load_template(p) for p in sorted(FIXTURES.glob("P?_fixture.yaml"))}


def _manifest(area, d):
    return {"id": f"{d.task}-{d.tier}-{d.seed}", "template": area.template.key, "task": d.task,
            "area": area.template.area, "tier": d.tier, "seed": d.seed, "tags": d.tags, "u": d.u,
            "embedding": None, "roles": d.roles}


@pytest.fixture
def templates_fixture(fixtures) -> dict:
    return {t.task_name: t for t in fixtures.values()}


@pytest.fixture
def three_manifests(fixtures) -> list:
    """Three P2 instances (one template, one cell) built from the P2 fixture's drafts."""
    from dapm_bench.core.areas import area_class
    from dapm_bench.core.strata import seed_for

    a = area_class(fixtures["P2_fixture"])
    return [_manifest(a, a.draft("easy", seed_for(i, 0))) for i in (0, 13, 30)]


@pytest.fixture
def p2_area(fixtures):
    from dapm_bench.core.areas import area_class

    return area_class(fixtures["P2_fixture"])


@pytest.fixture
def p2_area_without_randomness(monkeypatch):
    """A P2 template whose plugins draw nothing: two places, one item, one plate."""
    from dapm_bench.core.areas import area_class
    from dapm_bench.core.draft import Term
    from dapm_bench.core.plugins import PLUGINS, Plugin
    from dapm_bench.core.template import load_template

    class StaticItem(Plugin):
        kind, type = "items", "StaticItem"

        def sample(self, d, rng):
            d.roles["item"] = {"model": "048_stapler", "id": 1, "noun": "stapler"}

        def public(self, d):
            return {"object": "stapler"}

    class StaticPlace(Plugin):
        kind, type, means = "concealment", "StaticPlace", "open"

        def z_values(self):
            return [0, 1]

        def sample(self, d, rng):
            d.hidden["place"] = d.stratum.z

        def public(self, d):
            return {"where": "in one of the boxes"}

    class StaticPlate(Plugin):
        kind, type, strength = "destination", "StaticPlate", "M1"

        def public(self, d):
            return {"dest": "onto the plate"}

        def goal_terms(self, d):
            return [Term("on", ("item", "plate"))]

    for cls in (StaticItem, StaticPlace, StaticPlate):
        monkeypatch.setitem(PLUGINS, (cls.kind, cls.type), cls)
    return area_class(load_template(FIXTURES / "P2_static.yaml"))
