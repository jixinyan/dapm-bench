"""Templates: YAML configurations of an area base class (design §5.3), their variants and task names.

A template's task name is ``<id>_<name>`` (all its variants); ``<id>_<name>.<variant>`` restricts it to one
variant. Both are registered as bench tasks (``dapm_bench.core.registry``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .factors import (AREA_KEY, BASES, INSTRUCTION_FORMS, SCENE_CONTEXTS, STRENGTHS, Cell, check_cell,
                      check_composition)

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
TIERS = ("easy", "hard")
REQUIRED = ("id", "name", "version", "base", "family", "cell", "skill", "plugins", "variants", "instruction_forms",
            "scene_contexts")
OPTIONAL = ("source", "conditions", "tiers", "real_analog", "withheld")


@dataclass(frozen=True)
class Template:
    id: str
    name: str
    version: str
    base: str
    family: str
    source: str
    cell: Cell
    skills: tuple[str, ...]
    strength: str
    plugins: dict
    variants: dict
    forms: tuple[str, ...]
    contexts: tuple[str, ...]
    conditions: dict
    tiers: dict
    real_analog: str
    path: Path | None = None
    #: what loading found wrong: ``spec_incomplete:<field>`` and ``spec_incomplete:unknown_key:<key>``
    problems: tuple[str, ...] = field(default=(), compare=False)
    #: why the whole template stays out of the release set (empty: it does not); its instances are still validated
    withheld: str = ""

    @property
    def area(self) -> str:
        return BASES.get(self.base, "")

    @property
    def task_name(self) -> str:
        return f"{self.id}_{self.name}"

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    @property
    def variant_names(self) -> tuple[str, ...]:
        return tuple(self.variants)


def load_template(path: Path) -> Template:
    """Read one template YAML. Missing or unknown fields do not raise: they become ``problems`` for the lint."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    problems = [f"spec_incomplete:{k}" for k in REQUIRED if k not in raw]
    problems += [f"spec_incomplete:unknown_key:{k}" for k in raw if k not in REQUIRED + OPTIONAL]
    cell = raw.get("cell") or {}
    skill = raw.get("skill") or {}
    return Template(
        id=str(raw.get("id", "")), name=str(raw.get("name", "")), version=str(raw.get("version", "")),
        base=str(raw.get("base", "")), family=str(raw.get("family", "")), source=str(raw.get("source") or ""),
        cell=Cell(str(cell.get("unknown", "")), str(cell.get("means", "")), str(cell.get("decision", ""))),
        skills=tuple(skill.get("type") or ()), strength=str(skill.get("strength", "")),
        plugins=dict(raw.get("plugins") or {}), variants={str(k): dict(v or {}) for k, v in (raw.get("variants") or {}).items()},
        forms=tuple(raw.get("instruction_forms") or ()), contexts=tuple(raw.get("scene_contexts") or ()),
        conditions=dict(raw.get("conditions") or {}), tiers=dict(raw.get("tiers") or {}),
        real_analog=str(raw.get("real_analog") or ""), path=path, problems=tuple(problems),
        withheld=str(raw.get("withheld") or ""))


def load_all(directory: Path = TEMPLATES_DIR) -> dict[str, Template]:
    """Every ``*.yaml`` template in ``directory``, by task name."""
    out = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        t = load_template(path)
        out[t.task_name] = t
    return out


def split_task(task: str) -> tuple[str, str | None]:
    """``"T11_x.basket"`` -> ``("T11_x", "basket")``; ``"T11_x"`` -> ``("T11_x", None)``."""
    base, dot, variant = str(task).partition(".")
    return base, (variant if dot else None)


def plugins_for(t: Template, variant: str) -> dict[str, dict]:
    """The template's plugins with the variant's overrides: a variant's plugin entry updates that plugin one level
    deep (its ``type`` too), other plugins stay as the template has them."""
    if variant not in t.variants:
        raise KeyError(f"{t.task_name} has no variant {variant!r} (variants: {', '.join(t.variants)})")
    out = {k: dict(v or {}) for k, v in t.plugins.items()}
    for kind, override in t.variants[variant].items():
        if isinstance(override, dict) and "type" in override and override.get("type") != out.get(kind, {}).get("type"):
            out[kind] = dict(override)             # another plugin type: its own configuration only
        else:
            out[kind] = {**out.get(kind, {}), **(override or {})}
    return out


def tier_value(value, tier: str):
    """A ``{easy: .., hard: ..}`` mapping gives its tier's entry; anything else passes through."""
    if isinstance(value, dict) and set(value) <= set(TIERS) and tier in value:
        return value[tier]
    return value


def structural_lint(t: Template, strength_of: Callable[[dict], str]) -> list[str]:
    """V0's structural part: fields, base, family, cell compatibility, forms, contexts, tiers, variants, and at least
    one variant with an M1+ destination or skill (§4.5). ``strength_of(plugins)`` is a variant's strength."""
    from dapm_bench.tasks.catalog import FAMILIES   # lazy: the task package imports the registry, which imports us

    codes = list(t.problems)
    if t.base not in BASES:
        codes.append(f"unknown_base:{t.base}")
    elif t.family not in FAMILIES or FAMILIES[t.family][0] != AREA_KEY[t.area]:
        codes.append(f"family_area:{t.family}")
    if t.area:
        codes += check_cell(t.area, t.cell)
    codes += [f"bad_form:{f}" for f in t.forms if f not in INSTRUCTION_FORMS]
    codes += [f"bad_context:{c}" for c in t.contexts if c not in SCENE_CONTEXTS]
    codes += [f"bad_tier:{k}" for k in t.tiers if k not in TIERS]
    if not t.variants:
        if "spec_incomplete:variants" not in codes:
            codes.append("no_variants")
        return codes
    strengths = []
    for v in t.variants:
        plugins = plugins_for(t, v)
        strength = strength_of(plugins)
        strengths.append(strength)
        types = {k: str(p.get("type", "")) for k, p in plugins.items()}
        codes += [c for c in check_composition(t.cell, t.skills, max(strength, t.strength or "M0",
                                                                     key=STRENGTHS.index), types) if c not in codes]
    if all(STRENGTHS.index(s) < STRENGTHS.index("M1") for s in strengths):
        codes.append("no_m1_variant")
    return codes
