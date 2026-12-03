"""Plugins: what varies inside an area (design §5.1). Each is pure Python here; its RoboTwin realizer lives in
``dapm_bench/backends/robotwin/realizers`` and its oracle primitives in ``dapm_bench/oracles/areas/prim_*.py``.

A plugin samples its part of a draft, gives instruction phrases (never from ``draft.hidden``), goal terms, oracle
steps from the live facts its realizer publishes, and a pure stand-in of those facts (``fake_facts``) for V0 and tests.
"""

from __future__ import annotations

from typing import ClassVar

from ..draft import Draft, Step, Term
from ..rng import Rng
from ..template import tier_value

#: (kind, type) -> plugin class
PLUGINS: dict[tuple[str, str], type] = {}
#: the type a plugin entry without ``type`` gets
DEFAULT_TYPES = {"items": "Pool", "skill": "PickPlace", "distractors": "NoDistractors"}


class Plugin:
    kind: ClassVar[str] = ""
    type: ClassVar[str] = ""
    strength: ClassVar[str | None] = None
    means: ClassVar[str | None] = None
    #: agent-side primitive cells it needs ("drawer" -> oracles/areas/prim_drawer.py)
    primitives: ClassVar[tuple[str, ...]] = ()
    #: the oracle_info keys its realizer publishes
    facts: ClassVar[tuple[str, ...]] = ()

    def __init__(self, cfg: dict, tier: str):
        self.cfg = dict(cfg or {})
        self.tier = tier

    def get(self, key: str, default=None):
        """A configuration value, resolved for this tier."""
        return tier_value(self.cfg.get(key, default), self.tier)

    def sample(self, d: Draft, rng: Rng) -> None:
        """Write this plugin's draws into the draft; anything that depends on Z goes into ``d.hidden``."""

    def public(self, d: Draft) -> dict:
        """Instruction phrases (``object``, ``where``, ``dest``, ``referring``, ``rule``); never read ``d.hidden``."""
        return {}

    def goal_terms(self, d: Draft) -> list[Term]:
        return []

    def steps(self, facts: dict, d: Draft) -> list[Step]:
        return []

    def z_values(self) -> list | None:
        """The values Z takes when this plugin defines it (None: it does not)."""
        return None

    def place_states(self, d: Draft) -> list[str] | None:
        """A concealment's places as they start (one state per place the item could be in, as the scene shows
        them: "closed", "open", "down"). A place in a state no other place shares shows where the item is: the lint
        rejects it. None: not declared."""
        return None

    def fake_facts(self, d: Draft, changed: bool) -> dict:
        """A pure stand-in for the realizer's facts, before (``changed=False``) and after the change or reveal."""
        return {}


def register(cls: type) -> type:
    PLUGINS[(cls.kind, cls.type)] = cls
    return cls


def make(kind: str, cfg: dict, tier: str) -> Plugin:
    type_ = (cfg or {}).get("type") or DEFAULT_TYPES.get(kind, "")
    cls = PLUGINS.get((kind, type_))
    if cls is None:
        raise KeyError(f"unknown_plugin:{kind}:{type_}")
    return cls({**(cfg or {}), "type": type_}, tier)


def side_sign(d: Draft) -> float:
    """-1 for a left-side layout, +1 for a right-side one (mirroring, §6.3)."""
    return -1.0 if d.stratum.side == "left" else 1.0


def box(center, half=(0.02, 0.02, 0.02)) -> dict:
    """A world box {"center", "min", "max"} as the realizers publish them."""
    c = [float(v) for v in center]
    return {"center": c, "min": [c[i] - half[i] for i in range(3)], "max": [c[i] + half[i] for i in range(3)]}


from . import change, concealment, decision, destination, distractors, items, skill  # noqa: E402,F401  (register)
from .change import plan_swaps  # noqa: E402,F401
