"""Realizers: a plugin's draft made into a RoboTwin scene (actors, facts, checks), one class per (kind, type).

The realizer contract:

* everything placed stands on ``self.base_z`` (the table top unless a support sets it);
* concealment realizers place hidden things with ``put(slot, model, model_id, *, scale, at, yaw, turn, offset)``;
* ``facts()`` is recomputed from the current poses on every call (slot regions as they are now); a slot's
  ``reveal`` fact is an ordered list of oracle steps ``[{op, args}, ...]`` of fixed length per hider kind;
* ``after_settle()`` runs once after RoboTwin's stability settle.

Kinds without anything to build (an item pool whose items a concealment places, a decision) get :class:`Realizer`
itself, which builds nothing and answers nothing.
"""

from __future__ import annotations

REALIZERS: dict[tuple[str, str], type] = {}

#: realizers are built in this order: hiders and changing things first (they claim table areas), the skill's
#: objects, offsets (they act on those objects), destinations (they avoid the claimed areas), the rest last
BUILD_ORDER = ("concealment", "change", "items", "skill", "offsets", "destination", "decision", "distractors")


def register(cls):
    REALIZERS[(cls.kind, cls.type)] = cls
    return cls


class Realizer:
    kind = ""
    type = ""

    def __init__(self, task, plugin, draft):
        self.task, self.plugin, self.d = task, plugin, draft
        self.actors: dict = {}
        self._base_z = None

    # -- building --------------------------------------------------------------------------------------
    @property
    def base_z(self) -> float:
        if self._base_z is not None:
            return self._base_z
        from ..scene import table_top

        return table_top(self.task)

    @base_z.setter
    def base_z(self, z: float) -> None:
        self._base_z = float(z)

    def build(self) -> None:
        """Create the actors (called from TemplateTask.load_actors, in BUILD_ORDER)."""

    def put(self, slot, model: str, model_id: int, *, scale, at=(0.5, 0.5), yaw: float = 0.0, turn: float = 0.0,
            offset=(0.0, 0.0, 0.0)):
        raise NotImplementedError(f"{type(self).__name__} hides nothing")

    def after_settle(self) -> None:
        """Once, after RoboTwin's stability settle (remember home poses and the like)."""

    # -- running ---------------------------------------------------------------------------------------
    def on_step(self, t: float, dt: float) -> None:
        pass

    def facts(self) -> dict:
        return {}

    def conds(self) -> dict:
        return {}

    def hider_states(self) -> dict:
        return {}

    def stage_flags(self) -> dict:
        return {}

    def start_codes(self) -> list:
        return []

    def measured(self) -> dict:
        return {}

    def holds(self, term):
        """True / False for a term this realizer can check, else None."""
        return None


def realizer_for(task, plugin, draft) -> Realizer:
    cls = REALIZERS.get((plugin.kind, plugin.type), Realizer)
    return cls(task, plugin, draft)


def load_all() -> None:
    """Import every realizer module (each registers its classes)."""
    from . import cups, destinations, drawers, insert, tray  # noqa: F401
