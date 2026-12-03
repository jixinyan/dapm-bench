"""Reusable scene components that task base classes compose (one base class per capability area will generate
many tasks from them).

A **hider** is anything that can hide an object until the robot looks or acts: a cabinet's drawers, a pot's lid,
an upside-down cup, a tall occluder, a microwave's door. Each hider module (``_cabinet.py``, ``_pots.py``,
``_hide.py``, ``_doors.py``, ...) provides a class with this interface, so a search, memory or tracking base
class can use any of them without knowing which.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Slot:
    """One place a hider can hide an object in."""
    name: str                      # "drawer 2", "pot 1", "cup 3", "behind board 0"
    region: dict                   # world box the hidden object sits in: {"min": [x,y,z], "max": [x,y,z]}
    reveal: str                    # how it is revealed: "pull", "lift", "swing", "move", "look" (camera only)
    capacity_m: tuple[float, float, float] = (0.0, 0.0, 0.0)   # the largest object footprint (x, y, h) it holds
    meta: dict = field(default_factory=dict)


@runtime_checkable
class Hider(Protocol):
    kind: str                      # "drawer", "lid", "cover", "occluder", "door"

    def slots(self) -> list[Slot]:
        """Every place this hider can hide an object in (fixed once built)."""

    def put(self, slot: int, modelname: str, model_id: int):
        """Create the object (an existing model) resting hidden in ``slot``; returns its Actor."""

    def hidden(self, slot: int) -> bool:
        """The slot is closed / covered / behind its occluder: its content cannot be seen from outside."""

    def revealed(self, slot: int) -> bool:
        """The slot is open / lifted / moved enough for a camera to see its content and an arm to reach it."""

    def reveal_info(self, slot: int) -> dict:
        """For oracles: where and how to reveal it, e.g. {"grasp": [x,y,z], "pitch": 0, "yaw": 90,
        "motion": [dx,dy,dz]} (a pull), {"grasp": ..., "lift": 0.12} (a lid or cup)."""

    def entity_ids(self) -> list[int]:
        """Segmentation ids of the hider's own parts (they are not key information)."""
