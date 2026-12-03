"""Drafts (every random choice of one instance), goal predicates and oracle steps.

A draft is a deterministic function of (task, tier, seed): the generator and the simulator compute the same one.
Everything that depends on the hidden value Z goes into ``hidden``; instructions render from :meth:`Draft.public`,
which drops it, so an instruction cannot leak Z (design §5.2: ``instruction(draft)`` never reads Z).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from .strata import Stratum


@dataclass(frozen=True)
class Term:
    """One predicate of the design's library (§4.9), e.g. ``on(item, plate)``; its args are role names, then
    numeric parameters (``inserted(item, receptacle, 0.02)``: metres; ``upright(item, 50.0)``: degrees)."""
    pred: str
    args: tuple = ()

    def __str__(self) -> str:
        return f"{self.pred}({', '.join(str(a) for a in self.args)})" if self.args else self.pred


@dataclass(frozen=True)
class Goal:
    terms: tuple[Term, ...]

    def __str__(self) -> str:
        return " ∧ ".join(str(t) for t in self.terms)

    def roles(self) -> set[str]:
        return {a for t in self.terms for a in t.args if isinstance(a, str)}


@dataclass(frozen=True)
class Step:
    """One step of an oracle plan: an op the agent-side primitive cells implement, with plain-JSON args."""
    op: str
    args: dict = field(default_factory=dict)
    phase: str = ""

    def as_dict(self) -> dict:
        return {"op": self.op, "args": self.args, "phase": self.phase}


_TEXT = ("instruction", "goal", "tags")


@dataclass
class Draft:
    task: str
    template: str                     # "T11@0.1.0"
    tier: str
    seed: int
    stratum: Stratum
    plugins: dict                     # the variant's resolved plugin configuration
    params: dict                      # tier values in use
    roles: dict                       # role -> {"model", "id" | "u", "noun", ...}
    layout: dict                      # categorical layout: sides, families, places
    u: dict                           # continuous draws in [0, 1), by name (positions, sizes, model picks)
    dynamics: dict | None
    hidden: dict                      # Z and everything that depends on it
    instruction: str = ""
    goal: str = ""
    tags: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        d["stratum"] = self.stratum.as_dict()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Draft":
        return cls(**{**d, "stratum": Stratum.from_dict(d["stratum"])})

    def sha(self) -> str:
        """Identity of the sampled world: sha1 of its canonical JSON without the rendered text and tags."""
        body = {k: v for k, v in self.to_json().items() if k not in _TEXT}
        return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()

    def public(self) -> dict:
        """What an instruction may read: everything but ``hidden``, and the stratum without Z."""
        d = {k: v for k, v in self.to_json().items() if k != "hidden"}
        d["stratum"] = {**d["stratum"], "z": None}
        return d
