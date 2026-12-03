"""Instruction rendering (design §5.5 step 5): one sentence per (decision, form) from plugin phrases.

The phrases come from the plugins' ``public(draft)``, which never read Z. Keys: ``object`` (a noun or a
description), ``where`` (a prepositional phrase: "in one of the drawers"), ``dest`` ("on the plate"),
``referring`` (a referring expression, for the referring form) and an optional ``rule`` clause.
"""

from __future__ import annotations

from .assets import LEXICON

#: (decision, form) -> pattern; ``{indirect}`` is LEXICON[object]
PATTERNS: dict[tuple[str, str], str] = {
    ("fetch", "direct"): "Put the {object} that is {where} {dest}{rule}.",
    ("fetch", "indirect"): "Find {indirect} {where} and put it {dest}{rule}.",
    ("fetch", "referring"): "Put {referring} {dest}{rule}.",
    ("choose", "direct"): "Take the {object} {where} and put it {dest}{rule}.",
    ("choose", "referring"): "Take {referring} and put it {dest}{rule}.",
    ("place_precisely", "direct"): "Put the {object} {dest}{rule}.",
}


def render(form: str, decision: str, public: dict, phrases: dict) -> str:
    """One sentence. Missing phrases raise KeyError; a phrase holding a sentence end raises ValueError."""
    pattern = PATTERNS.get((decision, form))
    if pattern is None:
        raise KeyError(f"no instruction pattern for decision {decision!r} in form {form!r}")
    for k, v in phrases.items():
        if any(c in str(v) for c in ".!?\n"):
            raise ValueError(f"phrase {k!r} ends a sentence: {v!r}")
    values = dict(phrases)
    if "{indirect}" in pattern:
        values["indirect"] = LEXICON[phrases["object"]]
    rule = phrases.get("rule")
    values["rule"] = f"; {rule}" if rule else ""
    needed = [name for name in ("object", "where", "dest", "referring", "indirect") if "{" + name + "}" in pattern]
    missing = [n for n in needed if n not in values]
    if missing:
        raise KeyError(f"instruction phrases missing: {', '.join(missing)}")
    text = pattern.format(**values)
    return text[0].upper() + text[1:]
