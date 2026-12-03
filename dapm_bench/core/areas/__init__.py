"""The five area base classes (design §5.4) and the registry from a template's ``base`` to its class."""

from __future__ import annotations

from ..task import ActivePerceptionTask
from ..template import Template
from .act_in_changing_world import ActInChangingWorldTask
from .act_to_perceive import ActToPerceiveTask
from .perceive_to_act import PerceiveToActTask
from .perceive_while_acting import PerceiveWhileActingTask
from .reperceive_after_acting import ReperceiveAfterActingTask

BASE_CLASSES: dict[str, type[ActivePerceptionTask]] = {
    c.__name__: c for c in (PerceiveToActTask, ActToPerceiveTask, PerceiveWhileActingTask,
                            ReperceiveAfterActingTask, ActInChangingWorldTask)}


def area_class(template: Template, variant: str | None = None) -> ActivePerceptionTask:
    if template.base not in BASE_CLASSES:
        raise KeyError(f"unknown base {template.base!r} (bases: {', '.join(BASE_CLASSES)})")
    return BASE_CLASSES[template.base](template, variant)
