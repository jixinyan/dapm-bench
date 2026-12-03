"""Template tasks in the bench registry: every template YAML (``dapm_bench/templates``, or
``$DAPM_TEMPLATES_DIR``) gives the task ``<id>_<name>`` and one task per variant, ``<id>_<name>.<variant>``.

Light (pyyaml only): ``dapm_bench.tasks`` merges :func:`template_tasks` into its ``CAPABILITY`` at import.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from .areas import area_class
from .factors import AREA_KEY
from .task import ActivePerceptionTask
from .template import TEMPLATES_DIR, Template, load_all, split_task


@functools.lru_cache(maxsize=1)
def templates() -> dict[str, Template]:
    return load_all(Path(os.environ.get("DAPM_TEMPLATES_DIR") or TEMPLATES_DIR))


def template_tasks() -> dict[str, str]:
    """Task name -> area registry key, for every template and every template.variant."""
    out = {}
    for name, t in templates().items():
        if t.area not in AREA_KEY:
            continue
        out[name] = AREA_KEY[t.area]
        for v in t.variants:
            out[f"{name}.{v}"] = AREA_KEY[t.area]
    return out


def is_template_task(name: str) -> bool:
    base, variant = split_task(name)
    t = templates().get(base)
    return t is not None and (variant is None or variant in t.variants)


def area_task(name: str) -> ActivePerceptionTask:
    """The area base class bound to the task's template (and variant)."""
    base, variant = split_task(name)
    if not is_template_task(name):
        raise KeyError(f"{name!r} is not a template task")
    return area_class(templates()[base], variant)
