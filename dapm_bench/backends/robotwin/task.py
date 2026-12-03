"""Template tasks in RoboTwin: ``TemplateTask`` builds the draft of (task, tier, seed) through the realizers of its
plugins and answers what the bench asks of a task (dapm_bench/tasks/base.py ``BenchTask``) from them.

``task_class(name)`` is the class ``dapm_bench.tasks.get_task`` returns for a template task name."""

from __future__ import annotations

from functools import lru_cache

from robotwin.envs._base_task import Base_Task

from dapm_bench.core.factors import AREA_KEY
from dapm_bench.core.registry import area_task
from dapm_bench.tasks import DEFAULT_TIME_LIMIT_S, TIERS
from dapm_bench.tasks.base import BenchTask

from dapm_bench.core.draft import Term

from . import predicates
from .realizers import BUILD_ORDER, load_all, realizer_for
from .vendor._cabinet import CabinetTask


class TemplateTask(BenchTask, Base_Task):
    """A task generated from a template (dapm_bench/templates/*.yaml); ``name`` is its task name."""

    bench_seed: int = 0
    #: collision points of convex and sphere shapes (round items get spheres)
    local_vertices = staticmethod(CabinetTask.local_vertices)

    def setup_demo(self, bench_tier: str = "easy", **kwargs) -> None:
        self.bench_seed = int(kwargs.get("seed", 0))
        super().setup_demo(bench_tier=bench_tier, **kwargs)
        for actor in self._all_actors():
            self.remember_up(actor)
        for r in self.realizers:
            r.after_settle()

    # -- building ------------------------------------------------------------------------------------------
    def load_actors(self):
        load_all()
        self.area = area_task(self.name)
        self.draft = self.area.draft(self.bench_tier, self.bench_seed)
        plugins = self.area.plugins(self.bench_tier, self.draft.stratum.variant)
        rank = {k: i for i, k in enumerate(BUILD_ORDER)}
        self.realizers = [realizer_for(self, p, self.draft)
                          for _, p in sorted(plugins.items(), key=lambda kv: rank.get(kv[0], len(rank)))]
        for r in self.realizers:
            r.build()

    def get_cluttered_table(self):
        from .scene import dress_context

        self.dressing_actors = dress_context(self, self.draft.stratum.context, self.dressing)

    def _all_actors(self):
        return [a for r in self.realizers for a in r.actors.values()]

    def actor_or_none(self, role: str):
        for r in self.realizers:
            if role in r.actors:
                return r.actors[role]
        return None

    def actor(self, role: str):
        a = self.actor_or_none(role)
        if a is None:
            raise KeyError(f"{self.name}: no actor plays the role {role!r}")
        return a

    # -- what the bench asks ---------------------------------------------------------------------------------
    def task_instruction(self) -> str:
        return self.draft.instruction

    def key_entity_ids(self) -> list[int]:
        return [i for role in self.area.key_roles(self.draft) if (a := self.actor_or_none(role)) is not None
                for i in self.entity_ids(a)]

    def check_success(self) -> bool:
        return all(predicates.holds(self, t) for t in self.area.goal(self.draft).terms)

    def on_step(self, sim_time: float, dt: float) -> None:
        for r in self.realizers:
            r.on_step(sim_time, dt)

    def stages(self) -> dict[str, bool]:
        out = {name: bool(predicates.holds(self, term)) for name, term in self.area.stages(self.draft)}
        for r in self.realizers:
            out.update(r.stage_flags())
        return out

    def key_positions(self) -> dict[str, list[float]]:
        """Where the key information is now. In an area whose evidence counts only after the change (P5), the key
        information is where the target ends up: nothing before the change is over (a guess at the start's
        position is not informed)."""
        if getattr(self.area, "evidence_when", None) == "after_change" and \
                not predicates.holds(self, Term("changed", ("change",))):
            return {}
        roles = self.area.key_roles(self.draft) or [self.draft.layout.get("target")]
        return {role: self.xyz(a) for role in roles if role and (a := self.actor_or_none(role)) is not None}

    def hider_states(self) -> dict[str, bool]:
        out = {}
        for r in self.realizers:
            out.update(r.hider_states())
        return out

    def facts(self) -> dict:
        out = {}
        for r in self.realizers:
            out.update(r.facts())
        return out

    def oracle_info(self) -> dict:
        from .scene import table_top

        facts = self.facts()
        conds = {}
        for r in self.realizers:
            conds.update(r.conds())
        plan = self.area.plan(facts, self.draft)
        return {**facts, "conds": conds, "area": self.area.template.area, "table_z": table_top(self),
                "plan": [s.as_dict() for s in plan]}

    def start_codes(self) -> list[str]:
        codes = [c for r in self.realizers for c in r.start_codes()]
        if self.check_success():
            codes.append("goal_at_start")
        return codes

    def measured(self) -> dict:
        out = {}
        for r in self.realizers:
            out.update(r.measured())
        return out


def _goal_text(area) -> str:
    goals = []
    for v in area.variants():
        stratum = next(s for s in area.strata("easy") if s.variant == v)
        seed = area.strata("easy").index(stratum) * 1000
        g = str(area.goal(area.draft("easy", seed)))
        if g not in goals:
            goals.append(g)
    return " | ".join(goals)


@lru_cache(maxsize=None)
def task_class(name: str) -> type:
    """The RoboTwin task class of a template task (``T11_fetch_from_closed`` or ``T11_fetch_from_closed.drawer_plate``)."""
    area = area_task(name)
    attrs = {"name": name, "capability": AREA_KEY[area.template.area], "goal": _goal_text(area),
             "passive_check": bool(area.passive_check), "time_limit_s": {t: DEFAULT_TIME_LIMIT_S for t in TIERS},
             "__module__": __name__}
    return type(name.replace(".", "__"), (TemplateTask,), attrs)
