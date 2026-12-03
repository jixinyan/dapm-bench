"""ActivePerceptionTask: the suite base of the five area classes (design §5.1, the contract of §5.2).

Inheritance carries what an area is (the meaning of Z, its plan order, stages, evidence, chance and deletion
test); composition carries what varies (the plugins of the template's variant). Pure Python: the RoboTwin task
(dapm_bench/backends/robotwin/task.py) asks this class for its draft, goal, stages and oracle plan.
"""

from __future__ import annotations

from typing import ClassVar

from .draft import Draft, Goal, Step, Term
from .factors import STRENGTHS
from .instructions import render
from .plugins import DEFAULT_TYPES, Plugin, make
from .rng import Rng
from .strata import Stratum, enumerate_strata, index_of
from .template import Template, plugins_for, tier_value

#: the order plugins sample in (§5.5: roles, then layout, then concealment or change, then Z and distractors);
#: each samples on its own stream, so a Z-dependent draw never shifts another plugin's
KIND_ORDER = ("items", "destination", "decision", "skill", "change", "offsets", "concealment", "distractors")
#: roles a passive check looks for (the hypotheses' items)
_ITEM_ROLES = ("item", "target", "other_", "decoy_")


class ActivePerceptionTask:
    area: ClassVar[str] = ""
    latent: ClassVar[str] = ""
    #: "passive": the start views hide Z (V4); "frozen": the oracle with frozen facts must fail (V9)
    deletion_test: ClassVar[str] = "frozen"
    passive_check: ClassVar[bool] = False
    sufficient_oracle: ClassVar[str] = ""
    deletion_oracle: ClassVar[str] = ""
    stage_names: ClassVar[tuple[str, ...]] = ()
    #: stages a V7 solve must have passed through: an area whose change the robot's own action causes (P4) is not
    #: exercised by a seed the oracle solves without it
    required_stages: ClassVar[tuple[str, ...]] = ()
    area_metrics: ClassVar[tuple[str, ...]] = ()
    #: plugin kinds whose steps make the oracle plan, in order
    plan_order: ClassVar[tuple[str, ...]] = ()
    #: what evidence must precede the commit (§5.4)
    evidence_when: ClassVar[str] = ""

    def __init__(self, template: Template, variant: str | None = None):
        if variant is not None and variant not in template.variants:
            raise KeyError(f"{template.task_name} has no variant {variant!r}")
        self.template = template
        self.variant = variant
        self.task = template.task_name + (f".{variant}" if variant else "")
        self._plugins: dict[tuple[str, str], dict[str, Plugin]] = {}

    # -- configuration ---------------------------------------------------------------------------------------
    def variants(self) -> list[str]:
        return [self.variant] if self.variant else list(self.template.variant_names)

    def plugin_cfgs(self, variant: str) -> dict[str, dict]:
        cfgs = plugins_for(self.template, variant)
        for kind, type_ in DEFAULT_TYPES.items():
            if kind != "items" and kind not in cfgs:
                cfgs[kind] = {"type": type_}
        return cfgs

    def plugins(self, tier: str, variant: str) -> dict[str, Plugin]:
        key = (tier, variant)
        if key not in self._plugins:
            cfgs = self.plugin_cfgs(variant)
            self._plugins[key] = {k: make(k, cfgs[k], tier) for k in KIND_ORDER if k in cfgs}
        return self._plugins[key]

    # -- Z and strata ----------------------------------------------------------------------------------------
    def z_values(self, tier: str, variant: str) -> list:
        return [None]

    def strata(self, tier: str) -> list[Stratum]:
        t = self.template
        return [s for v in self.variants() for s in enumerate_strata([v], t.contexts, t.forms, self.z_values(tier, v))]

    def stratum_of(self, tier: str, seed: int) -> Stratum:
        strata = self.strata(tier)
        i = index_of(seed)
        if not 0 <= i < len(strata):
            raise ValueError(f"seed {seed} names stratum {i}; {self.task} {tier} has {len(strata)}")
        return strata[i]

    def strength(self, d: Draft) -> str:
        return self._strength(self.plugins(d.tier, d.stratum.variant).values())

    @staticmethod
    def _strength(plugins) -> str:
        found = [p.strength for p in plugins if p.strength]
        return max(found, key=STRENGTHS.index) if found else "M0"

    def variant_weights(self, tier: str) -> dict | None:
        """§6.3 M0 <= 20%: M0 variants share 0.2 of the instances, the others 0.8 (None when all are alike)."""
        strengths = {v: self._strength(self.plugins(tier, v).values()) for v in self.variants()}
        m0 = [v for v, s in strengths.items() if s == "M0"]
        rest = [v for v in strengths if v not in m0]
        if not m0 or not rest:
            return None
        return {"variant": {**{v: 0.2 / len(m0) for v in m0}, **{v: 0.8 / len(rest) for v in rest}}}

    # -- drafts ------------------------------------------------------------------------------------------------
    def draft(self, tier: str, seed: int) -> Draft:
        rng = Rng(f"{self.task}/{self.template.version}/{tier}/{int(seed)}")
        return self.sample(self.stratum_of(tier, seed), rng, tier, int(seed))

    def sample(self, stratum: Stratum, rng: Rng, tier: str, seed: int) -> Draft:
        plugins = self.plugins(tier, stratum.variant)
        resolved = {k: {key: tier_value(v, tier) for key, v in p.cfg.items()} for k, p in plugins.items()}
        d = Draft(task=self.task, template=self.template.key, tier=tier, seed=seed, stratum=stratum,
                  plugins=resolved, params={}, roles={}, layout={"family": "row"}, u={}, dynamics=None, hidden={})
        for kind, p in plugins.items():
            p.sample(d, rng.child(kind))
        zs = self.z_values(tier, stratum.variant)
        d.params["n_hypotheses"] = len(zs) if zs != [None] else None
        d.instruction = self.instruction(d)
        d.goal = str(self.goal(d))
        d.tags = self.factor_tags(d)
        return d

    def instruction(self, d: Draft) -> str:
        """Rendered from the public view only: the plugins see a copy without ``hidden`` and without Z."""
        public = Draft.from_json({**d.public(), "hidden": {}})
        phrases, rules = {}, []
        for p in self.plugins(d.tier, d.stratum.variant).values():
            ph = dict(p.public(public))
            if "rule" in ph:
                rules.append(ph.pop("rule"))
            phrases.update(ph)
        if rules:
            phrases["rule"] = "; ".join(rules)
        return render(d.stratum.form, self.template.cell.decision, public.public(), phrases)

    def goal(self, d: Draft) -> Goal:
        terms = [t for p in self.plugins(d.tier, d.stratum.variant).values() for t in p.goal_terms(d)]
        return Goal(tuple(terms + [Term("released", ())]))

    def z_roles(self, d: Draft) -> set[str]:
        """Roles bound to Z: the target is the item that Z locates, identifies or moves."""
        return {d.layout["target"]}

    def key_roles(self, d: Draft) -> list[str]:
        if not self.passive_check:
            return []
        return [r for r in d.roles if r in _ITEM_ROLES or r.startswith(_ITEM_ROLES[2:])]

    def _first_goal_term(self, d: Draft) -> Term:
        return self.goal(d).terms[0]

    def stages(self, d: Draft) -> list[tuple[str, Term]]:
        raise NotImplementedError

    def critical_events(self, d: Draft) -> list[str]:
        return ["grasp", "release"]

    def evidence(self, d: Draft) -> dict:
        return {"entities": self.key_roles(d) or [d.layout["target"]], "when": self.evidence_when}

    def hypothesis_space(self, d: Draft) -> list:
        return self.z_values(d.tier, d.stratum.variant)

    def chance(self, d: Draft) -> float | None:
        return None

    # -- the oracle ------------------------------------------------------------------------------------------
    def plan(self, facts: dict, d: Draft) -> list[Step]:
        plugins = self.plugins(d.tier, d.stratum.variant)
        return [s for kind in self.plan_order if kind in plugins for s in plugins[kind].steps(facts, d)]

    def fake_facts(self, d: Draft, changed: bool) -> dict:
        out: dict = {"conds": {}}
        for p in self.plugins(d.tier, d.stratum.variant).values():
            f = dict(p.fake_facts(d, changed))
            out["conds"].update(f.pop("conds", {}))
            out.update(f)
        return out

    # -- bookkeeping -------------------------------------------------------------------------------------------
    def factor_tags(self, d: Draft) -> dict:
        t = self.template
        plugins = self.plugins(d.tier, d.stratum.variant)
        conc, change = plugins.get("concealment"), plugins.get("change")
        target = d.roles.get(d.layout["target"], {})
        return {"variant": d.stratum.variant,
                "fixture_kind": (conc.cfg.get("kind") if conc else None) or (change.type if change else ""),
                "item_model": target.get("model", ""),
                "distractor_models": sorted(f"{r['model']}#{r.get('id')}" for name, r in d.roles.items()
                                            if name.startswith(("decoy_", "other_"))),
                "scene_context": d.stratum.context, "layout_family": d.layout.get("family", "row"),
                "instruction_form": d.stratum.form, "layout_side": d.stratum.side, "z": d.stratum.z,
                "area": t.area, "template": t.key, "family": t.family,
                "cell": f"{t.cell.unknown} × {t.cell.means} × {t.cell.decision}", "skills": list(t.skills),
                "strength": self.strength(d)}
