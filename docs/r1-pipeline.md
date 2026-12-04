# R1 task-production pipeline

How DAPM-Bench R1 tasks are produced from templates: a template is a YAML configuration of an area base class,
its instances are generated from seeds, built in the simulator, solved by a generic oracle with real arm motion,
and checked by the deletion and blind tests.

## 1. How to add a template

1. **Write the YAML** in `dapm_bench/templates/<id>_<name>.yaml`: the area base class (`base`), the family and
   cell, the skill, one plugin per kind (`concealment`, `change`, `offsets`, `items`, `skill`, `decision`,
   `destination`, `distractors`), per-tier values as `{easy: ..., hard: ...}`, and the variants (each a partial
   plugin override). `T11_fetch_from_closed.yaml` is the schema example.
2. **Lint it**: `$PY -m dapm_bench.core.lint dapm_bench/templates/<file>.yaml`. Lint checks the schema, the
   plugin types, the goal and deletion declarations, the M0 share and that every tier's plan and instruction can
   be built from fake facts (no simulator). `tests/core/test_templates_lint.py` runs it over every template.
   Lint also refuses a tall container (Basket) where places must be pulled open (`tall_destination_blocks_drawers`):
   the arm pulling a bottom drawer reaches across from the far side with its forearm below the basket's rim, and a
   destination may not move with Z.
   Lint refuses a start that singles out one place (`start_state_singles_out_place`): every concealment plugin
   declares how its places start (`place_states`: one drawer open among closed ones, or one lid ajar, shows the
   head camera where the item is; user ruling 2026-11-24). A concealment that declares nothing gets
   `start_state_undeclared`. T03's one open drawer fails it.
3. **Run the pipeline** on each variant task (`<id>_<name>.<variant>`):

   ```bash
   $AGENT_PY -m dapm_bench.validate.pipeline run --task T11_fetch_from_closed.drawer_box
   ```

   Per tier it builds dev instances until 3 pass their build checks, runs V7 (the oracle with real arm motion)
   on each, the area's deletion check (P1/P2: the passive start-state recheck; P3-P5: the frozen oracle) and,
   for P3-P5, the standard blind policies, then writes the manifests and the records
   (`dapm_bench/seeds/<task>.json`); `pipeline status --tasks all` shows what each tier still lacks.

A template whose scene changes (a realizer change, a new default) bumps its `version`: drafts are seeded with it,
so every instance is regenerated and its record revalidated. Adding a variant does not bump it (the other
variants' drafts stay identical).

A template held out of the release set as a whole (a design flaw found after validation, a redesign pending)
says why in `withheld: "<reason>"`. Its tiers are still validated, `pipeline status` marks them "(withheld)",
and every manifest carries `release.excluded_because: ["withheld: <reason>"]`.
`pipeline manifests --tasks <task>` writes a task's manifests again from its record without the simulator,
after such a change or a change to the release rules.

## 2. When a new plugin is needed

A new kind of hiding, change, skill or destination needs three pieces, one per layer:

- **A pure plugin** (`dapm_bench/core/plugins/<kind>.py`, `@register`): what it samples into the draft (the
  hidden Z, layout numbers in `d.u`), its public text, its goal terms, the plan steps it adds
  (`steps(facts, d)`), the facts it promises and `fake_facts` for lint. No simulator.
- **A realizer** (`dapm_bench/backends/robotwin/realizers/<file>.py`, `@register` on `(kind, type)`): builds the
  scene from the draft (`build`, every random choice from `d.u`/`d.hidden`), recomputes its facts from the live
  poses on every call, answers the goal predicates it owns (`holds`), its start codes (build rejections) and its
  measures.
- **A primitive cell** (`dapm_bench/oracles/areas/prim_<name>.py`): the oracle ops the plugin's steps name
  (`OPS[...]`, `PICKERS[...]`), written against facts only, so the same cell runs live (oracle), frozen
  (deletion) and blind (`BLIND` settings).

## 3. What is generic and what is RoboTwin's

| layer | files | backend |
|---|---|---|
| templates, plugins, drafts, strata, quotas, lint, instructions, manifests, blind risks | `dapm_bench/core/`, `dapm_bench/templates/` | any |
| the generic oracle's interpreter | `dapm_bench/oracles/areas/interpret.py` | any robot API with `O()` facts |
| realizers, predicates, scene dressing, gripper geometry | `dapm_bench/backends/robotwin/` | RoboTwin + the agent runtime |
| primitive cells | `dapm_bench/oracles/areas/prim_*.py` | the agent runtime's robot API (`goto`, `gripper`, `home`) |
| build checks, V7/V9/blind driver, GPU slots | `dapm_bench/validate/instances.py`, `pipeline.py`, `gpus.py` | RoboTwin |

The backend interface a second simulator has to provide, as the RoboTwin backend does:

- `task_class(name)`: a task class that builds the realizers in `BUILD_ORDER` from
  `area_task(name).draft(tier, seed)`, and answers `check_success`, `key_positions`, `oracle_info` (facts,
  conds, area, plan), `start_codes`, `measured`, `stages`.
- A realizer per `(kind, type)` the templates use, with the contract of section 2.
- Primitive cells for its robot API, or the agent runtime's robot API over it.
- `instances.build_check(world, task, tier, seed, sha)` for its world.

The core and the templates do not change; the plugins' facts are the contract.

## 4. Port comparison

`pipeline compare` against the demo's records (2026-11-24). Every port passes each check its demo task passes
(goal, seeds, feasible, deletion or start-state recheck); two fail R1's blind rule (section 7), which the demo's
status does not apply, and one is withheld.

| port | demo task | easy | hard | release set |
|---|---|---|---|---|
| T11 `drawer_plate` | drawer_fetch | READY, same as the demo | READY, same | in |
| T32 `tray_plate` | pull_tray_retrieve | READY, same | READY, same | in |
| T39 `swaps_plate` | shell_game | blind fails | blind fails | out: three cups, a guess wins 1 in 2 |
| T24 `pen_cup` | pen_into_cup | blind fails | blind fails | out: a correction by the mean slip lands in the cup half the time |
| T03 `in_drawer_plate` | in_drawer_pick | READY, same | READY, same | withheld: the one pre-opened drawer shows where the batteries are (the demo task starts the same way) |

## 5. New variants

R1 is closed at this set (2026-12-02). `pipeline status --tasks all`: 22 of 30 tiers pass every check, and all 22
are the release set: 66 dev instances, 4 templates, areas P1, P2, P4 and P5 (`docs/r1-coverage.md`). P3 (T24) has
none: every T24 tier fails the blind rule (section 7). The 8 tiers out are kept as comparison tiers, with
`release: {"included": false, "excluded_because": ...}` in their manifests.
V7 columns: seeds the oracle solved over seeds it ran, to fill 3 dev seeds.

| variant | area | easy | hard | V7 easy | V7 hard | release set |
|---|---|---|---|---|---|---|
| T03 `in_drawer_plate` | P1 | READY | READY | 3/3 | 3/9 | in |
| T03 `in_drawer_basket` | P1 | READY | READY | 3/3 | 3/7 | in |
| T03 `in_drawer_box` | P1 | READY | READY | 3/3 | 3/3 | in |
| T11 `drawer_plate` | P2 | READY | READY | 3/3 | 3/6 | in |
| T11 `drawer_box_far` | P2 | READY | READY | 3/3 | 3/6 | in |
| T11 `drawer_coaster` | P2 | READY | READY | 3/7 | 3/4 | in |
| T32 `tray_plate` | P4 | READY | READY | 3/4 | 3/5 | in |
| T32 `tray_box` | P4 | READY | READY | 3/4 | 3/8 | in |
| T32 `tray_coaster` | P4 | READY | READY | 3/3 | 3/6 | in |
| T39 `swaps_six` | P5 | READY | READY | 3/6 | 3/4 | in |
| T39 `swaps_six_basket` | P5 | READY | READY | 3/5 | 3/9 | in |
| T39 `swaps_plate` | P5 | blind (guess 0.5) | blind (guess 0.5) | 3/3 | 3/3 | out |
| T24 `pen_cup` | P3 | blind (mean 0.5) | blind (mean 0.5) | 3/3 | 3/3 | out |
| T24 `pen_end` | P3 | blind | blind, deletion 0.67 | 3/3 | 3/5 | out |
| T24 `pen_end_deep` | P3 | blind, deletion 0.67 | blind | 3/3 | 3/3 | out |

T03 uses the demo v0.2 design (two cabinets, both drawers pulled out alike), so it is no longer withheld. Its hard
tier's low yield is mostly the oracle's grasp of battery model 3 (the black battery with yellow bands, about 1 pick
in 7): seeds that draw it as the target fail V7 and are replaced.

## 6. Strata flagged

Strata whose end-to-end yield (seeds built and solved by V7 over seeds tried) is 10 % or less, from the
validation logs and the records. All are T03's; the lowest elsewhere is 25 % (T11 `drawer_coaster` easy
left/workbench/indirect, T32 `tray_box` hard left/workbench/direct: 1 of 4 tried).

| task | tier | stratum (side / slot / context / form) | built | V7 solved | why |
|---|---|---|---|---|---|
| T03 `in_drawer_box` | easy | right / back / desk / direct | 2/11 | 0/1 | run stopped (T03 withheld) |
| T03 `in_drawer_plate` | hard | left / back / desk / direct | 10/22 | 1/10 | back-slot battery rolls under the cabinet body |
| T03 `in_drawer_plate` | easy | left / back / workbench / direct | 4/13 | 1/4 | same |
| T03 `in_drawer_plate` | easy | left / back / workbench / referring | 2/12 | 1/2 | same |

Most of T03's build rejections are the passive start-view check: the head camera reads the target's marking
through the open drawer. The logs hold the build verdicts of generation rounds only; a tier revalidated after a
version bump (T39 0.1.0 to 0.1.1) keeps its seeds without new log lines, so its stratum counts are incomplete.

## 7. The blind check

A policy that never looks after the start must not solve a P3-P5 tier more than 20 % of the time (the demo's
blind audit). Two parts, in `dapm_bench/core/blind.py`:

- **Analytic risks** (`blind_risks`): a guess among the options above 0.2 (a Swap counts its start place out: the
  item never ends there); reveals that cost nothing (no `one_guess`, `max_reveals` or `reveal_penalty_s`); a
  random-sign perturbation whose best constant correction lands within the declared tolerance more than 20 % of
  the time (`GraspSlip` needs `tolerance_deg`). P1/P2 have none: their deletion test is the passive start-state
  check and IS credits no success without the key information.
- **Measured runs** (`blind_policies`, run by `pipeline.blind` as frozen-oracle jobs): the standard policies per
  plugin type, as `BLIND` settings the generic prims follow — `fixed_pull` (PullTray: pull what the start says,
  grasp where the object rode), `place_k` (Cover: lift the cup at place k; rated together as one uniform guess),
  `mean`, `side_plus` and `side_minus` (GraspSlip: no correction, the signed slip's mean; or a guess at its side,
  correcting by the mean magnitude). The record keeps
  `{tier: {"blind": {policy: {"runs", "solved", "seeds", "oracle_sha", "settings"}}}}`, the demo's format.

A tier whose analytic risk already fails is not measured. A tier that fails either part, or any other check of
`pipeline status` ("not ready: deletion", ...), is kept, with
`release: {"included": false, "excluded_because": ...}` in its manifests (`core/generate.release_status`): the
demo ports swaps_plate (three cups: a guess wins 1 in 2) and pen_cup (a guess at the slip's side) are such tiers.
A random-sign perturbation passes when its magnitude spans at least 5x the tolerance, so that neither the mean
nor a guessed side lands within it more than 20 % of the time; the live oracle reads the lean from the hand.

## 8. Known gaps

- Templates of the other nine families and the eleven new R1 templates (each needs new plugins).
- Asset cards and geometry-computed compatibility tables (pools are declared tables here).
- V5, V6, V8, V10, V11, and V12 beyond one wrong-outcome sim test per variant; V twins and Pairs.
- Core and Hidden production runs (`--set test` is supported, not run).
- Per-instance T_max (T* is recorded; the server keeps 600 s).
- A realizer change needs a manual version bump: records carry no backend fingerprint.
- Tall destinations in drawer scenes: placement that keeps a container off the pulling arm's path to every handle
  (reach-aware placement) would let T11 use a basket again.
- The demo's own pen_into_cup and shell_game configurations (ported as T24 pen_cup, T39 swaps_plate) fail the
  blind rule; they stay as comparison tiers, excluded from the release set.
- T24 (P3 grasp slip) has no release tier. The blind rule wants a random-sign slip spanning 5x the tolerance;
  the pen cup funnels in leans of 13.5 deg and more (the frozen oracle solved -8.7 to -13.6 deg slips), so 68 deg,
  and the across-grasp near the marker's end holds 42.5 deg at most (larger slips fell out of the fingers in
  the vendored GraspSlip). pen_end and pen_end_deep span [2, 42] (validated for V7) and carry the analytic
  risk in their manifests. A P3 template needs another mechanism or a grasp that holds more.
- T03 hard: the oracle grasps battery model 3 badly (about 1 in 7); a better grasp would raise its yield.
- In-drawer picks near a drawer's back (T03's back slot): the battery there can roll 2-3 cm back towards the
  cabinet after the build, where the cabinet body stops the hand (a cabinet 2 cm closer did not help); at
  roll 0 the picks that are not blocked hold about 2 of 3 times (1 of 11 at the demo's roll 180). V7 keeps the
  seeds that work, as the demo's validation did; some back-slot strata yield little. The demo's
  in_drawer_pick dev seeds have the cabinet on the right only. A stop behind the slot (or a flat item) is the
  likely fix.
- The hard two-cabinet scenes fit a destination only in front of both drawer lanes (y about -0.30, |x| <= 0.12).
- Builder A's helper requests not needed by R1's variants: `push_closed`/`close_info`, a graspable region in
  `reveal_info`, `pull_level` defaults, drawer helpers in `_common`, several hiders per base class.
