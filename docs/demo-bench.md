# DAPM-Bench demo (v0.3)

**v0.3 (2026-11-24): one success per instruction.**
- In v0.2, `read_label_pick` asked for "the red can with the white Coca-Cola logo", but a distractor can ("Can Beer"
  in white script on red) reads as a Coca-Cola logo, and every can is red. The set is now the Coca-Cola can and the
  can with grapes on its label, described by their fronts only.
- The table dressing could hold an object of the kind the instruction names: perfume, glue and oil bottles beside
  "the bottle", a milk box beside "the box". Dressing now leaves out every model the instruction could name (the
  nouns heading RoboTwin's descriptions of it). 16 dev seeds had such an object; they were revalidated.
- Four instructions now say exactly what success checks:
  - `act_on_state`: "the apple from the table" (on hard, the pot may hold an apple too), and leave what the pot holds.
  - `in_drawer_pick`: leave the other batteries in their drawers.
  - `which_cup_full`: the cup with its item still in it.
  - `stack_by_size`: the boxes stand on the right; the stack may go anywhere.

**v0.2 (2026-11-24): no clue at the start.**
- In v0.1, `in_drawer_pick` opened only the drawer that held the batteries, and its instruction said "the open
  drawer". That pointed at the answer.
- In v0.2, one cabinet stands on each side, each with its middle drawer pulled out to the same stop. Look-alike
  batteries lie in both drawers; the described kind lies in one drawer only.
- The cabinet check now rejects a single open drawer holding items, and open drawers pulled out unequally.
- Every tier's start views and instruction were audited for any other pointer at the answer: none was found
  (the v0.2 design).

A showable demo of DAPM-Bench on RoboTwin 2.0: 22 tasks, 4-5 per capability area (P3: 3), that cover all 5 areas
and 13 of the 14 families of the benchmark's design (v1.0).
It measures **active perception combined with manipulation**: in every task the robot must act (move a
camera, open, lift, wait, re-look) to get information it then uses in a manipulation. It does not measure
perception alone, and it does not measure how agents collaborate. The benchmark is independent of any method.

- **Simulator:** RoboTwin 2.0 / SAPIEN 3.
- **Embodiment:** aloha-agilex (dual arm), cameras Large_D435 at 640×480: one head camera, one on each wrist.
- **Clock:** real time (PacedClock). Success is checked every 0.1 s and must hold 0.5 s. Every method gets
  the same budget, `T_max = 600 s`.
- **Tiers:** easy and hard per task, 3 or more validated dev seeds per tier (44 tiers).

## The five areas

| ID | Area | What the robot must do | Deletion test (the area is real) |
|---|---|---|---|
| P1 | perceive_to_act | Move a camera (look around, come close) to learn what, where or how to manipulate | The start views hide the key information (≤ 80 px visible) |
| P2 | act_to_perceive | Open, lift, move or unpile to reveal information, then use it | Same start-view check as P1 |
| P3 | perceive_while_acting | Keep the views each manipulation phase needs, through self-occlusion | An oracle frozen on its first facts succeeds ≤ 20% |
| P4 | reperceive_after_acting | Its own manipulation changed the scene, or the outcome is uncertain: look again and adapt | Same frozen-oracle test |
| P5 | act_in_changing_world | Track what moves or changes by itself, and act in time | Same frozen-oracle test |

## Coverage

<!-- coverage:begin (python -m dapm_bench.tools.coverage --tasks demo) -->
| Family | Area | Name | Tasks |
|---|---|---|---|
| F1.1 | perceive_to_act | Find | behind_occluders |
| F1.2 | perceive_to_act | Discriminate | read_label_pick, in_drawer_pick, which_cup_full |
| F1.3 | perceive_to_act | Measure | stack_by_size |
| F2.1 | act_to_perceive | Reveal-and-fetch | drawer_fetch, lidded_pots |
| F2.2 | act_to_perceive | Reveal-and-judge | act_on_state |
| F2.3 | act_to_perceive | Reveal-and-aggregate | match_category, pair_matching |
| F3.1 | perceive_while_acting | Align and insert | pen_into_cup, hang_mug |
| F3.2 | perceive_while_acting | Place into hidden regions | place_in_microwave |
| F3.3 | perceive_while_acting | Monitor progress | (none) |
| F4.1 | reperceive_after_acting | Disturbance recovery | pull_tray_retrieve, drawer_roll_retrieve, dump_and_find |
| F4.2 | reperceive_after_acting | Outcome verification | place_check |
| F5.1 | act_in_changing_world | Moving targets | turntable_pick, catch_toycar |
| F5.2 | act_in_changing_world | Hidden or unwatched change | shell_game, turntable_shells |
| F5.3 | act_in_changing_world | Events and counts | wait_until_open |

Cells (unknown × means × decision):
- perceive_to_act (4): attribute × come_close × choose; geometry.size × look_around × compare; location × look_around × fetch; state × come_close × choose
- act_to_perceive (4): identity × lift × match; location × lift × fetch; location × open × fetch; state × lift × verify_then_act
- perceive_while_acting (2): current_position × come_close × place_precisely; current_position × look_around × place_precisely
- reperceive_after_acting (2): current_position × look_again × fetch; outcome × look_again × verify_then_act
- act_in_changing_world (3): current_position × track × fetch; location × track × fetch; state × wait × verify_then_act

Missing families: F3.3
<!-- coverage:end -->

## What every task guarantees

- **A native success predicate.** The task class declares its `goal` in one sentence, and `check_success`
  implements exactly that sentence. The episode ends when it has held 0.5 s.
- **One generic instruction** per task, identical for every hidden value. It names no hidden answer and gives
  no hint.
- **One success per instruction.**
  - The instruction fits exactly one object: no other object in the scene, dressing included, is of a kind it
    names, unless the instruction tells them apart (a look-alike's description is true of one member only).
  - It states every condition the success check checks beyond finishing the placement (grippers open, upright
    where stood or stacked), and asks for nothing the check does not check.
- **No clue at the start.**
  - Every place that may hold the answer starts in the same state: lids seated, drawers flush or all pulled out
    alike, covers of one model.
  - No start view singles one out.
  - In P4/P5, objects in view at the start are not clues: what those tasks examine (where things end up after the
    robot's action or the world's change) does not exist yet.
- **Feasible by real motion.** A scripted oracle solved every dev seed through the same agent API, with real
  arm motion (no teleports).
- **The deletion test passes** (table above): the key information is not available without acting.
- **Readiness** (`python -m dapm_bench.validate.status --tasks demo`): a goal; ≥ 3 dev seeds; every dev seed
  solved by the live oracle; the deletion test passed; for P1/P2, every dev seed passes a fresh start-view
  recheck on the current code.

## Readiness

<!-- readiness:begin (python -m dapm_bench.validate.status --tasks demo) -->
Demo v0.3, 2026-11-24:
- **Revalidated:** 12 changed tiers, with the live oracle, the start-view recheck and, for P3-P5, the
  frozen oracle. Their scenes changed with the red-can set (`read_label_pick`, every seed) or with the dressing guard
  (16 dev seeds that held an object the instruction names). Seeds that failed in their new scene were replaced:
  `read_label_pick` hard 1 (unstable) and `place_check` hard 0 (a toppled bottle ends out of reach).
- **`place_check` hard** is measured on 5 dev seeds. Its replacement seed 3 is solved by the frozen oracle, so the
  tier's rate is 1/5 = 0.20, at the 0.2 limit.
- **Reworded, same scenes:** `act_on_state`, `in_drawer_pick` and `which_cup_full` keep their records.
- **Unchanged:** every other tier keeps its v0.2 records.
- **Not gated:** the never-looking policy audit is reported under Known limits.

| task | tier | dev | goal | seeds | feasible | deletion | recheck | frozen rate | ready |
|---|---|---|---|---|---|---|---|---|---|
| behind_occluders | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| behind_occluders | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| read_label_pick | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| read_label_pick | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| in_drawer_pick | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| in_drawer_pick | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| which_cup_full | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| which_cup_full | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| stack_by_size | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| stack_by_size | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| drawer_fetch | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| drawer_fetch | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| lidded_pots | easy | 4 | yes | yes | yes | yes | yes | - | READY |
| lidded_pots | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| act_on_state | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| act_on_state | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| match_category | easy | 4 | yes | yes | yes | yes | yes | - | READY |
| match_category | hard | 4 | yes | yes | yes | yes | yes | - | READY |
| pair_matching | easy | 3 | yes | yes | yes | yes | yes | - | READY |
| pair_matching | hard | 3 | yes | yes | yes | yes | yes | - | READY |
| pen_into_cup | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| pen_into_cup | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| hang_mug | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| hang_mug | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| place_in_microwave | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| place_in_microwave | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| pull_tray_retrieve | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| pull_tray_retrieve | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| drawer_roll_retrieve | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| drawer_roll_retrieve | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| dump_and_find | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| dump_and_find | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| place_check | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| place_check | hard | 5 | yes | yes | yes | yes | yes | 0.20 | READY |
| turntable_pick | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| turntable_pick | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| catch_toycar | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| catch_toycar | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| shell_game | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| shell_game | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| turntable_shells | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| turntable_shells | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| wait_until_open | easy | 3 | yes | yes | yes | yes | yes | 0.00 | READY |
| wait_until_open | hard | 3 | yes | yes | yes | yes | yes | 0.00 | READY |

44/44 tiers ready
<!-- readiness:end -->

## Metrics

From the benchmark's evaluation standard (v1.1):

| Metric | Meaning |
|---|---|
| S | Success: the goal held 0.5 s before `T_max` |
| IS | Informed success: S, and the key information was seen before the success. A blind guess does not count. Equals S for tasks without hidden key information |
| SP | Stage progress: reached stages / all stages |
| STE | Success-weighted time efficiency: `IS · min(1, T* / T_succ)` |
| T_IA | Time of the first sight of the key information |
| N_img | Camera images the method asked for |

Areas are summarised by a macro IS rate (mean over tasks) with a Wilson 95% interval.

## How to run

Load the environment first: `source scripts/env.sh` (`$ROBOTWIN_PY` for the simulator, `$HEXASHELL_PY` for
agents). Pick cards with `--gpu`/`--gpus` (and `HEXA_EGL_DEVICE`); cards listed in `$DAPM_GPUS_AVOID` are never
used. An agent needs an OpenAI-compatible model endpoint: `--set api_base=URL --set api_key_file=FILE`.

**One task with its oracle** (an oracle video and `result.json` under `--out`):

```bash
HEXA_EGL_DEVICE=1 $HEXASHELL_PY -m dapm_bench.validate.feasible --task drawer_fetch --tier easy --seeds 0 --gpu 1 --out /tmp/demo_one
```

**One task with an agent** (HexaShell, a generic multimodal coding agent):

```bash
$HEXASHELL_PY experiments/compare.py --tasks drawer_fetch --tiers easy --seeds-per 1 --methods hexashell --gpus 1 --parallel 1 --out /tmp/demo_agent --set api_base=URL --set api_key_file=FILE
```

**The Lite set** (the first dev seed of every task × tier; the baseline and both oracles), then its table:

```bash
$HEXASHELL_PY experiments/compare.py --tasks demo --tiers easy hard --seeds-per 1 --methods hexashell oracle oracle_frozen --gpus 1,3,4 --parallel 6 --out experiments/results/lite --set api_base=URL --set api_key_file=FILE
```

```bash
$HEXASHELL_PY -m dapm_bench.eval.lite experiments/results/lite --out showcase/results.json
```

**Validation** (seeds, live oracle, deletion test, recheck), resumable, packed several jobs per card:

```bash
bash scripts/validate_demo.sh --dry-run
```

```bash
bash scripts/validate_demo.sh
```

**The showcase** (start views and an oracle video per task × tier, then a self-contained page):

```bash
$HEXASHELL_PY -m dapm_bench.tools.media --tasks demo --out showcase/media --gpu 1
```

```bash
$HEXASHELL_PY -m dapm_bench.tools.showcase --tasks demo --media showcase/media/media.json --results showcase/results.json --out showcase
```

## Known limits (all for R1)

- **F3.3 Monitor progress has no task in v0.1.** Its only task, close_with_item, failed the deletion test after
  three designs (a grasp slip a press undid, then a seeded slide on drop): the frozen oracle solved 2/4 easy and
  1/4 hard runs, never-looking policies up to 3/5 (seed record `dapm_bench/seeds/close_with_item.json`). It is
  in `catalog.DEFERRED`; R1 builds F3.3 from the templates T29 push_to_mark, T30 and T31 stack_to_height.
- **Never-looking policies.** The deletion test runs a frozen oracle (start facts only). It misses policies that
  never look after the start but funnel the uncertainty away physically, correct by the known mean of a
  perturbation, probe by touch, or guess. An audit of every P3-P5 task
  (measured where marked) finds most tiers weak to one
  of these. In v0.1 the audit is reported, not a gate: close_with_item (press), pull_tray_retrieve hard (ride-along,
  measured 2/3), and the fixed-sign or narrow slips of pen_into_cup, hang_mug and place_in_microwave are the
  first redesigns. R1 requires random-sign perturbations wider than 5x the tolerance, retries that cost something,
  at least 5 options, and a blind V-check (`dapm_bench/validate/blind.py`, the seed record's `blind` key). IS
  already gives no credit to a success without the key information, except in shell_game, whose key information
  must become the item's position after the swaps.
- Some perturbations are task-local seeded kicks, not physical causes (close_with_item's slide on drop,
  place_check's topple impulse, the grasp slips). Each task's docstring says which.
- `DAPM_VALIDATE_RTF` (oracle runs faster than real time) is for solved/not-solved checks of untimed tasks only:
  per-command overhead costs rtf times more simulated time, so it is never used for P5 or for the reference time T*.
- P4 has 2 cells (current_position × look_again × fetch; outcome × look_again × verify_then_act).
- 7 implemented P1/P2 tasks are deferred from v0.1 to keep 4-5 tasks per area: find_small_in_clutter,
  mug_handle, tallest_bottle, under_cups, buried_in_basket, unstack_find, fewest_in_drawers.
- 6 V1 tasks are planned, not in the demo: which_container, collect_all, stack_align, drawer_place,
  cover_item, phone_into_stand.
- One embodiment (aloha-agilex) and one simulator. The final suite adds about 3 simulators and a real track,
  each on its representative embodiment.
- No YAML templates, procedural generator, or V0 / V11-V13 validation yet; tasks are hand-written classes.
- Several oracles still use a fixed looking arm (design §20.1), so the reference time T* does not yet come
  from a one-arm-at-a-time sequential oracle.
- `experiments/compare.py` still names our own methods next to the baseline; the benchmark's evaluator
  (`dapm_bench/eval`) does not.
