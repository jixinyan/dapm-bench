# DAPM-Bench

A benchmark for **active perception with manipulation**. In every task the robot must act to get the information it
then uses in a manipulation: move a camera, open a drawer, lift a lid, wait, look again. The answer is never in the
first view, and guessing does not count: a success is scored as *informed* only if a picture the agent asked for
showed the task's key information before the success.

The tasks run on [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (SAPIEN 3) with the aloha-agilex
robot: two 6-joint arms with parallel grippers, a fixed head camera and a camera on each wrist. The world runs in
real time: it keeps moving while the agent thinks.

Project page: <https://jixinyan.github.io/coact-page/>

## The five areas

| | area | the robot must |
|---|---|---|
| P1 | Perceive to act | look from somewhere else first: inside, around or closer |
| P2 | Act to perceive | move what hides the answer: open a drawer, lift a lid, take something off |
| P3 | Perceive while acting | watch the manipulation itself: a grasp that slips, a target the hand hides |
| P4 | Look again after acting | look again after its own action changed the scene |
| P5 | Act in a changing world | track things that move by themselves, wait for the moment, then act |

## What is here

- **22 hand-built tasks** (`dapm_bench/tasks/`), 3 to 5 per area, each with an easy and a hard tier and at least
  three validated development seeds per tier (`dapm_bench/seeds/`).
- **A template generator** (`dapm_bench/templates/`, `dapm_bench/core/`): a template is a YAML configuration of an
  area's base class; its instances are generated from seeds, built in the simulator, solved by a generic scripted
  oracle with real arm motion, and checked by deletion and blind tests before release
  (`dapm_bench/validate/`, [docs/r1-pipeline.md](docs/r1-pipeline.md)). Manifests of the released instances are in
  `data/manifests/`.
- **The episode server** (`dapm_bench/sim/server.py`) and **a client for any agent** (`dapm_bench/client.py`,
  [docs/evaluate-your-agent.md](docs/evaluate-your-agent.md), `examples/minimal_agent.py`).
- **The evaluator** (`experiments/compare.py`, `dapm_bench/eval/`): one episode per job, several at once, scored by
  the server's success check, with the informed-success rule.
- **A reference harness** (`dapm_bench/harness/`): [HexaShell](https://github.com/HexaFuture/HexaShell)'s agent,
  unmodified, playing the real-time episodes. The scripted oracles run through it, and so does the single-agent
  baseline (`--methods hexashell`).

Every task satisfies the same rules: exactly one object fits the instruction, the instruction states every
condition the success check tests, no place that may hold the answer starts in a state that singles it out, a
scripted oracle solves every development seed by real arm motion, and the area's deletion test fails (the head
view alone never suffices). [docs/demo-bench.md](docs/demo-bench.md) lists the tasks, their metrics and their known
limits.

## Install

Linux with an NVIDIA GPU (Vulkan for SAPIEN's renderer). Clone, with the HexaShell submodule (not HexaShell's own
submodules, which RoboTwin does not need):

```bash
git clone https://github.com/jixinyan/dapm-bench.git
cd dapm-bench
git submodule update --init third_party/hexashell
BASE_PY=/path/to/python3.11 bash scripts/setup.sh
source scripts/env.sh
```

`scripts/setup.sh` builds two virtual environments outside the checkout (under `$DAPM_WS`, default
`~/.dapm-bench`): the simulator's (`$ROBOTWIN_PY`: RoboTwin's runtime, cuRobo and the assets, through HexaShell's
`setup_robotwin.sh`) and the agents' (`$HEXASHELL_PY`: HexaShell's requirements). Agents that segment pictures use
HexaShell's SAM3 service; see HexaShell's README for its checkpoint and `scripts/sam3_service.sh`.

## Quick start

```bash
source scripts/env.sh
$HEXASHELL_PY -m pytest -q                                        # unit tests, no simulator
HEXA_EGL_DEVICE=0 $ROBOTWIN_PY -m pytest -m sim -q tests/sim/test_pen_into_cup.py   # one simulator test

# a task's scripted oracle, end to end (no model): a row in results/oracle/rows.jsonl
$HEXASHELL_PY experiments/compare.py --tasks pen_into_cup --tiers easy --seeds-per 1 --methods oracle \
    --gpus 0 --parallel 1 --out results/oracle

# your agent on every task, beside the single-agent baseline
$HEXASHELL_PY experiments/compare.py --tasks demo --tiers easy hard --seeds-per 3 --methods mine hexashell \
    --agent "mine=python my_agent.py --socket {socket} --task {task} --seed {seed} --tier {tier} --out {out}" \
    --gpus 0 --parallel 3 --out results/mine --set api_base=URL --set api_key_file=FILE
```

The baseline (and any agent built on the harness) needs an OpenAI-compatible model endpoint, given with
`--set api_base=URL --set api_key_file=FILE`.

## Layout

| path | what |
|---|---|
| `dapm_bench/tasks/` | the hand-built tasks: one RoboTwin task class each, with its `goal`, `check_success` and tiers |
| `dapm_bench/templates/`, `dapm_bench/core/` | templates and the backend-neutral generator, plugins and lints |
| `dapm_bench/backends/robotwin/` | RoboTwin realizers of generated instances |
| `dapm_bench/oracles/` | scripted oracles: per task, and generic primitive cells for templates |
| `dapm_bench/sim/` | the real-time episode server, the world, state logs for replay |
| `dapm_bench/validate/` | seeds, feasibility, deletion and blind checks, the template pipeline |
| `dapm_bench/harness/` | HexaShell's agent on the episode server |
| `dapm_bench/eval/` | per-episode metrics and their statistics |
| `dapm_bench/tools/` | videos, start sheets, 3D scene export for replays |
| `experiments/` | the evaluator (`compare.py`) and the metrics table (`table.py`) |
| `third_party/hexashell` | HexaShell, a submodule pinned at `e0190dd` (never modified) |

## License

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). The simulator assets are RoboTwin's and are downloaded by
the setup, not redistributed here.
