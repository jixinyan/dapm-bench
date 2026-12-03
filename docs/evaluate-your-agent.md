# Evaluate your agent on DAPM-Bench

Every task asks the robot to act to get information it then uses in a manipulation: look inside, lift, open,
wait, look again. An agent is any program that connects to the episode server and sends it requests; the
evaluator starts the server and the agent for each episode and scores the server's verdict.

## Run an evaluation

```bash
source scripts/env.sh            # or your own: $ROBOTWIN_PY (simulator), the agent's Python
python experiments/compare.py --methods mine hexashell --tasks demo --tiers easy hard --seeds-per 3 \
    --gpus 0 --parallel 3 --out results/my_agent \
    --agent "mine=python my_agent.py --socket {socket} --task {task} --seed {seed} --tier {tier} --out {out}"
```

- `--tasks`: `demo` (the 22 hand-written tasks), any task name, or a generated variant
  (`T11_fetch_from_closed.drawer_plate`; `pipeline status --tasks all` lists them). Seeds are each tier's
  validated development seeds (`dapm_bench/seeds/<task>.json`).
- `--agent NAME=CMD`: your agent's name (what `--methods` lists) and its command. `{socket}`, `{task}`, `{seed}`,
  `{tier}` and `{out}` (a folder for its records) are filled in per episode. Name several agents to compare them.
- Your agent may write `{out}/metrics.json`, a dict of its own numbers (replies, messages, tokens, ...): they join
  its rows, and a list under `errors` marks them as errored. The server's verdict is always the server's.
- Results: `rows.jsonl` (one line per episode), `summary.md` and `summary.csv` (per task, tier and method).
  A rerun skips the episodes already done.

Each row has `success`, `success_time_s` (simulated seconds), and `informed`: a success counts as informed only if
a picture the agent asked for showed the task's key information before it (`key_seen_s`). A success without it
was a guess; report informed successes.

The built-in methods are a baseline and the oracles: `hexashell`, one HexaShell agent through the benchmark's
harness (`dapm_bench/harness/`; it needs an OpenAI-compatible model endpoint, `--set api_base=URL --set
api_key_file=FILE`), and the scripted `oracle` (privileged poses: every validated seed is solvable by real arm
motion), with `oracle_frozen`, whose privileged facts stay those of its first call.

## The episode

- The world runs in **real time**: it keeps moving while the agent thinks. The time limit is per task and tier
  (`facts["time_limit_s"]`); the episode ends when the goal has held for 0.5 s, or at the limit.
- The instruction (`facts["instruction"]`) states the goal and every condition the success check tests.
- The robot is RoboTwin's aloha-agilex: two 6-joint arms with parallel grippers, a fixed head camera and a
  camera on each wrist.

## The requests

`dapm_bench/client.py` (`BenchClient`) wraps them; `examples/minimal_agent.py` uses each once.

| request | returns |
|---|---|
| `open(task, seed)` | `facts` (instruction, cameras, time limit, step limit) and `start` (the readings) |
| `observe(cams, depth=False, robot_mask=False)` | `images[cam]` (H x W x 3 uint8); with `depth`: `depth[cam]` (m), `cameras[cam]` (`focal`, `focal_y`, `center`, `pose`: the camera's 4 x 4 OpenGL model matrix in the world) |
| `act(action)` | moves both arms to 14 absolute targets (left joints 1-6, left gripper 0 closed .. 1 open, right joints 1-6, right gripper) along a smooth track and returns when they arrive, with the readings |
| `state()` | the readings now |
| `close()` | this agent is done |

Readings (`proprio[arm]`): `joints` (6, rad), `flange` (4 x 4 pose in the world), `gripper` (0 .. 1 opening),
`target` and `grip_command` (what the arm is moving to). Every reply has `status`: `sim_time`, `step`
(0.2 s each), `success`, `over`.

World frame: x to the robot's right, y away from it, z up; the table top is at z = 0.74 m. For inverse
kinematics, HexaShell's arm model (`third_party/hexashell/hexashell/motion`) works on these readings.

Two agents may share one robot: each connection moves only the arms it holds
(`claim(arms=[...])`), and the server merges their commands.

## Rules for agents

- No privileged information: an agent sees the world only through `observe` and `state`.
- Do not guess what you have not seen; the `informed` column shows which successes rest on a look.
