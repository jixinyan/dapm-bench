"""Running HexaShell, unmodified, on the benchmark: its task tables gain our tasks, its prompts a real-time note.

Nothing in HexaShell is edited. :func:`register_bench` adds our tasks to the tables its RoboTwin protocol checks
(in place, before any session is made); :func:`realtime_prompt_dir` writes a copy of its RoboTwin system prompt in
which the world keeps moving while the model thinks. The session classes that use them live in
:mod:`dapm_bench.harness.session` (they import HexaShell's agent side, which only the agent venv has).
"""

from __future__ import annotations

import importlib.util
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).resolve().parent / "prompts"
STEP_S = 0.2


def hexashell_root() -> Path:
    """HexaShell's checkout (its prompts/ and config/ sit beside the package): where ``import hexashell`` finds it,
    else third_party/hexashell next to this package."""
    spec = importlib.util.find_spec("hexashell")
    if spec is not None and spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0]).resolve().parent
    return ROOT / "third_party" / "hexashell"


HEXASHELL = hexashell_root()

#: what replaces HexaShell's "the simulation stands still while you think" in prompts/robotwin/01_rules.md
REALTIME_RULE = ("the world does NOT wait for you: the simulation keeps running while you think, one simulated "
                 "second for every second you spend (see 'Real time' at the end)")
_STILL = re.compile(r"the simulation\s+stands still while you think")


def _words(text: str) -> re.Pattern:
    """A sentence of HexaShell's prompt, matched across its line breaks."""
    return re.compile(r"\s+".join(re.escape(w) for w in text.split()))


#: HexaShell's paused-world advice, each replaced exactly once: (file, sentence, real-time version)
REALTIME_EDITS = (
    ("01_rules.md",
     "Every motion uses steps (one step is one command to the arms; it lasts as long as that motion needs, 0.2 s "
     "of simulated time when nothing moves).",
     "Every motion uses steps (one step is 0.2 s of simulated time)."),
    ("01_rules.md",
     "Thinking, looking and measuring use none: the simulation stands still while you think. The step budget is "
     "generous; the number of replies is the tighter limit, so let each reply's code carry a whole phase of the "
     "work.",
     f"Thinking uses them too: {REALTIME_RULE}, and the step budget counts that time. Time, not the number of "
     "replies, is the tighter limit, so let each reply's code carry a whole phase of the work."),
    ("06_checking.md",
     "Replies are the scarce resource (the prompt says how many there are). A pick and place with checks fits in "
     "two or three replies when each reply's code does a whole phase; the step budget is rarely the limit.",
     "Time is the scarce resource: the world runs on while you think, and the step budget counts that time. A "
     "pick and place with checks fits in two or three replies when each reply's code does a whole phase."),
)


def register_bench(tasks: Sequence[str], dev_seeds: dict[str, list[int]], time_limit_s: dict[str, float]) -> None:
    """Make HexaShell's RoboTwin protocol accept our tasks: task list, seed list and step limits, in place."""
    from hexashell.benches.robotwin import protocol as P

    evals = P.eval_list()["tasks"]
    seeds = P.seed_list()["tasks"]
    for task in tasks:
        evals.setdefault(task, [])
        seeds[task] = {"learn": [int(s) for s in dev_seeds.get(task, [])], "validation": [], "test": []}
        P.STEP_LIMITS[task] = int(math.ceil(float(time_limit_s[task]) / STEP_S - 1e-9))


#: HexaShell's prompt gives RoboTwin's default picture size; the bench's cameras are larger (CAMERA_WH)
RESOLUTION_EDITS = (("320 x 240", "640 x 480"), ("(240, 320, 3)", "(480, 640, 3)"))


def realtime_prompt_dir(out: Path, extra: Mapping[str, Path] | None = None, realtime: bool = True) -> Path:
    """A copy of HexaShell's RoboTwin system prompt for the bench: its picture size, and for real time; ``extra``
    (file name -> source) is copied on top, for an agent built on this harness. ``realtime=False``: the paused
    control, HexaShell's prompt otherwise."""
    target = Path(out).resolve() / "prompts"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(HEXASHELL / "prompts" / "robotwin", target)
    for old, new in RESOLUTION_EDITS:
        n = 0
        for path in target.glob("*.md"):
            text = path.read_text(encoding="utf-8")
            n += text.count(old)
            path.write_text(text.replace(old, new), encoding="utf-8")
        if not n:
            raise RuntimeError(f"expected HexaShell's prompt to say {old!r}")
    if not realtime:
        return _with_extra(target, extra)
    for name, sentence, rt in REALTIME_EDITS:
        path = target / name
        text, n = _words(sentence).subn(rt.replace("\\", "\\\\"), path.read_text(encoding="utf-8"))
        if n != 1:
            raise RuntimeError(f"expected HexaShell's sentence once in {path}, found it {n} times: {sentence!r}")
        path.write_text(text, encoding="utf-8")
    if _STILL.search((target / "01_rules.md").read_text(encoding="utf-8")):
        raise RuntimeError("HexaShell's 'stands still' rule is still in 01_rules.md")
    shutil.copy(PROMPTS / "realtime.md", target / "98_realtime.md")
    return _with_extra(target, extra)


def _with_extra(target: Path, extra: Mapping[str, Path] | None) -> Path:
    for name, src in (extra or {}).items():
        shutil.copy(src, target / name)
    return target
