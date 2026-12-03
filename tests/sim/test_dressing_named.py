"""Scene dressing never holds an object of a kind the task's instruction names (a dressing bottle beside "the
bottle" would make two objects fit the instruction)."""

import pytest

from dapm_bench.tasks import DEMO, TIERS
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("task", list(DEMO))
def test_dressing_is_nothing_the_instruction_names(task, tier):
    from dapm_bench.tasks._dressing import named_by

    for _, world in built_seeds(task, tier, want=1):
        env = world.env
        text = env.task_instruction()
        dressed = [a.get_name() for a in getattr(env, "dressing_actors", [])]
        assert not [m for m in dressed if named_by(text, m)], (text, dressed)
