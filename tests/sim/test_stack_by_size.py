"""stack_by_size: the boxes are out of every start camera's picture; only biggest-at-the-bottom counts."""

import pytest

from helpers import teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_boxes_unseen_at_start(tier):
    from dapm_bench.validate.visibility import visible_pixels

    for _, world in built_seeds("stack_by_size", tier, want=2):
        env = world.env
        px = visible_pixels(world, ["head", "left_wrist", "right_wrist"], env.key_entity_ids())
        assert max(px.values()) == 0, px
        sizes = [env.box(b)["max"][2] - env.box(b)["min"][2] for b in env.boxes]
        assert env.scales == list(env.SCALES[tier])
        assert len(sizes) == 3


def test_wrong_order_is_not_success():
    for _, world in built_seeds("stack_by_size", "easy", want=1):
        env = world.env
        small, mid, big = env.boxes
        for upper, lower in ((mid, small), (big, mid)):          # smallest at the bottom
            lo, up = env.box(lower), env.box(upper)
            dz = float(upper.get_pose().p[2]) - up["min"][2]
            c = lo["center"]
            teleport(upper, [c[0], c[1], lo["max"][2] + dz + 0.003])
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_instruction_says_where_the_boxes_stand_not_where_to_stack_them(tier):
    # check_success asks for the stack anywhere on the table: the side is where the boxes are, not a goal
    for _, world in built_seeds("stack_by_size", tier, want=1):
        assert world.env.task_instruction().startswith("Three boxes stand on the right of the table. Stack them,")
