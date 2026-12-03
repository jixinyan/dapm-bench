"""behind_occluders: the row stands, the tiers' gaps, the clue check, and a near miss."""

import numpy as np
import pytest

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_row_stands_with_the_tiers_gaps(tier):
    from test_tasks import built_seeds

    for _, world in built_seeds("behind_occluders", tier, want=2):
        env = world.env
        world.wait_until(1.0)
        row = env.row
        assert all(row.standing(k) for k in range(len(row.books)))
        assert all(row.hidden(k) for k in range(len(row.books)))
        boxes = sorted((env.box(b) for b in row.books), key=lambda b: b["min"][0])
        gaps = [b["min"][0] - a["max"][0] for a, b in zip(boxes, boxes[1:])]
        if tier == "hard":
            assert len(boxes) == 4 and max(gaps) < 0.02, gaps
        else:
            assert len(boxes) == 3 and min(gaps) > 0.05, gaps
        # the item stands right behind its book, inside its slot
        slot = row.slots()[env.slot]
        p = np.asarray(env.item.get_pose().p, float)
        assert slot.region["min"][0] <= p[0] <= slot.region["max"][0]
        assert slot.region["min"][1] - 0.005 <= env.box(env.item)["min"][1] <= slot.region["min"][1] + 0.02


def test_a_fallen_book_is_a_clue():
    from helpers import teleport
    from test_tasks import built_seeds

    for _, world in built_seeds("behind_occluders", "easy", want=1):
        env = world.env
        assert env.passive_ok({}, {}) == (True, "ok")
        book = env.row.books[(env.slot + 1) % len(env.row.books)]
        p = book.actor.get_pose().p
        teleport(book, [float(p[0]), float(p[1]) - 0.2, float(p[2])], [0.7071068, 0.7071068, 0.0, 0.0])
        ok, why = env.passive_ok({}, {})
        assert not ok and why.startswith("clue:")


def test_item_beside_the_plate_is_not_success():
    from helpers import teleport
    from test_tasks import built_seeds

    for _, world in built_seeds("behind_occluders", "easy", want=1):
        env = world.env
        p = env.plate.get_pose().p
        teleport(env.item, [float(p[0]) + 0.16, float(p[1]), float(p[2]) + 0.03])
        world.wait_until(0.6)
        assert env.check_success() is False
