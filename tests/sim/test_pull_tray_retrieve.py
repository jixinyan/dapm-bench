"""pull_tray_retrieve: the object starts out of straight-down reach on the tray, and the tray can be pulled until
the object is within reach without running into the plate."""

import json

import pytest

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_tray_can_be_pulled_clear_of_the_plate(tier):
    from test_tasks import built_seeds

    for _, world in built_seeds("pull_tray_retrieve", tier, want=2):
        env = world.env
        info = world.oracle()
        assert json.loads(json.dumps(info)) == info
        tray, obj, plate = info["tray"], info["object"], info["plate"]
        assert obj["center"][1] > 0.2 and info["object_tilt_deg"] < 5
        pull = obj["center"][1] - 0.04          # the object to y = 0.04
        assert tray["min"][1] - pull > plate["max"][1] + 0.01
        assert tray["max"][1] < 0.35
