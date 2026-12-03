"""RealtimeTwin.close frees the closed episode's GPU buffers: RoboTwin's scene objects sit in reference cycles, so
without a collection every build kept about 150 MiB on the card (2026-11-24: 30 builds in one process grew
2.7 -> 6.8 GB; with gc.collect after each close, 242 MiB flat), and a long sim test run or generation ran out
("cannot create buffer")."""

import threading

import pytest

pytest.importorskip("hexashell")


def test_closing_a_world_collects_the_old_episodes_garbage(monkeypatch):
    from dapm_bench.sim import world as W

    calls = []
    monkeypatch.setattr(W.TwinSim, "close", lambda self, clear_cache=True: calls.append(("close", clear_cache)))
    monkeypatch.setattr(W.gc, "collect", lambda *a: calls.append(("collect",)) or 0)
    w = object.__new__(W.RealtimeTwin)
    w._stop, w._thread = threading.Event(), None
    w.close(clear_cache=False)
    assert calls == [("close", False), ("collect",)]
