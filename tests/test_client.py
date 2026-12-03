"""dapm_bench.client: an agent's side of the episode server (the wire protocol), against a fake server."""

import socket
import threading

import numpy as np
import pytest

wire = pytest.importorskip("hexashell.benches.wire")

from dapm_bench.client import BenchClient, Refused  # noqa: E402


def _serve(sock, log):
    status = {"sim_time": 0.0, "step": 0, "success": False, "over": False}
    while True:
        try:
            req = wire.recv(sock)
        except wire.WireError:
            return
        op, args = req["op"], req.get("args") or {}
        log.append((op, args))
        if op == "hello":
            reply = {"ok": True, "pid": 1}
        elif op == "open":
            reply = {"ok": True, "facts": {"instruction": "do it", "cameras": ["head"]},
                     "start": {"left": {"joints": np.zeros(6)}}}
        elif op == "act":
            status = {**status, "sim_time": status["sim_time"] + 0.2, "step": status["step"] + 1}
            reply = {"ok": True, "proprio": {"left": {"joints": np.asarray(args["action"])[:6]}}}
        elif op == "observe":
            reply = {"ok": True, "obs": {"images": {c: np.zeros((4, 4, 3), np.uint8) for c in args["cams"]}}}
        elif op == "close":
            wire.send(sock, {"ok": True, "status": status})
            return
        else:
            reply = {"ok": False, "kind": "refused", "error": f"unknown operation {op!r}"}
        reply["status"] = status
        wire.send(sock, reply)


def test_a_client_opens_looks_acts_and_closes():
    a, b = socket.socketpair()
    log = []
    t = threading.Thread(target=_serve, args=(b, log), daemon=True)
    t.start()
    with BenchClient(sock=a) as c:
        facts = c.open("shell_game", 3)
        assert facts["instruction"] == "do it" and c.start["left"]["joints"].shape == (6,)
        assert c.observe(["head"])["images"]["head"].shape == (4, 4, 3)
        proprio = c.act(np.arange(14, dtype=float))
        assert list(proprio["left"]["joints"]) == [0, 1, 2, 3, 4, 5]
        assert c.status["step"] == 1 and not c.over
        with pytest.raises(Refused, match="unknown operation"):
            c.call("dance")
        with pytest.raises(ValueError, match="14"):
            c.act([0.0] * 13)
    t.join(2)
    assert [op for op, _ in log] == ["hello", "open", "observe", "act", "dance", "close"]
    assert log[1][1] == {"task": "shell_game", "seed": 3}


def test_a_client_waits_for_the_server_to_listen(tmp_path):
    """The evaluator starts the agent with the server: the socket may appear a few seconds later."""
    path = tmp_path / "late.sock"
    log = []

    def late_server():
        import time

        time.sleep(0.5)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        listener.listen(1)
        conn, _ = listener.accept()
        _serve(conn, log)
        listener.close()

    t = threading.Thread(target=late_server, daemon=True)
    t.start()
    with BenchClient(path, connect_s=5) as c:
        assert c.status is not None
    t.join(2)
    assert [op for op, _ in log] == ["hello", "close"]
    with pytest.raises(FileNotFoundError):
        BenchClient(tmp_path / "never.sock", connect_s=0.3)
