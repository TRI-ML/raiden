"""Tests for raiden.tactile.opentac.sensors without boards or OpenTac.

WHY THIS EXISTS: rd record talks to the tactile sidecar over a line-based JSON
protocol. A fake sidecar that answers like the real one checks the client side of
that protocol (startup, episode start and stop, zero, stream, shutdown, and a
sidecar that dies) and tactile.json loading, so a protocol change on either side
fails here rather than on the rig.

Run with::

    uv run pytest tests/tactile/test_opentac_sensors.py
"""

import json
import textwrap

import pytest

from raiden.tactile.base import TactileError
from raiden.tactile.opentac import sensors as client

FAKE_SIDECAR = textwrap.dedent(
    """
    import json, sys

    def reply(obj):
        print(json.dumps(obj), flush=True)

    cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
    names = list(cfg["sensors"])
    if cfg.get("die"):
        sys.exit("fake sidecar: no boards")
    reply({"event": "ready",
           "sensors": {n: {"board": "fake", "skin": "0000ABCD", "n_taxels": 4} for n in names},
           "geometry": {n: [[0, 0], [1, 0], [0, 1], [1, 1]] for n in names}})
    reply({"event": "live", "t": 0.0, "sensors": {n: [0, 0, 0, 0] for n in names}})
    for line in sys.stdin:
        cmd = json.loads(line)["cmd"]
        if cmd == "start":
            reply({"ok": True, "baseline": {n: {"frames": 30} for n in names}})
        elif cmd == "stop":
            reply({"ok": True, "sensors": {n: {"frames": 100, "hz": 200.0} for n in names}})
        elif cmd == "zero":
            reply({"ok": True, "baselines": {n: [1.0, 2.0, 3.0, 4.0] for n in names}})
        elif cmd == "stream":
            reply({"ok": True, "streaming": True})
        elif cmd == "quit":
            reply({"ok": True})
            break
    """
)


@pytest.fixture
def fake_sidecar(tmp_path, monkeypatch):
    """Point the client at the fake sidecar; OpenTac need not be installed."""
    script = tmp_path / "fake_sidecar.py"
    script.write_text(FAKE_SIDECAR)
    monkeypatch.setattr(client, "_SIDECAR", script)
    monkeypatch.setattr(client, "_require_opentac", lambda: None)

    def write_config(**extra):
        path = tmp_path / "tactile.json"
        cfg = {"sensors": {"left_a": "/dev/null", "right_a": "/dev/null"}, **extra}
        path.write_text(json.dumps(cfg))
        return cfg, str(path)

    return write_config


def test_session_round_trip(fake_sidecar, tmp_path):
    cfg, path = fake_sidecar()
    live = []
    sidecar = client.OpenTacSensors(cfg, path)
    sidecar.live_callback = live.append
    sidecar.open()
    try:
        assert set(sidecar.sensors) == {"left_a", "right_a"}
        assert sidecar.sensors["left_a"]["n_taxels"] == 4
        assert len(sidecar.geometry["right_a"]) == 4

        started = sidecar.start_episode(tmp_path / "episode")
        assert started["ok"]
        stopped = sidecar.stop_episode()
        assert stopped["sensors"]["left_a"]["frames"] == 100

        assert sidecar.zero()["right_a"] == [1.0, 2.0, 3.0, 4.0]
        sidecar.set_streaming(True)
    finally:
        sidecar.close()
    assert sidecar._proc is None
    assert live and live[0]["event"] == "live"  # events reach the callback


def test_a_late_reply_is_not_read_as_the_next_one(fake_sidecar):
    cfg, path = fake_sidecar()
    sidecar = client.OpenTacSensors(cfg, path)
    sidecar.open()
    try:
        # the reply to a request that timed out, arriving after the timeout
        late = {"ok": True, "baselines": {"left_a": [9.0] * 4, "right_a": [9.0] * 4}}
        sidecar._replies.put(late)
        assert sidecar.zero()["right_a"] == [1.0, 2.0, 3.0, 4.0]
    finally:
        sidecar.close()


def test_sidecar_that_exits_raises(fake_sidecar):
    cfg, path = fake_sidecar(die=True)
    sidecar = client.OpenTacSensors(cfg, path)
    with pytest.raises(TactileError, match="exited"):
        sidecar.open()
    sidecar.close()


def test_missing_opentac_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(client.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(TactileError, match="opentac extra"):
        client._require_opentac()
