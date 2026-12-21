"""SpaceMouse teleop compiles its IK in open(), before any arm's motors start
(compiling holds the GIL long enough for the CAN watchdog to fire; TRI-ML/raiden#5)."""

from types import SimpleNamespace

from raiden.control import spacemouse as sm
from raiden.robot import controller as ctl


def test_ik_is_compiled_in_open_and_reused_per_episode(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ctl, "_setup_pyroki", lambda dt: calls.append(dt) or ("robot", 6, "step")
    )
    monkeypatch.setattr(sm, "try_open_footpedal", lambda: None)
    iface = sm.SpaceMouseInterface()
    iface.open()
    try:
        assert len(calls) == 2  # both arms, before any RobotController exists

        both = SimpleNamespace(follower_r=object(), follower_l=object())
        ctl.RobotController.warmup_spacemouse_ik(both, compiled=iface._ik)
        assert set(both._prewarmed_ik) == {"right", "left"}

        left = SimpleNamespace(follower_r=None, follower_l=object())
        ctl.RobotController.warmup_spacemouse_ik(left, compiled=iface._ik)
        assert set(left._prewarmed_ik) == {"left"}
        assert len(calls) == 2  # nothing compiled once the arms are up
    finally:
        iface.close()


def test_warmup_still_compiles_without_a_compiled_ik(monkeypatch):
    # e.g. the calibration pose recorder sets the interface up without open()
    calls = []
    monkeypatch.setattr(
        ctl, "_setup_pyroki", lambda dt: calls.append(dt) or ("robot", 6, "step")
    )
    left = SimpleNamespace(follower_r=None, follower_l=object())
    ctl.RobotController.warmup_spacemouse_ik(left)
    assert len(calls) == 1 and set(left._prewarmed_ik) == {"left"}
