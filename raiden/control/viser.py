"""Mouse teleoperation from the hardware backend's 3D view (``--control viser``).

Each follower gets a gizmo at its grasp point in the backend's view: drag it and
the arm follows through the SpaceMouse mode's J-PARSE IK
(:meth:`RobotController.start_pose_teleop`). A slider per arm sets its gripper,
and buttons stand in for a foot pedal (start/stop recording, success, failure).

The gizmos, sliders and buttons belong to the backend
(:meth:`HardwareBackend.teleop_pad`), which draws them where its view is, in
this process or in a running sim station's. This module only turns their
state into arm targets, so it runs wherever a backend has a pad:
``rd teleop --sim --control viser``. Raiden's IK frame (base -> link_6) is
registered against the view once per session from the backend's ``grasp_pose``
at a few joint configurations: a fixed transform at the base and an offset at
the tool.
"""

from __future__ import annotations

import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from raiden.control.base import TeleopInterface

SIDES = ("left", "right")


def register_frames(
    fk_ik, grasp_world, rng=None, n: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """``(world_from_ik_base, ik_flange_to_grasp)`` such that
    ``grasp_world(q) = world_from_ik_base @ fk_ik(q) @ ik_flange_to_grasp``.

    Solved over ``n`` joint configurations; the two models' tool frames must
    share their orientation (the YAM's do), so the tool side is a translation.
    Raises when the residual shows the models disagree.
    """
    rng = rng or np.random.default_rng(0)
    qs = []
    for _ in range(n):
        q = rng.uniform(-1.0, 1.0, 6)
        q[1], q[2] = abs(q[1]) + 0.2, abs(q[2]) + 0.2  # shoulder and elbow lifted
        qs.append(q)
    L = [np.asarray(fk_ik(q), dtype=float) for q in qs]
    W = [np.asarray(grasp_world(q), dtype=float) for q in qs]
    R = (
        Rotation.from_matrix([w[:3, :3] @ l_[:3, :3].T for w, l_ in zip(W, L)])
        .mean()
        .as_matrix()
    )
    worst = max(
        np.degrees(
            np.linalg.norm(
                Rotation.from_matrix(R @ l_[:3, :3] @ w[:3, :3].T).as_rotvec()
            )
        )
        for w, l_ in zip(W, L)
    )
    if worst > 0.5:
        raise RuntimeError(
            f"IK and view kinematics disagree by {worst:.2f} deg in orientation"
        )
    # p_w = R p_l + R R_l b + t: linear in (t, b)
    A = np.vstack([np.hstack([np.eye(3), R @ l_[:3, :3]]) for l_ in L])
    y = np.hstack([w[:3, 3] - R @ l_[:3, 3] for w, l_ in zip(W, L)])
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ x - y) ** 2)))
    if rms > 1e-3:
        raise RuntimeError(f"IK and view kinematics disagree by {1e3 * rms:.1f} mm")
    base, tool = np.eye(4), np.eye(4)
    base[:3, :3], base[:3, 3] = R, x[:3]
    tool[:3, 3] = x[3:]
    return base, tool


class ViserInterface(TeleopInterface):
    """Gizmo (mouse) end-effector teleoperation through the backend's teleop pad."""

    #: A target the IK has not got closer to for this long is given up and the
    #: gizmo returns to the arm (out of reach, or blocked by contact).
    GIVE_UP_S = 1.0
    POLL_HZ = 50.0

    def __init__(self):
        self._lock = threading.Lock()
        self._pad = None
        self._frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._goal: dict[str, np.ndarray | None] = {}
        self._reached: dict[str, np.ndarray] = {}
        self._grip: dict[str, float] = {}
        self._dragging: dict[str, bool] = {}
        self._version: dict[str, int] = {}
        self._best: dict[str, tuple[float, float] | None] = {}
        self._counts: dict[str, int] = {}
        self._pending = {k: 0 for k in ("trigger", "success", "failure")}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sides: tuple[str, ...] = ()
        self._rc = None

    @property
    def name(self) -> str:
        return "viser"

    # -- lifecycle ------------------------------------------------------------------
    def setup(self, robot_controller) -> None:
        from raiden.hardware import active

        backend = active()
        pad = backend.teleop_pad()
        if pad is None:
            raise RuntimeError(
                "--control viser needs a 3D view from the hardware backend; run with "
                "--sim (a physical station has none)"
            )
        robot_controller.warmup_spacemouse_ik()
        self._rc = robot_controller
        sides = tuple(
            s
            for s in SIDES
            if getattr(robot_controller, f"follower_{s[0]}") is not None
        )
        for side in sides:
            if side not in self._frames:
                self._frames[side] = register_frames(
                    lambda q, s=side: robot_controller.flange_pose(s, q),
                    lambda q, s=side: backend.grasp_pose(s, q),
                )
        if self._pad is None:
            self._pad, self._sides = pad, sides
            pad.enable(list(sides))
            state = pad.state()
            self._counts = dict(state["events"])
            self._version = {s: state["poses"][s][1] for s in sides}
            self._thread = threading.Thread(
                target=self._poll_pad, name="viser-teleop", daemon=True
            )
            self._thread.start()
        self.resync(robot_controller)

    def start(self, robot_controller) -> None:
        robot_controller.start_pose_teleop(self)

    def stop(self, robot_controller) -> None:
        robot_controller.stop_pose_teleop()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._pad is not None:
            try:
                self._pad.disable()
            except Exception:
                pass

    def resync(self, robot_controller) -> None:
        """Targets and gizmos to where the arms are (each episode starts from rest)."""
        positions = robot_controller.get_joint_positions()
        for side in self._sides:
            q = positions.get(f"follower_{side[0]}")
            if q is None:
                continue
            T = robot_controller.flange_pose(side, q)
            with self._lock:
                self._goal[side], self._reached[side] = T, T
                self._grip[side] = float(q[6])
                self._best[side] = None
            self._show(side, T)
            self._pad.set_grip(side, round(float(q[6]), 2))

    # -- RobotController.start_pose_teleop's source protocol ------------------------
    def goal(self, side: str):
        with self._lock:
            return self._goal.get(side)

    def gripper(self, side: str):
        with self._lock:
            return self._grip.get(side)

    def reached(self, side: str, pose: np.ndarray) -> None:
        with self._lock:
            self._reached[side] = pose

    # -- frames ---------------------------------------------------------------------
    def _to_world(self, side: str, T_ik: np.ndarray) -> np.ndarray:
        base, tool = self._frames[side]
        return base @ T_ik @ tool

    def _to_ik(self, side: str, T_world: np.ndarray) -> np.ndarray:
        base, tool = self._frames[side]
        return np.linalg.inv(base) @ T_world @ np.linalg.inv(tool)

    def _show(self, side: str, T_ik: np.ndarray) -> None:
        self._pad.show(side, self._to_world(side, T_ik))

    def _measured(self, side: str) -> np.ndarray:
        """The arm's link_6 pose (IK frame) from its measured joints."""
        q = self._rc.get_joint_positions()[f"follower_{side[0]}"]
        return self._rc.flange_pose(side, q)

    # -- the pad --------------------------------------------------------------------
    def _poll_pad(self) -> None:
        """Read the pad: dragged gizmos become goals, buttons become events; a
        goal the IK stops getting closer to for GIVE_UP_S is given up.

        Closeness is the position error plus 5 cm per radian of turn; progress
        means 2 mm of it. Near the workspace edge J-PARSE keeps creeping, so the
        arm moving is not progress."""
        while not self._stop.wait(1.0 / self.POLL_HZ):
            try:
                state = self._pad.state()
            except Exception:
                continue
            now = time.monotonic()
            for name in self._pending:
                n = int(state["events"].get(name, 0))
                if n > self._counts.get(name, 0):
                    with self._lock:
                        self._pending[name] += n - self._counts.get(name, 0)
                self._counts[name] = n
            home = int(state["events"].get("home", 0))
            give_up = home > self._counts.get("home", 0)
            self._counts["home"] = home
            for side in self._sides:
                pose, version, dragging = state["poses"][side]
                with self._lock:
                    if version != self._version.get(side):
                        self._version[side] = version
                        self._goal[side] = self._to_ik(side, np.asarray(pose))
                        self._best[side] = None
                    self._dragging[side] = bool(dragging)
                    grip = state["grip"].get(side)
                    if grip is not None:
                        self._grip[side] = float(np.clip(grip, 0.0, 1.0))
                if give_up or self._stalled(side, now):
                    # Where the arm is, not the IK's state (it may press into the table).
                    arm = self._measured(side)
                    # Hold there: the IK restarts from the measured joints with no goal.
                    # Re-targeting the measured pose instead let the arm creep: near a
                    # singularity (e.g. home) J-PARSE never quite reaches a goal, so each
                    # give-up moved the goal with the arm.
                    with self._lock:
                        self._goal[side], self._best[side] = None, None
                    if self._rc is not None:
                        self._rc.resync_pose_teleop(side)
                    self._show(side, arm)

    def _stalled(self, side: str, now: float) -> bool:
        with self._lock:
            goal, reached = self._goal.get(side), self._reached.get(side)
            if goal is None or reached is None or self._dragging.get(side):
                self._best[side] = None
                return False
            turn = np.linalg.norm(
                Rotation.from_matrix(goal[:3, :3] @ reached[:3, :3].T).as_rotvec()
            )
            error = float(np.linalg.norm(goal[:3, 3] - reached[:3, 3]) + 0.05 * turn)
            best = self._best.get(side)
            if error < 0.01 or best is None or error < best[0] - 0.002:
                self._best[side] = (error, now)
                return False
            if now - best[1] < self.GIVE_UP_S:
                return False
            self._best[side] = None
            return True

    def _take(self, name: str) -> bool:
        with self._lock:
            if self._pending[name] > 0:
                self._pending[name] -= 1
                return True
        return False

    # -- the buttons stand in for a foot pedal -----------------------------------------
    def poll(self, robot_controller) -> bool:
        return self._take("trigger")

    def poll_success(self, robot_controller) -> bool:
        return self._take("success")

    def poll_failure(self, robot_controller) -> bool:
        return self._take("failure")

    @property
    def waits_for_button_start(self) -> bool:
        return True

    @property
    def start_button(self) -> str:
        return "Trigger (in the 3D view's Teleop panel)"

    @property
    def supports_verdict_button(self) -> bool:
        return True

    @property
    def verdict_buttons(self) -> tuple[str, str]:
        return ("Success", "Failure")

    @property
    def banner(self) -> str:
        return (
            "\n" + "=" * 60 + "\n"
            "  MOUSE TELEOPERATION ACTIVE (viser)\n" + "=" * 60 + "\n\n"
            "  In the 3D view: drag the gizmos; the sliders work the grippers\n"
            "  Press Ctrl+C to stop\n\n" + "=" * 60 + "\n"
        )
