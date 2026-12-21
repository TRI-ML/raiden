"""Read-only Dynamixel driver for passive GELLO leader arms.

Ported (read path only) from the gello-yam-teleop reference implementation
(``gello_software/gello/dynamixel/driver.py`` and ``robots/dynamixel.py``). A
passive GELLO is never commanded — torque is disabled and we only read joint
positions — so all write/torque-control machinery from the original is dropped.

``dynamixel_sdk`` is imported lazily inside :meth:`_DynamixelDriver._connect`, so
this module imports fine without the ``gello`` extra installed; the dependency is
only needed when actually talking to hardware.

Conversion: raw servo ticks → radians is ``ticks / 2048 * pi``. The wrapper then
applies ``(raw - offset) * sign`` per joint and normalises the gripper servo to
``[0, 1]`` via ``gripper_config = [servo_id, open_deg, close_deg]``.
"""

import time
from threading import Event, Lock, Thread
from typing import Optional, Sequence, Tuple

import numpy as np

# Dynamixel control-table addresses (Protocol 2.0, X-series).
_ADDR_TORQUE_ENABLE = 64
_ADDR_PRESENT_POSITION = 132
_LEN_PRESENT_POSITION = 4
_TORQUE_DISABLE = 0


class _DynamixelDriver:
    """Minimal background-reading Dynamixel driver (positions only).

    Opens the serial port, disables torque on every servo (passive leader), and
    spins a background thread that bulk-reads present position at ~1 kHz. Call
    :meth:`get_joints` for the latest positions in radians.
    """

    def __init__(
        self,
        ids: Sequence[int],
        port: str = "/dev/ttyUSB0",
        baudrate: int = 57600,
    ):
        self._ids = list(ids)
        self._port = port
        self._baudrate = baudrate
        self._joint_angles: Optional[np.ndarray] = None
        self._lock = Lock()
        self._stop_thread = Event()
        self._connect()

    def _connect(self) -> None:
        # Lazy import: only required when actually opening hardware.
        from dynamixel_sdk.group_sync_read import GroupSyncRead
        from dynamixel_sdk.packet_handler import PacketHandler
        from dynamixel_sdk.port_handler import PortHandler

        self._port_handler = PortHandler(self._port)
        self._packet_handler = PacketHandler(2.0)
        self._group_sync_read = GroupSyncRead(
            self._port_handler,
            self._packet_handler,
            _ADDR_PRESENT_POSITION,
            _LEN_PRESENT_POSITION,
        )

        if not self._port_handler.openPort():
            raise RuntimeError(f"Failed to open GELLO port {self._port}")
        if not self._port_handler.setBaudRate(self._baudrate):
            raise RuntimeError(f"Failed to set GELLO baudrate {self._baudrate}")

        for dxl_id in self._ids:
            if not self._group_sync_read.addParam(dxl_id):
                raise RuntimeError(
                    f"Failed to add GELLO servo id {dxl_id} to read group"
                )

        # Passive leader: make sure torque is off so the operator can backdrive it.
        self._disable_torque()

        self._reading_thread = Thread(target=self._read_loop, daemon=True)
        self._reading_thread.start()

    def _disable_torque(self) -> None:
        from dynamixel_sdk.robotis_def import COMM_SUCCESS

        with self._lock:
            for dxl_id in self._ids:
                comm, err = self._packet_handler.write1ByteTxRx(
                    self._port_handler, dxl_id, _ADDR_TORQUE_ENABLE, _TORQUE_DISABLE
                )
                if comm != COMM_SUCCESS or err != 0:
                    raise RuntimeError(
                        f"Failed to disable torque on GELLO servo id {dxl_id}"
                    )

    def _read_loop(self) -> None:
        from dynamixel_sdk.robotis_def import COMM_SUCCESS

        while not self._stop_thread.is_set():
            time.sleep(0.001)
            with self._lock:
                angles = np.zeros(len(self._ids), dtype=int)
                if self._group_sync_read.txRxPacket() != COMM_SUCCESS:
                    # Transient bus error — keep the last good reading and retry.
                    continue
                ok = True
                for i, dxl_id in enumerate(self._ids):
                    if not self._group_sync_read.isAvailable(
                        dxl_id, _ADDR_PRESENT_POSITION, _LEN_PRESENT_POSITION
                    ):
                        ok = False
                        break
                    raw = self._group_sync_read.getData(
                        dxl_id, _ADDR_PRESENT_POSITION, _LEN_PRESENT_POSITION
                    )
                    if raw > 0x7FFFFFFF:  # 32-bit two's-complement sign fix
                        raw -= 0x100000000
                    angles[i] = raw
                if ok:
                    self._joint_angles = angles

    def get_joints(self) -> np.ndarray:
        """Latest joint angles in radians (blocks until the first reading)."""
        while self._joint_angles is None:
            time.sleep(0.01)
        return self._joint_angles.copy() / 2048.0 * np.pi

    def close(self) -> None:
        self._stop_thread.set()
        if hasattr(self, "_reading_thread"):
            self._reading_thread.join(timeout=1.0)
        if hasattr(self, "_port_handler"):
            self._port_handler.closePort()


class _FakeDynamixelDriver:
    """Stand-in driver for development without hardware — reads all zeros."""

    def __init__(self, ids: Sequence[int]):
        self._joint_angles = np.zeros(len(ids), dtype=float)

    def get_joints(self) -> np.ndarray:
        return self._joint_angles.copy()

    def close(self) -> None:
        pass


class GelloDynamixelArm:
    """Read-only GELLO arm: raw servo ticks → calibrated joints + normalised gripper.

    Returns a ``(num_dofs,)`` vector from :meth:`get_joint_state`: 6 arm joints in
    radians (``(raw - offset) * sign``) followed, when ``gripper_config`` is set, by
    one normalised gripper value in ``[0, 1]`` (0 = open, 1 = closed). Exponential
    smoothing (``alpha``) matches the reference implementation.
    """

    def __init__(
        self,
        joint_ids: Sequence[int],
        joint_offsets: Sequence[float],
        joint_signs: Sequence[float],
        port: str,
        baudrate: int,
        gripper_config: Optional[Tuple[int, float, float]] = None,
        real: bool = True,
        alpha: float = 0.99,
    ):
        ids = tuple(joint_ids)
        offsets = tuple(joint_offsets)
        signs = tuple(joint_signs)

        self.gripper_open_close: Optional[Tuple[float, float]]
        if gripper_config is not None:
            ids = ids + (gripper_config[0],)
            offsets = offsets + (0.0,)
            signs = signs + (1.0,)
            self.gripper_open_close = (
                gripper_config[1] * np.pi / 180,
                gripper_config[2] * np.pi / 180,
            )
        else:
            self.gripper_open_close = None

        self._joint_ids = ids
        self._joint_offsets = np.array(offsets, dtype=float)
        self._joint_signs = np.array(signs, dtype=float)
        assert (
            len(self._joint_ids) == len(self._joint_offsets) == len(self._joint_signs)
        )
        assert np.all(np.abs(self._joint_signs) == 1), (
            f"joint_signs: {self._joint_signs}"
        )

        if real:
            self._driver = _DynamixelDriver(ids, port=port, baudrate=baudrate)
        else:
            self._driver = _FakeDynamixelDriver(ids)
        self._alpha = alpha
        self._last_pos: Optional[np.ndarray] = None

    def num_dofs(self) -> int:
        return len(self._joint_ids)

    def recenter_to_home(self, home_arm: Sequence[float]) -> None:
        """Snap each arm joint's offset by whole turns so the *current* reading maps
        to ``home_arm`` (the follower home pose, radians).

        A Dynamixel reports absolute position modulo one turn, so between sessions /
        replugs a joint can read its home as either edge of the 0..2π seam — making a
        calibrated value land a full ±2π (or, per joint geometry, the nearest whole
        turn) away. With the operator holding the GELLO at home, we adjust the offset
        by ``2π·round((current − home)/2π)`` so home reads as home again. Only whole
        turns are applied, so a genuine half-turn miscalibration is left visible (it
        will not silently snap to the wrong place). Ported from yam-gello-dev's
        ``DynamixelRobot`` start_joints re-correction.
        """
        home = np.asarray(home_arm, dtype=float)
        n = len(self._joint_ids) - (1 if self.gripper_open_close is not None else 0)
        assert len(home) == n, f"home_arm must have {n} arm joints"
        # Read the current calibrated arm value (bypass smoothing for a clean sample).
        self._last_pos = None
        cur = ((self._driver.get_joints() - self._joint_offsets) * self._joint_signs)[
            :n
        ]
        for i in range(n):
            turns = np.round((cur[i] - home[i]) / (2 * np.pi))
            if turns != 0:
                # q = (raw - offset) * sign ⇒ shifting q by -2π·turns needs
                # offset += sign * 2π·turns (sign == ±1).
                self._joint_offsets[i] += self._joint_signs[i] * 2 * np.pi * turns
        self._last_pos = None  # drop the pre-recenter smoothing state

    def get_joint_state(self) -> np.ndarray:
        """Calibrated joint vector: arm joints (rad) + optional gripper in [0, 1]."""
        pos = (self._driver.get_joints() - self._joint_offsets) * self._joint_signs

        if self.gripper_open_close is not None:
            g = (pos[-1] - self.gripper_open_close[0]) / (
                self.gripper_open_close[1] - self.gripper_open_close[0]
            )
            pos[-1] = min(max(0.0, g), 1.0)

        if self._last_pos is None:
            self._last_pos = pos
        else:
            pos = self._last_pos * (1 - self._alpha) + pos * self._alpha
            self._last_pos = pos
        return pos

    def get_arm_and_gripper(self) -> Tuple[np.ndarray, float]:
        """Return (arm_q[6] radians, gripper in [0, 1]).

        Gripper defaults to ``0.0`` (open) when no ``gripper_config`` is set.
        """
        state = self.get_joint_state()
        if self.gripper_open_close is not None:
            return state[:-1], float(state[-1])
        return state, 0.0

    def close(self) -> None:
        self._driver.close()
