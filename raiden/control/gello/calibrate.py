"""ROM-sweep calibration for passive GELLO leaders.

Ported from the trusted ``yam-gello-dev`` ``scripts/generate_yam_config.py``
(NOT the naive public ``gello_get_offset.py``). The flow:

1. Capture an **averaged home reading** while the operator holds the GELLO at the
   follower home pose.
2. **Sweep** every joint through its full range while we track per-joint min/max
   (a live terminal table) until the operator presses Enter.
3. **Grid-snap offsets** from the averaged home (multiples of π/2 under
   ``q = sign * (raw - offset)``).
4. **Validate signs** (warn-only) against the known YAM joint limits using the swept
   range — this catches a flipped motor (the joint-3 bug) without guessing signs.
5. **Capture gripper** open/close from explicit release/squeeze cues.

Signs are NOT auto-detected: the operator supplies ``--joint-signs`` and the sweep
*checks* them. The result is written as a per-device config (``<nickname>.json``);
optionally the device is assigned to a role in the teleop role map.

See ADR 0002.
"""

import contextlib
import select
import sys
import termios
import time
import tty
from typing import List, Optional, Sequence, Tuple

import numpy as np

from raiden.control.gello.interface import (
    GelloDeviceConfig,
    _DEFAULT_GRIPPER_CONFIG,
    _DEFAULT_JOINT_IDS,
    _DEFAULT_JOINT_SIGNS,
    save_device_config,
    set_role,
)

# YAM follower joint limits (radians), used to validate user-supplied joint signs
# against the swept range. Index order matches arm joints 1-6. Ported verbatim from
# yam-gello-dev (sourced from i2rt_yam/yam.xml).
YAM_JOINT_LIMITS: Tuple[Tuple[float, float], ...] = (
    (-2.61799, 3.05433),  # joint1 (asymmetric)
    (0.0, 3.66519),  # joint2 (one-sided, home at min edge)
    (0.0, 3.66519),  # joint3 (one-sided, home at min edge)
    (-1.5708, 1.5708),  # joint4 (symmetric)
    (-1.5708, 1.5708),  # joint5 (symmetric)
    (-2.0944, 2.0944),  # joint6 (symmetric)
)

# 0-indexed arm joints whose limits are symmetric about home. Both signs fit the
# swept range equally, so sign validation skips them; --joint-signs is authoritative.
SYMMETRIC_JOINTS: Tuple[int, ...] = (3, 4, 5)

# Minimum fraction of a joint's known limit span the sweep must cover before its sign
# is validated; below this the sweep is too partial to judge.
MIN_SWEEP_COVERAGE: float = 0.7

# Curated pool of starter Pokémon names for auto-assigning GELLO nicknames.
STARTER_POKEMON: List[str] = [
    "bulbasaur",
    "charmander",
    "squirtle",
    "chikorita",
    "cyndaquil",
    "totodile",
    "treecko",
    "torchic",
    "mudkip",
    "turtwig",
    "chimchar",
    "piplup",
    "snivy",
    "tepig",
    "oshawott",
    "chespin",
    "fennekin",
    "froakie",
    "rowlet",
    "litten",
    "popplio",
    "grookey",
    "scorbunny",
    "sobble",
    "sprigatito",
    "fuecoco",
    "quaxly",
    "pikachu",
    "eevee",
    "mew",
]


def pick_nickname(index: int) -> str:
    """Return a deterministic-but-varied nickname from the starter pool.

    Avoids Math.random/Date; callers vary `index` (e.g. by attempt count) to
    re-roll. Wraps around the pool.
    """
    return STARTER_POKEMON[index % len(STARTER_POKEMON)]


# ---------------------------------------------------------------------------
# Offset computation + sign validation (ported from generate_yam_config.py)
# ---------------------------------------------------------------------------


def compute_joint_offsets(
    raw_joints: np.ndarray,
    start_joints: Sequence[float],
    joint_signs: Sequence[float],
) -> List[float]:
    """Grid-snap the per-joint offset that maps raw → start_joints.

    For each joint, find offset (multiple of π/2 in [-8π, 8π]) minimising
    ``|sign * (raw - offset) - start|`` — the inverse of the read formula
    ``calibrated = (raw - offset) * sign``. Snapping tolerates ~±π/4 of posing error.
    """
    offsets: List[float] = []
    for i, start_i in enumerate(start_joints):
        sign_i = joint_signs[i]
        best_offset = 0.0
        best_error = 1e9
        for offset in np.linspace(-8 * np.pi, 8 * np.pi, 8 * 4 + 1):
            joint_i = sign_i * (raw_joints[i] - offset)
            error = abs(joint_i - start_i)
            if error < best_error:
                best_error = error
                best_offset = float(offset)
        offsets.append(best_offset)
    return offsets


def _fit_to_limits(q_lo: float, q_hi: float, q_min: float, q_max: float) -> float:
    """Mismatch score for a calibrated range vs. known limits (lower = better fit)."""
    overshoot = max(0.0, q_min - q_lo) + max(0.0, q_hi - q_max)
    alignment = abs(q_lo - q_min) + abs(q_hi - q_max)
    return overshoot + alignment


def validate_signs(
    raw_min: np.ndarray,
    raw_max: np.ndarray,
    offsets: Sequence[float],
    joint_signs: Sequence[float],
    num_robot_joints: int,
    limits: Tuple[Tuple[float, float], ...] = YAM_JOINT_LIMITS,
) -> List[str]:
    """Sanity-check supplied joint signs against the swept range and YAM limits.

    Warn-only: never mutates signs. For each non-symmetric joint with enough sweep
    coverage, compares how well the calibrated range ``q = sign*(raw - offset)`` fits
    the known follower limits under the given sign vs. the opposite sign. If the
    opposite sign fits clearly better, the joint's sign likely needs flipping (the
    joint-3 bug). Symmetric and under-swept joints are skipped. Returns human-readable
    warning/skip-note strings.
    """
    messages: List[str] = []
    for i in range(num_robot_joints):
        if i in SYMMETRIC_JOINTS:
            messages.append(
                f"joint{i + 1}: sign not validated (symmetric limits) — verify by moving it."
            )
            continue

        q_min_known, q_max_known = limits[i]
        known_span = q_max_known - q_min_known
        coverage = (raw_max[i] - raw_min[i]) / known_span if known_span > 0 else 0.0
        if coverage < MIN_SWEEP_COVERAGE:
            messages.append(
                f"joint{i + 1}: sign not validated (swept only {coverage * 100:.0f}% of range)."
            )
            continue

        off = offsets[i]
        fits = {}
        for s in (joint_signs[i], -joint_signs[i]):
            edges = [s * (raw_min[i] - off), s * (raw_max[i] - off)]
            fits[s] = _fit_to_limits(min(edges), max(edges), q_min_known, q_max_known)
        given_fit = fits[joint_signs[i]]
        flipped_fit = fits[-joint_signs[i]]
        # Flag only a clear improvement, to avoid noise on near-symmetric sweeps.
        if flipped_fit < given_fit - 0.5:
            messages.append(
                f"joint{i + 1}: sign {int(joint_signs[i]):+d} looks FLIPPED — the "
                f"swept range fits better with sign {int(-joint_signs[i]):+d} "
                f"(fit {flipped_fit:.2f} vs {given_fit:.2f}). Re-run with this joint's "
                "--joint-signs entry flipped."
            )
    return messages


# ---------------------------------------------------------------------------
# Interactive ROM sweep + gripper capture
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _cbreak_terminal():
    """Put stdin in cbreak mode so single keypresses can be polled without Enter."""
    if not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _enter_pressed() -> bool:
    """Non-blocking check for an Enter keypress on stdin (requires cbreak mode)."""
    if not sys.stdin.isatty():
        return False
    dr, _, _ = select.select([sys.stdin], [], [], 0)
    if not dr:
        return False
    ch = sys.stdin.read(1)
    return ch in ("\r", "\n")


def _read_average(driver, samples: int = 20) -> np.ndarray:
    """Read joint angles (radians) several times and return the mean per joint."""
    acc = []
    for _ in range(samples):
        acc.append(driver.get_joints())
        time.sleep(0.005)
    return np.mean(np.asarray(acc), axis=0)


def record_ranges_of_motion(
    driver, num_robot_joints: int, gripper: bool, hz: float = 30.0
) -> dict:
    """Capture an averaged home reading, then track per-joint min/max during a sweep.

    Returns ``{"raw_home", "raw_min", "raw_max"}`` (numpy arrays over all servos,
    arm joints then gripper). Ported from yam-gello-dev.
    """
    for _ in range(10):  # warm up the background reader
        driver.get_joints()

    input("Hold the GELLO in its reference (home) pose, then press Enter...")
    raw_home = _read_average(driver)
    print(f"Reference pose captured: {[f'{x:.3f}' for x in raw_home]}\n")

    n_total = num_robot_joints + (1 if gripper else 0)
    raw_min = raw_home.copy()
    raw_max = raw_home.copy()

    print(
        "Now move EACH arm joint slowly through its full range of motion.\n"
        "Sweep one joint at a time to its limits, then the next.\n"
        "Press Enter when every joint has been fully exercised.\n"
    )

    period = 1.0 / max(hz, 1e-3)
    printed_lines = 0
    with _cbreak_terminal():
        while True:
            cur = driver.get_joints()
            raw_min = np.minimum(raw_min, cur)
            raw_max = np.maximum(raw_max, cur)

            if printed_lines:
                sys.stdout.write(f"\033[{printed_lines}A")
            lines = [
                f"{'JOINT':<8} | {'MIN(deg)':>9} | {'POS(deg)':>9} | {'MAX(deg)':>9} | {'SPAN(deg)':>9}"
            ]
            for i in range(n_total):
                label = "gripper" if (gripper and i == n_total - 1) else f"joint{i + 1}"
                lines.append(
                    f"{label:<8} | {np.rad2deg(raw_min[i]):>9.1f} | "
                    f"{np.rad2deg(cur[i]):>9.1f} | {np.rad2deg(raw_max[i]):>9.1f} | "
                    f"{np.rad2deg(raw_max[i] - raw_min[i]):>9.1f}"
                )
            sys.stdout.write("\n".join(f"\033[K{ln}" for ln in lines) + "\n")
            sys.stdout.flush()
            printed_lines = len(lines)

            if _enter_pressed():
                break
            time.sleep(period)

    print()
    return {"raw_home": raw_home, "raw_min": raw_min, "raw_max": raw_max}


def capture_gripper_open_close(driver) -> Tuple[float, float]:
    """Capture gripper open/close angles (degrees) from explicit release/squeeze cues."""
    input("Fully RELEASE the gripper trigger (open), then press Enter...")
    open_deg = float(np.rad2deg(_read_average(driver)[-1]))
    input("Fully SQUEEZE the gripper trigger (closed), then press Enter...")
    close_deg = float(np.rad2deg(_read_average(driver)[-1]))
    return open_deg, close_deg


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def calibrate_gello(
    port: str,
    nickname: str,
    baudrate: int,
    start_joints: Sequence[float] = (0, 0, 0, 0, 0, 0),
    joint_signs: Sequence[float] = tuple(_DEFAULT_JOINT_SIGNS),
    joint_ids: Sequence[int] = tuple(_DEFAULT_JOINT_IDS),
    gripper: bool = True,
    gripper_servo_id: Optional[int] = None,
    side: Optional[str] = None,
) -> GelloDeviceConfig:
    """Run ROM-sweep calibration and save the device config.

    Captures a home reading + range-of-motion sweep, grid-snaps offsets, validates
    the supplied signs (warn-only), captures the gripper range, and writes
    ``<nickname>.json``. ``joint_signs`` is authoritative (written as-is); the sweep
    only *checks* it. If ``side`` is given, also assigns that role in the teleop map.

    The saved ``gripper_config`` is ``[id, open_deg, close_deg]`` — raiden's driver
    normalizes a squeeze (toward close_deg) to 1.0, which the follower maps to closed.
    """
    from raiden.control.gello.driver import _DynamixelDriver

    gripper_servo_id = gripper_servo_id or int(_DEFAULT_GRIPPER_CONFIG[0])
    num_robot_joints = len(joint_ids)
    all_ids = list(joint_ids) + ([gripper_servo_id] if gripper else [])

    print(f"Connecting to GELLO '{nickname}' on {port} @ {baudrate} ...")
    driver = _DynamixelDriver(all_ids, port=port, baudrate=baudrate)
    try:
        sweep = record_ranges_of_motion(driver, num_robot_joints, gripper)
        offsets = compute_joint_offsets(
            sweep["raw_home"][:num_robot_joints], start_joints, joint_signs
        )
        gripper_open_close = capture_gripper_open_close(driver) if gripper else None
        warnings = validate_signs(
            sweep["raw_min"], sweep["raw_max"], offsets, joint_signs, num_robot_joints
        )
    finally:
        driver.close()

    print("\n=== Calibration result ===")
    print(f"   Offsets (rad): {[f'{x:.5f}' for x in offsets]}")
    print(f"   Signs:         {list(joint_signs)}")
    if gripper_open_close is not None:
        print(
            f"   Gripper:       open={gripper_open_close[0]:.1f}°, "
            f"close={gripper_open_close[1]:.1f}°"
        )
    if warnings:
        print("\n   Sign checks:")
        for msg in warnings:
            print(f"     - {msg}")
    print(
        "\nNOTE: Verify joint directions in teleop before real use. A backwards joint "
        "means\n      its --joint-signs entry should be flipped (re-run calibration)."
    )

    if gripper_open_close is not None:
        gripper_config = [
            gripper_servo_id,
            gripper_open_close[0],
            gripper_open_close[1],
        ]
    else:
        gripper_config = list(_DEFAULT_GRIPPER_CONFIG)

    cfg = GelloDeviceConfig(
        {
            "nickname": nickname,
            "port": port,
            "baudrate": baudrate,
            "joint_ids": list(joint_ids),
            "joint_offsets": [round(o, 5) for o in offsets],
            "joint_signs": list(joint_signs),
            "gripper_config": gripper_config,
        }
    )
    path = save_device_config(cfg)
    print(f"\n✓ Saved GELLO config → {path}")

    if side is not None:
        set_role(side, nickname)
        print(f"✓ Assigned role '{side}' → '{nickname}' in the teleop map")

    return cfg
