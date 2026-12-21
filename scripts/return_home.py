#!/usr/bin/env python3
"""Safe standalone re-home for both YAM arms after an aborted session.

Recovers from a mid-session motor comms loss (e.g. the wrist-calibrate run
that lost all four CAN chains and left the arms limp). Brings both followers
back to HOME under gravity-compensated smooth motion, then zeroes torque and
closes cleanly.

Self-protecting: setup_for_teleop_recording() checks the CAN interfaces and
initializes the motors BEFORE any motion. If the e-stop is still engaged or
motor power is off, this fails at init with a comms error and NO arm moves.

Uses shutdown() (= return_to_home + close), NOT cleanup() — cleanup() ends in
os._exit(0), the hard exit that skipped the home routine last time.

Run on russet with the workspace clear and a hand on the e-stop:
    uv run python scripts/return_home.py
"""

import sys

from raiden.robot.controller import RobotController


def main() -> int:
    print("=== YAM re-home ===")
    print("Initialising all four arms (checks CAN + energizes motors)...")
    rc = RobotController(
        use_right_leader=True,
        use_left_leader=True,
        use_right_follower=True,
        use_left_follower=True,
    )
    try:
        # Internally runs check_can_interfaces() + initialize_robots().
        # Raises here (no motion) if motors are unpowered / e-stopped.
        rc.setup_for_teleop_recording()
    except Exception as e:
        print(f"\n✗ Motor init failed: {e}")
        print(
            "  Motors are not communicating — check the e-stop is RELEASED "
            "and motor power is ON, then re-run. No arm was moved."
        )
        try:
            rc.close()
        except Exception:
            pass
        return 1

    print("\n✓ Motors live. Moving both arms to HOME (gravity-comp smooth move)...")
    # shutdown() = return_to_home() -> close(). No os._exit, so it completes
    # the move and then zeroes torque on a clean CAN close.
    rc.shutdown()
    print("\n✓ Both arms returned home and closed cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
