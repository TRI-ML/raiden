# Controllers

A controller is the input device that drives the follower arms. Pick one with
`--control` on `rd teleop` and `rd record` (`rd record_calibration_poses` takes
`leader` or `spacemouse`); every other command is the same whichever you use.

--8<-- "assets/fig/controllers.svg"

*Leader arms feed joint positions straight through; the SpaceMouse and VR go through IK.*

| `--control` | Device | Arms follow | Extra | Page |
|---|---|---|---|---|
| `leader` (default) | YAM teaching handles, one per follower | Joint positions | — | [Leader arms](leader.md) |
| `spacemouse` | 3Dconnexion SpaceMouse, one per follower | End-effector velocity (IK) | — | [SpaceMouse](spacemouse.md) |
| `vr` | VR hand controllers (Meta Quest over USB) | End-effector pose (IK) | `quest` | [VR](vr.md) |

Install a controller's extra with the rest of your hardware's, e.g.
`uv tool install -e ".[zed,quest]"` (see [Installation](../installation/index.md#install-rd)).
Controllers with an extra are only loaded when you select them.

All of them work bimanually or with one arm (`--arms single`, the left arm).

## Controls while recording

| | Leader arms | SpaceMouse | VR |
|---|---|---|---|
| Start / stop a take | Button on any leader arm | Enter | A (right) |
| Mark success | Top leader button | Middle pedal | X (left) |
| Mark failure | Bottom leader button | Right pedal | Y (left) |
| Gripper | Leader trigger | Puck buttons (0 closes, 1 opens) | Trigger, while gripping |

With every controller, the left foot pedal (if connected) starts a take, and while
recording it is the [soft e-stop](../safety.md#soft-e-stop): the arms hold for 5 s,
then return home and the session ends. **Ctrl-C** triggers the same soft stop at any
time, recording or not: teleoperation stops, the arms hold their positions for 5 s,
return home, and the program exits. Only the separate
[hard e-stop](../safety.md#hard-e-stop) cuts power to the arms.
At the verdict prompt, **Enter** marks success and **f** failure with any controller.
A take without a mark stays `pending` after 30 s; fix it later in the
[console](../console.md).

!!! warning "Gripper — Risk of Mechanical Damage"
    Leader and VR triggers map directly to the follower gripper. **Fully
    depressing a trigger drives the fingers to their hard stop and can break the
    gripper.** See [Safety](../safety.md#gripper-control).

## Adding a controller

A controller is a `TeleopInterface` (`raiden/control/base.py`) in its own module or
package under `raiden/control/`, registered in `raiden/control/__init__.py`
(`CONTROLLERS` and `build_interface`). It opens its device once per session
(`open`/`close`), attaches it to each episode's `RobotController` (`setup`), starts
and stops the arms following it (`start`/`stop`), and answers the recorder's
`poll*` questions (start/stop, success, failure). Controllers that feed joint
positions reuse the leader loop, optionally through `RobotController.leader_filter`;
controllers with their own loop register it with
`RobotController.register_teleop_driver` so stopping and the e-stop reach it (VR).
