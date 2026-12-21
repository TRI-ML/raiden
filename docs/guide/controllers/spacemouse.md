# SpaceMouse

`--control spacemouse`: a 3Dconnexion SpaceMouse per follower moves its
end-effector. The puck's deflection is a velocity (push, pull and tilt to move,
rock and twist to rotate), turned into joint motion by manipulability-aware IK
(PyRoki, J-PARSE). No leader arms are needed.

--8<-- "assets/fig/spacemouse_ik.svg"

*The SpaceMouse commands an end-effector velocity; IK turns it into joint targets for the follower arm.*

## Setup

Install the udev rule once so the devices are accessible without `sudo`:

```bash
sudo bash scripts/install_spacemouse_udev.sh
```

Each SpaceMouse is identified by its `hidraw` path (e.g. `/dev/hidraw6`). List them
with:

```bash
rd list_devices
```

and save them to `~/.config/raiden/spacemouse.json`:

```json
{
  "path_r": "/dev/hidraw7",
  "path_l": "/dev/hidraw6"
}
```

`rd teleop` and `rd record` read the paths from this file; `--spacemouse-path-r` and
`--spacemouse-path-l` override them. On macOS, also `brew install hidapi`.

## Use

```bash
rd teleop --control spacemouse
rd record --control spacemouse
rd record --control spacemouse --arms single
```

| Option | Default | Meaning |
|---|---|---|
| `--vel-scale` | `0.07` | Translational speed at full deflection (m/s) |
| `--rot-scale` | `0.8` | Rotational speed at full deflection (rad/s) |
| `--invert-rotation` | off | Negate all rotation axes |

The puck's buttons work the gripper: button 0 closes it, button 1 opens it. Start
and stop takes with **Enter** or the left foot pedal, and mark them with the middle
(success) and right (failure) pedals, or **Enter** / **f** at the prompt.
