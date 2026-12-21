# GELLO

## Overview

A **GELLO** is a [Dynamixel](https://www.robotis.us/dynamixel/)
servo arm — a 6-DoF kinematic replica of the YAM arm with a trigger gripper —
that the operator backdrives by hand. Raiden reads its joint positions over USB
(torque off; the servos are never driven) and streams them as joint commands to
the YAM follower arm(s). It is an alternative teleoperation controller to the YAM
leader arms and the SpaceMouse, selected with `--control gello`.

--8<-- "assets/fig/gello_follower.svg"

*Each follower copies its GELLO's joint positions at 100 Hz, and the trigger drives the gripper.*

GELLO control supports both **single-arm** and **bimanual** teleoperation, with one
GELLO per follower. Each GELLO is calibrated once and stored under a nickname; a
small role map assigns nicknames to the **left** and **right** arms.

## Prerequisites

Install the `gello` extra (adds `dynamixel-sdk` and `pyserial`):

```bash
uv tool install -e ".[gello]"          # GELLO only
uv tool install -e ".[zed,gello]"      # ZED cameras + GELLO
```

Connect each GELLO over its USB-to-serial (FTDI) adapter and find its port:

```bash
ls /dev/serial/by-id/
# usb-FTDI_USB__-__Serial_Converter_FTB8HNJQ-if00-port0 -> ../../ttyUSB0
```

The `by-id` path is stable across reboots and replugs — use it (not `/dev/ttyUSB*`).

Grant read/write access to the serial port:

```bash
sudo chmod 666 /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_*
```

!!! note "Make the permission permanent"
    `chmod` resets when the device is replugged or the machine reboots. To grant
    access durably, add your user to the `dialout` group instead and re-login:
    `sudo usermod -aG dialout $USER`.

## Step 1 - Calibrate each GELLO

Calibration finds the per-joint offsets that map the GELLO's raw servo readings to
the YAM follower's joint frame, captures the gripper open/close range, and saves the
result under a nickname. Run it once per physical GELLO, identifying the device by
its port:

```bash
rd calibrate_gello \
    --port /dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB8HNJQ-if00-port0 \
    --side left
```

You will be guided through a range-of-motion sweep:

1. **Home** - hold the GELLO at the follower home pose (all joints at zero) and press
   **Enter**. An averaged reading is taken as the reference.
2. **Sweep** - move **each joint slowly through its full range**, one at a time. A live
   per-joint min/max table updates in the terminal. Press **Enter** when every joint
   has been exercised.
3. **Gripper** - fully **release** the trigger and press **Enter**, then fully
   **squeeze** it and press **Enter**, to capture the open/close range.

The offsets are grid-snapped to the home reading, and the supplied joint signs are
validated against the YAM joint limits using the swept range. If a joint looks
**flipped** (e.g. a motor assembled in the opposite orientation), a warning is
printed suggesting you re-run with that joint's sign flipped.

| Parameter | Default | Description |
|---|---|---|
| `--port` | *(required)* | Dynamixel serial port (`/dev/serial/by-id/...`) |
| `--side` | *(none)* | Assign this device to the `left` or `right` role after calibrating |
| `--nickname` | *(prompted)* | Config name; if omitted, a name is suggested for you to confirm |
| `--baudrate` | `57600` | Dynamixel baudrate |
| `--start-joints` | `0 0 0 0 0 0` | Reference (home) pose held during step 1, in radians |
| `--joint-signs` | `1 -1 -1 -1 1 1` | Per-joint sign (`1`/`-1`); flip an entry if a joint tracks backwards |

The result is written to `~/.config/raiden/gello/<nickname>.json`, and `--side`
records the nickname under that role in `~/.config/raiden/gello_teleop.json`.

!!! note "Re-running calibration"
    Offsets are computed *for the supplied signs*, so if you change `--joint-signs`
    you must re-run calibration — editing the sign in the JSON alone leaves stale
    offsets. Recalibrate too after replacing or remounting a motor, which shifts the
    encoder's zero.

For bimanual, calibrate the second GELLO the same way against its own port and role:

```bash
rd calibrate_gello --port /dev/serial/by-id/usb-FTDI_..._OTHER-if00-port0 --side right
```

## Step 2 - Teleoperate and record

Single arm (the left follower; its GELLO must be mapped to the `left` role):

```bash
rd teleop  --control gello --arms single
rd record  --control gello --arms single
```

Bimanual (drives both followers; requires a GELLO mapped to each role and both
`can_follower_l` / `can_follower_r` interfaces up):

```bash
rd teleop  --control gello --arms bimanual
rd record  --control gello --arms bimanual
```

### Engage handshake

When teleop starts, the follower is at home but the GELLO is wherever you left it, so
streaming does not begin immediately:

1. **Re-center** - you are prompted to hold each GELLO at the follower home pose; the
   driver snaps any whole-turn offset drift (from a replug or power cycle) so home
   reads as home.
2. **Match** - move each GELLO until it is close to its follower's current pose. The
   terminal shows a per-arm status; for bimanual, *both* arms must be in range at once.
3. **Engage** - once in range, the follower(s) ease onto the GELLO pose over ~1 s and
   live tracking begins.

While streaming, each follower is **slew-limited** so it cannot move faster than a
safe per-step rate, and a sudden large jump in a GELLO reading (a bad serial sample or
a yank) triggers a safety stop that holds position and returns the arms to home.

!!! warning "Gripper — Risk of Mechanical Damage"
    The follower gripper position is mapped from the GELLO trigger. **Fully depressing
    the trigger drives the fingers to their hard stop and can break the gripper.** Do
    not hold the trigger fully depressed. See [Safety](../safety.md#gripper-control).

Recording controls (start/stop, success/failure marking, soft e-stop) are identical to
the SpaceMouse's: **Enter** or the left foot pedal starts and stops a take, and the middle and right pedals mark it — see [Controls while recording](index.md#controls-while-recording).

## Configuration

Each GELLO has a device config under `~/.config/raiden/gello/<nickname>.json`:

```json
{
  "nickname": "pikachu",
  "port": "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTB8HNJQ-if00-port0",
  "baudrate": 57600,
  "joint_ids": [1, 2, 3, 4, 5, 6],
  "joint_offsets": [3.14159, 4.71239, 4.71239, 4.71239, 1.5708, 3.14159],
  "joint_signs": [1.0, -1.0, 1.0, -1.0, 1.0, 1.0],
  "gripper_config": [7, 107.31, 55.02],
  "gripper_invert": true
}
```

The role map at `~/.config/raiden/gello_teleop.json` assigns devices to arms:

```json
{
  "left": "pikachu",
  "right": "charmander"
}
```

`gripper_invert` (default `true`) flips the trigger direction so that squeezing closes
the follower gripper. Set it to `false` if the gripper opens when you squeeze.

## Troubleshooting

!!! note "`Permission denied` opening the port"
    The serial port is not accessible — re-run the `chmod 666` step above (or add your
    user to the `dialout` group). This commonly recurs after replugging the GELLO.

!!! note "A joint is \"too far to engage\" at home"
    The GELLO reads far from the follower even when parked at home. If the gap is about
    a half turn it usually means that joint needs recalibration (e.g. after a motor
    swap); recalibrate with the joint held firmly at home. A whole-turn gap is corrected
    automatically by the re-center step.

!!! note "A joint moves the wrong way"
    Re-run `rd calibrate_gello` with that joint's `--joint-signs` entry flipped — the
    sweep will confirm the corrected sign. The wrist joints have symmetric limits and
    cannot be sign-validated automatically, so verify their direction during teleop.
