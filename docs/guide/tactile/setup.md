# Software setup

## Overview

This page sets up raiden for [OpenTac](https://opentac.github.io/) tactile sensors
that are built, flashed and mounted ([Build and mount](hardware.md)), then goes
through recording, converting, visualizing and sharding with them.

Tactile recording is off unless `~/.config/raiden/tactile.json` exists. When the
file exists, raiden reads the boards in a separate process, started with raiden's
own Python, so the boards never slow down the camera and arm threads.

## Prerequisites

Install the `opentac` extra (adds the OpenTac package and matplotlib):

```bash
uv tool install -e ".[zed,opentac]"
```

Each board must hold its skin's design, and this computer must have a copy of the
skin's manifest in `~/.opentac/manifests/`. Loading the design onto a board does
both ([Build and mount, Step 6](hardware.md#step-6-load-the-skins-design-onto-the-board)):

```bash
cd third_party/opentac
uv run opentac setup my_design.zip --port /dev/serial/by-id/usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_<serial>-if00
```

To move a station's sensors to another computer, copy `~/.opentac/manifests/` over
instead of running `opentac setup` again.

Grant read/write access to the boards' serial ports by adding your user to the
`dialout` group, then log out and back in:

```bash
sudo usermod -aG dialout $USER
```

## Step 1 - Find the boards

Plug in every board and list them:

```bash
rd list_tactile
```

Each board is printed with its skin, whether this computer has the skin's manifest,
and its stable `/dev/serial/by-id/...` path. Use the by-id paths (not
`/dev/ttyACM*`, which change when boards are replugged).

## Step 2 - Identify the pads

The boards look alike on USB, so raiden finds out which board is on which finger
by having you press each pad:

```bash
rd identify_tactile
```

A window shows every pad live. Keep your hands off the pads and press Enter to
take the baseline. Raiden then asks for each pad in turn, in the terminal and in
the window: press and hold it until raiden confirms, then release. The one board
that responds gets that pad's name, and its panel in the window is renamed. If two
pads respond, or a pad that already has a name, raiden asks again. The baseline is
taken again after every pad, so a pad that relaxes slowly after a press does not
count as the next one. At the end it shows the result and,
after you confirm, writes the names and by-id paths to
`~/.config/raiden/tactile.json`. Other settings in the file are kept, and the
previous file is saved as `tactile.json.bak`.

The default names, in the order they are asked for, are `left_gripper_left`,
`left_gripper_right`, `right_gripper_left` and `right_gripper_right`: the arm, then
the finger, both left or right as seen from behind the arm. For a different set,
pass one name per board:

```bash
rd identify_tactile --names left_gripper_left left_gripper_right
```

A pad counts as pressed when at least `--min-taxels` taxels (default 10) rise
`--min-counts` above their baseline (default 400 counts). If a pad reads as
pressed when nobody touches it, raise `--min-counts`; if firm presses are missed,
lower it. `--no-viewer` skips the window.

!!! warning "Identify before recording"
    The names are stored with every recording and are how a policy tells the pads
    apart. Run `rd identify_tactile` again whenever boards or cables are moved.

## Step 3 - Set the options

`rd identify_tactile` writes the `sensors` entry. Add the other options to
`~/.config/raiden/tactile.json` by hand:

```json
{
  "sensors": {
    "left_gripper_left":   "/dev/serial/by-id/usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_2000000000A1-if00",
    "left_gripper_right":  "/dev/serial/by-id/usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_2000000000A2-if00",
    "right_gripper_left":  "/dev/serial/by-id/usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_2000000000A3-if00",
    "right_gripper_right": "/dev/serial/by-id/usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_2000000000A4-if00"
  },
  "hdr": true,
  "mux_settle_us": 8
}
```

| Parameter | Default | Description |
|---|---|---|
| `type` | `"opentac"` | Sensor type. OpenTac is the only one so far; `rd identify_tactile` writes it |
| `sensors` | (required) | Sensor name to the board's `/dev/serial/by-id/...` path |
| `hdr` | `true` | High dynamic range: taxels that saturate at the highest gain are read again at lower gains in the same frame, so firm contact is not clipped at 4095 counts. Each board measures its zero at every gain when it opens, so nothing may touch the pads then. Set `false` for plain 12-bit readings. |
| `mux_settle_us` | `8` | Settle time per taxel, in µs. It sets the frame rate: on a 250-taxel skin, 8 gives about 240 Hz, 4 about 310 Hz and 1 about 400 Hz. OpenTac's force calibration was made at 8. |
| `led_mode` | `"off"` | Board LED while raiden uses it: `off`, or one of OpenTac's modes (`manual`, `identity`, `heartbeat`, `sensor`) |

## Step 4 - Record and use the data

```bash
rd record                     # records every pad in every episode
rd record --tactile-preview   # also shows the pads live in a window
rd record --no-tactile        # records without them
```

!!! warning "Start with nothing touching the pads"
    The pads are zeroed when you press start. A pad touched then has the wrong zero
    for the whole episode.

Each episode keeps every frame of every pad (about 200 per second) under
`tactile/<sensor>/`, and `metadata.json` keeps each pad's clock offset to the cameras.
[`rd convert`](../conversion.md) does not put tactile data in the LeRobot dataset yet.
To use it, load a recording's pads and put them on camera frame times:

```python
import json
from pathlib import Path

from raiden.tactile.convert import align_tactile, load_takes

rec = Path("data/raw/<task>/<recording>")
takes = load_takes(rec, json.loads((rec / "metadata.json").read_text()))
aligned = align_tactile(takes, frame_times_ns)  # camera frame times, ns
# aligned[sensor]["zeroed"][i]: the pad's latest frame at or before frame i, minus its zero
# aligned[sensor]["raw"], ["shear"] and ["age_ms"] (how old that frame was) likewise
```
