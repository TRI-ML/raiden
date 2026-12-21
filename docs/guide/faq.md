# FAQ

## Warnings

### "FootPedal not available - Continuing WITHOUT soft e-stop"

The foot switch is optional. If it is not connected, or if the udev rule has
not been installed, Raiden prints this warning and continues normally. To
enable it:

```bash
sudo bash scripts/install_footpedal_udev.sh
```

Then unplug and replug the foot switch. See [Safety](safety.md) for details.

---

### "Warning: CAN interface `<iface>` exists but is not UP"

The CAN interface was detected but is in a DOWN state. Bring all interfaces
up with the reset script:

```bash
rd reset_can
```

This brings every detected CAN interface down and up again at 1 Mbit/s
([Assembly](assembly.md#arms)). Run it after every reboot if the
interfaces are not configured to come up automatically.

---

### "No CAN interfaces found"

No `can*` interfaces were detected at all. Possible causes:

- The CAN adapter is not connected or not powered.
- The kernel module is not loaded - try `sudo modprobe can` and
  `sudo modprobe can_raw`.
- Run `ip link show` to list all network interfaces and check whether any
  `can*` entries appear.

---

### "Warning: bimanual_transform not found in calibration; right wrist extrinsics will be in right_arm_base frame"

The `calibration_results.json` file does not contain the
`bimanual_transform` entry that maps the right-arm base into the left-arm
base frame. FidEx computes it from the two base boards seen by a scene
camera; the ChArUco flow needs both wrist cameras calibrated in one run.
Re-run `rd calibrate`.

---

### "Warning: calibration_results.json not found"

The converter could not find the calibration file. `rd record` copies
`~/.config/raiden/calibration_results.json` into every episode, so run
`rd calibrate` before recording, or copy the file into the episode folder.

---

### "Warning: Only N poses recorded (minimum: M)"

Too few calibration poses were recorded before quitting. Move the robot to
more diverse positions and re-run `rd record_calibration_poses`. At least 5
poses are required; 7–10 is recommended.

---

### "Warning: cameras did not produce a first frame within N s: `<names>`"

One or more cameras failed to deliver their first frame before the policy
server timeout. Check that the cameras are powered, connected, and listed
correctly in `~/.config/raiden/camera.json`. For RealSense cameras, verify the
serial number with `rd list_devices`.

---

### "Warning: robot observation failed"

A single robot joint read failed during recording. This is usually transient
(CAN bus glitch) and the frame is skipped. If it happens frequently, check
CAN bus health with `rd list_devices` and reset interfaces with `rd reset_can`.

---

## Shell scripts

### `scripts/install_footpedal_udev.sh`

Installs a udev rule so the PCsensor USB foot switch is accessible without
`sudo`. Run once after first connecting the foot switch:

```bash
sudo bash scripts/install_footpedal_udev.sh
```

Then unplug and replug the device. See [Safety](safety.md).

---

### `scripts/install_spacemouse_udev.sh`

Installs a udev rule for all 3Dconnexion SpaceMouse devices (vendor ID
`256f`) so they are accessible without `sudo`. Run once:

```bash
sudo bash scripts/install_spacemouse_udev.sh
```

Then unplug, replug, and log out/in (or reboot) for the group change to take
effect. See [SpaceMouse setup](controllers/spacemouse.md#setup).

---

### `scripts/install_ffs.py`

Clones [Fast Foundation Stereo](https://github.com/NVlabs/Fast-FoundationStereo)
into `third_party/` and, with `--download-weights`, fetches the pretrained
checkpoint into `~/.config/raiden/weights/`:

```bash
uv run python scripts/install_ffs.py --download-weights
```

See [Depth backends](depth.md#fast-foundation-stereo).

---

### `sudo apt-get install tensorrt` fails with Python version conflict

The `tensorrt` apt meta-package depends on `python3-libnvinfer` which requires
Python < 3.11. Install the C++ tools directly and take the Python bindings
from the `*-trt-cu12` / `*-trt-cu13` extras ([Depth backends](depth.md#tensorrt)):

```bash
sudo apt-get install --no-install-recommends libnvinfer-bin libnvinfer-dev libnvinfer-headers-dev
uv tool install --reinstall -e ".[zed,tri-stereo,tri-stereo-trt-cu12]"
```

`libnvinfer-bin` provides `trtexec`.
