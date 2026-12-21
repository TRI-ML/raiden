# VR

With `--control vr`, each hand controller moves one follower arm. The Quest
tracks both controllers and sends their poses and button presses over USB.

--8<-- "assets/fig/vr_ik.svg"

## Meta Quest

### First-time setup

1. **Pair the Quest.** Enable Bluetooth on your phone and sign in to the
   **Meta Horizon** app with a Meta account. Turn on the Quest and follow the
   pairing, Wi-Fi and update prompts. Check that both controllers work in the
   headset menu.
2. **Register as a developer.** Sign in to the [Meta VR Developer Center](https://developers.meta.com/horizon/)
   with the same account. Verify your account and
   [create or join a developer team](https://developers.meta.com/horizon/resources/publish-account-management-intro/).
3. **On the phone**, tap the headset icon in Meta Horizon or open **Menu → Devices**.
   Select the paired Quest, open **Headset settings** and turn on
   [**Developer Mode**](https://developers.meta.com/horizon/documentation/android-apps/enable-developer-mode/).
   Restart if prompted.

### Set up the PC

```bash
sudo apt install adb git-lfs
git lfs install
sudo bash scripts/install_quest_udev.sh
```

If the script added you to `plugdev`, log out and back in or reconnect over SSH.
Unplug and reconnect the headset if attached.

**Robot or tracking only.** For a new install with just the `quest` extra, run

```bash
uv tool install --python 3.11 -e ".[quest]"
```

For an [existing installation](../installation/index.md#install-rd), add
`quest` to your current extras and reinstall with `--reinstall`.

**Simulation.** Put `raiden-sim` beside `raiden`. In Bash, follow the
[simulator install](../../sim/index.md#install) and append
`--overrides <(echo '../raiden[quest]')` to its `uv pip install` command.
Run `source .venv/bin/activate` from `raiden-sim` before `raiden-sim fetch`
and in each new terminal you use for simulation.

The `quest` extra downloads Berkeley RAIL's
[`oculus_reader`](https://github.com/rail-berkeley/oculus_reader) and the
**RAIL Oculus Teleoperation** headset app to the PC.

### Connect over USB

1. Plug the Quest into the PC running `rd` with a USB-C **data** cable. Run
   `adb devices` on that PC, even when using SSH.
2. Put on the headset and accept **Allow USB debugging**. On a trusted PC,
   select **Always allow from this computer**. Authorize each PC separately.
   You can ignore the file transfer prompt.
3. Run `adb devices` again. Check that the Quest is the only device listed
   and that its serial is followed by `device`. Otherwise, see
   [Troubleshooting](#troubleshooting).
4. **For desk use in sim and on hardware**, open **Settings** on the headset,
   find **Developer** settings and turn off **Boundary** (Guardian). Its
   prompts can interrupt tracking. Re-enable Boundary before wearing the
   headset for VR.
5. Close menus. Set the headset level on the desk directly in front of you,
   with its front cameras facing your hands. No headset calibration is needed.

### Check tracking without a robot

For a `uv tool` install, run the check with Raiden's Python.

```bash
"$(uv tool dir)/raiden/bin/python" -m raiden.control.vr.quest
```

In the active simulation environment, run `python -m raiden.control.vr.quest`.

Raiden installs **RAIL Oculus Teleoperation** (`com.rail.oculus.teleop`) over
USB if missing and launches it automatically. No store download is needed.

Wake both controllers and check that each reports coordinates. Moving a
controller toward the headset increases **x**, moving it to your left
increases **y**, and lifting it increases **z**.
Squeeze a side grip to see `grip`. Press **Ctrl+C** before starting teleop.

## Use

**Simulation** — Open the URL Viser prints, usually `http://127.0.0.1:8090`.

```bash
rd teleop --control vr --sim
```

**Physical arms** — Review [safety](../safety.md), stop other teleop sessions
and clear the workspace. Two arms need [station calibration](../calibration.md).
Choose one command.

```bash
rd teleop --control vr                              # both arms
rd teleop --control vr --visualize --3d             # Rerun with cameras and 3D
rd teleop --control vr --arms single --vr-scale 0.5 # left arm, half scale
rd record --control vr                              # record demonstrations
```

### While it runs

In `rd teleop`, wait for `VR TELEOPERATION ACTIVE` before gripping.
Raiden compiles the IK solver and moves the arms home during startup.

**Face the headset throughout teleop.** Raiden assumes a fixed headset
orientation. Keep it level and still on the desk directly in front of you,
with its front cameras facing your hands. Keep both controllers in view.
Turning or tilting the headset changes which way the arms move.

With the side grip held, moving the controller **toward the headset** moves
the robot gripper **forward**. Moving the controller **to your left** moves
the robot gripper **left**. Lifting the controller raises the robot gripper.

Raiden asks the Quest to wake up and stay awake while it reads the
controllers, then to resume normal sleep on exit.
If tracking drops, the affected arm holds position. If the problem persists,
check the terminal for these messages.

- **Nothing from the headset** can mean the headset is asleep, the USB cable
  came loose, or a [Boundary prompt](#connect-over-usb) paused the app.
  Stop teleop before moving the headset. Wake it and dismiss any prompts.
  If you reconnect the cable, restart the command.
- **The controllers are not tracked** can mean a controller is asleep or a
  menu is covering the app. Release both side grips and tap each trigger to
  wake the controllers. If tracking stays paused, stop teleop, close any
  prompts or menus and set the headset back down facing your hands.

### Controls

- **Side grip** moves the arm while held. Release to hold position and reposition
  your hand. Rotation pivots about the point between the [jaws](../assembly.md#grippers).
- **Trigger** closes the gripper while gripping. Release the trigger to open.
  [Avoid squeezing fully on an empty gripper](../safety.md#gripper-control).
- **A** (right) sends the arms home and exits `rd teleop`.
- **Ctrl+C** during teleop requests a [soft stop](../safety.md#soft-e-stop).
  The arms hold for five seconds, then return home.

## Recording

In [`rd record`](../recording.md), **A** starts and stops a take. After stopping,
press **X** (left) for success or **Y** for failure. **Y** during a take ends
it as a failure.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Developer Mode missing | You must be 18 or older. Check that the paired account is verified, belongs to a developer team and has no device restrictions. |
| `adb` missing or version mismatch | Keep one `adb` on your `PATH` (Ubuntu or [platform-tools](https://developer.android.com/tools/releases/platform-tools)). Restart with `adb kill-server && adb start-server`. |
| `adb devices` empty | Check Developer Mode and try another USB port or data cable. |
| `unauthorized` | Unlock the Quest and accept **Allow USB debugging**. Replug USB and run `adb devices` to retry. |
| No USB debugging prompt | If the Quest isn't authorized, try enabling **MTP Notification** (USB file transfer prompt) in the headset's **Developer** settings and reconnect USB. Accept **Allow USB debugging** separately. |
| Multiple devices in `adb devices` | Disconnect other Android devices and close emulators. The reader picks the first USB device it finds. |
| `no permissions` | Repeat the [udev setup](#set-up-the-pc), log back in and replug USB. |
| Git LFS or APK installation error | Check USB authorization and `git lfs version`. A missing Git LFS install can leave a placeholder APK. Reinstall the `quest` extra. |
| No headset data, or tracking requires wearing the Quest | Stop teleop, wake the Quest and close any prompts. Check [Boundary](#connect-over-usb). Restart after reconnecting USB. |
| Untracked controllers or `-` coordinates | Press a button on each controller and check the headset's camera view. |
| Wrong direction | Level the headset facing you and repeat the [tracking check](#check-tracking-without-a-robot). |
| Missing bimanual transform | [Calibrate the station](../calibration.md) or use `--arms single` for the left arm. |

To list other [VR sources](../../api/hardware.md#vr-sources), replace
`raiden.control.vr.quest` with `raiden.control.vr.source` in the
[tracking check](#check-tracking-without-a-robot). Select one with `--vr-source`.
