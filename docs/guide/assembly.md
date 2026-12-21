# Assembly

Put the station together in this order, with Raiden [installed](installation/index.md). None of this applies to the
[simulated station](../sim/index.md){.rd-sim}.

## Cameras

A station has two **scene cameras** and one **wrist camera** per follower arm: the scene camera over the workspace,
the ego camera behind the arms, both ZED 2i on desk mounts, and a ZED Mini on a printed mount on each wrist link.

<div style="display: flex; gap: 1rem;">
  <img src="../../assets/station_wrist.webp#only-light" alt="A wrist camera on its printed mount above the Fin-ray gripper" style="width: 50%; object-fit: cover;">
  <img src="../../assets/station_wrist_dark.webp#only-dark" alt="A wrist camera on its printed mount above the Fin-ray gripper" style="width: 50%; object-fit: cover;">
  <img src="../../assets/station_cameras.webp#only-light" alt="The ego camera and the scene camera on their desk mounts" style="width: 50%; object-fit: cover;">
  <img src="../../assets/station_cameras_dark.webp#only-dark" alt="The ego camera and the scene camera on their desk mounts" style="width: 50%; object-fit: cover;">
</div>

*Left: the ZED Mini on its printed mount above the Fin-ray gripper. Right: the ego camera on its desk mount between the
arm bases, the scene camera on its mount at the front edge of the table.*

### Configuration

Plug the cameras in and run:

```bash
rd list_devices
```

It lists every camera, arm and SpaceMouse it finds and writes a starter
`~/.config/raiden/camera.json`. Give each camera a `role`: `"scene"` for the
two [scene cameras](#scene-cameras) (scene and ego),
`"left_wrist"` or `"right_wrist"`. ZED and RealSense cameras mix freely:

```json
{
  "scene_camera":       {"serial": 37038161,       "type": "zed",       "role": "scene"},
  "ego_camera":         {"serial": 37604399,       "type": "zed",       "role": "scene"},
  "left_wrist_camera":  {"serial": "123456789012", "type": "realsense", "role": "left_wrist"},
  "right_wrist_camera": {"serial": 14932342,       "type": "zed",       "role": "right_wrist"}
}
```

SpaceMouse paths go to `~/.config/raiden/spacemouse.json` the same way
([SpaceMouse](controllers/spacemouse.md#setup)).

### Wrist cameras

Each ZED Mini sits in a printed mount on the wrist link, with a cable guard for its USB cable. The mount comes as
a mirrored pair, one per arm; the cable guard is symmetrical and fits both. Print them in Onyx (nylon with chopped
carbon fibre) or any rigid filament, with **supports enabled**, and fasten the guard with an M5 hex nut and an
M5 × 10 mm screw (files and links in the [bill of materials](hardware.md#bill-of-materials)).

<div style="display: flex; gap: 1rem; align-items: flex-start;">
  <img src="../../assets/bambu_wrist_mount.webp" alt="The wrist camera mount and the cable guard on the build plate in Bambu Studio" style="width: 60%; object-fit: contain;">
</div>

*The mount and the cable guard on the build plate.*

The ZED Mini on the **right wrist** is mounted **upside down**. Use the **4 m USB Type-C cables**: shorter ones do not
reach from the wrist to the PC at full arm extension.

### Scene cameras

The scene camera stands on a desk mount at the front edge of the table and looks over the workspace; the ego camera
stands on a desk mount behind the arms and looks over the table from the operator's side. Both carry `role: "scene"`.

Once the cameras are configured and the base boards are on the arms, `rd align` shows, for the scene and ego cameras, a blue
grid where the reference configuration says the boards should appear over the live frame, and outlines the detected
boards from amber to green (within 10 mm and 5°, `--green-mm`, `--green-deg`), with a hint towards the reference
position and CLOSER / BACK for the depth. Nudge each camera until both boards read ALIGNED; a 3D view beside the
panels shows the reference and live frustums. The same command is a quick health check before a session.

![rd align: a 3D view with each camera's reference and live frustum and the two boards, beside the scene and ego camera panels with both boards outlined in green and the readouts ARM1, ARM2, LEFT-RIGHT and FWD-BACK, all ALIGNED](../assets/align_cameras.webp)

*`rd align`: the 3D view with the reference (blue) and live (green) frustums of the scene and ego cameras and the two
boards, and each camera's panel with its boards outlined and the per-arm pose error, here all aligned.*

!!! note "RealSense cameras"
    Intel RealSense D400 cameras work in any role and mix freely with ZED cameras, and they need no GPU. ZED cameras
    share one wall clock, while RealSense timestamps are only approximately aligned and their recordings are large
    ([Recording](recording.md#realsense-bag-file-size)), so prefer ZED wherever the robot moves fast, and use a
    RealSense where its close-range depth matters and motion is limited.

## Arms

### CAN bus

Each YAM arm communicates over its own CAN interface. Raiden expects these **persistent** interface
names, assigned with i2rt's guide,
[Setting a persistent ID for a socket CAN interface](https://github.com/i2rt-robotics/i2rt/blob/7b6d5016f05ca63f9ef0185b7143e63f2c7a5708/docs/getting-started/hardware-setup.md#persistent-can-ids):

| Interface name | Arm |
|---|---|
| `can_follower_l` | left follower arm |
| `can_follower_r` | right follower arm |
| `can_leader_l` | left leader arm |
| `can_leader_r` | right leader arm |

A single-arm station needs only `can_follower_l` and `can_leader_l`: the single arm is always the left arm. The arms
look identical on the bus, so connect and name them one at a time: disconnect all, connect one, see which `can*`
interface appears with `ip link show`, assign its name, and repeat. [`rd reset_can`](installation/index.md#arms) brings every interface up after each reboot.

### Placement

Clamp the two arms on one line parallel to the table's front edge, their base housings end to end with
the inner ends facing each other and the pin holes for the base boards towards the middle, so that the two base
boards' marker centres are **24 cm apart** (590 mm between the joint-1 axes, the centres of the base housings). The
calibration measures the real base-to-base transform, so a few millimetres do not matter, but the stations'
demonstrations and initial conditions assume this spacing.

Then hook a [base board](calibration.md#step-1-mount-the-base-boards) over the inner end of each base plate, its two
pins in the plate's hole and slot, and check the placement: with the cameras connected, `rd align --arms` reads the two boards and compares the right arm's placement with the reference configuration: **LEFT-RIGHT**, the
spacing between the boards' centres (within 5 mm, `--arms-mm`), and **FWD-BACK**, the right board's offset along the
arms' reach (within 10 mm, `--arms-fwd-mm`). The left arm stays put and the panel says how to move the right one
(`RIGHT ARM APART 4 MM`, `RIGHT ARM BACK 12 MM`). The reading comes from the camera that sees both boards largest and
does not depend on where that camera is, so the cameras need not be aimed yet. Cameras only, no robots; Ctrl-C exits.

![rd align --arms in the ego camera: both base boards outlined in green, a left-right arrow between their centres, and the readout LEFT-RIGHT 24.0 cm, ref 24.0, FWD-BACK +0.1 mm, both ALIGNED](../assets/align_arms.webp)

*`rd align --arms` in the ego camera: the two base boards outlined, the left-right spacing between their centres
against the reference and the right board's forward-back offset, both within tolerance.*

## Grippers

Each YAM arm carries i2rt's linear-4310 gripper: a motor in the gripper housing drives two carriages, and the jaws
bolt to the carriages. Raiden supports two sets of jaws:

| `finray` (default) | `linear_4310` |
|---|---|
| ![YAM arm with the Fin-ray fingers](../assets/gripper_finray.webp#only-light)![YAM arm with the Fin-ray fingers](../assets/gripper_finray_dark.webp#only-dark) | ![YAM arm with i2rt's stock jaws](../assets/gripper_linear_4310.webp#only-light)![YAM arm with i2rt's stock jaws](../assets/gripper_linear_4310_dark.webp#only-dark) |
| 3D-printed Fin-ray fingers on adapters, the Raiden stations' gripper | i2rt's stock parallel jaws, as the arm ships |

The Fin-ray fingers are compliant: they wrap around what they grasp, for robust and gentle grasping. Each adapter
bolts to a carriage with the M3 screws and standoffs from the bill of materials, a finger bolts to each adapter, and a
friction sheet goes on each finger's contact face, up to the tip.

**Printing.** Tested on Bambu printers: the default profile with **supports enabled**, PA6-CF for the adapters and
TPU 95A HF for the fingers. Three support settings differ from the defaults: support type *normal (auto)*, **top Z
distance 0.3 mm** and **support/object XY distance 0.5 mm**. They reduce the bonding between the part and its
supports, so the supports come off cleanly and the surface is better.

<div style="display: flex; gap: 1rem; align-items: flex-start;">
  <img src="../../assets/bambu_support.png" alt="Bambu Studio support settings" style="width: 48%; object-fit: contain;">
  <img src="../../assets/bambu_support_advanced.png" alt="Bambu Studio advanced support settings" style="width: 48%; object-fit: contain;">
</div>

Once the software is installed, a station with the stock jaws names them in `~/.config/raiden/rig_config/gripper.json`
(the repo default is `{"gripper": "finray"}`; `RAIDEN_GRIPPER` overrides both). The choice sets the model the viewers
draw, the point [VR teleop](controllers/vr.md) moves with your hand, and the `gripper` field of every recording.
The recorded end-effector point is the same with either, see [Data layout](data.md#conventions).

## Controllers

One controller per arm, of one kind, chosen with `--control` when you teleoperate or record:

| Controller | Connect | Then |
|---|---|---|
| [YAM leader arms](controllers/leader.md) | CAN, named `can_leader_l` and `can_leader_r` as above | nothing else |
| [SpaceMouse](controllers/spacemouse.md) | USB, one per arm | list them with `rd list_devices` |
| [VR](controllers/vr.md) | a Meta Quest over USB | enable USB debugging and run the [tracking check](controllers/vr.md#check-tracking-without-a-robot) to install the app |

The software steps are on each controller's page; [Controllers](controllers/index.md) compares them.

## E-stops

Wire the [hard e-stop](safety.md#hard-e-stop) now: the Linemaster foot pedal and its piggyback plug go between the wall
outlet and the arms' power strip, so one step cuts the power to every arm. The optional USB foot switch is the
[soft e-stop](safety.md#soft-e-stop) in the software, and starts takes while recording.

Next: [Calibration](calibration.md).
