# Safety

!!! warning "Disclaimer"
    Raiden is research software provided **as-is**, without warranty of any kind.
    Operating robotic arms involves inherent physical risks. The authors and
    Toyota Research Institute accept **no liability** for any damage to property,
    equipment, or persons arising from the use of this software. Users are solely
    responsible for ensuring safe operating conditions, including appropriate
    physical barriers, trained operators, and compliance with all applicable
    safety regulations.

## Hard E-Stop

--8<-- "assets/fig/hardstop.svg"

*The hard e-stop: a foot pedal in the arms' mains supply.*

The stations' emergency stop is a mains foot switch: a Linemaster Clipper series foot pedal wired to a **piggyback
plug**, a plug with an outlet on its back that the pedal switches. The arms' power strip hangs off that outlet, so
stepping on the pedal cuts the power to every arm at once, followers and leaders.

| Part | Notes | Link |
|---|---|---|
| Linemaster Clipper series foot switch | the pedal | [Grainger 2W808](https://www.grainger.com/product/LINEMASTER-Foot-Switch-Clipper-Series-2W808) |
| Piggyback plug | mains plug with a switched outlet on its back, wired to the pedal | [Amazon](https://www.amazon.com/dp/B0DSFMBCPH) |

Other pedals and plugs work as long as they are rated for **20 A**, the maximum draw of all four arms together.

<div style="display: flex; gap: 1rem; align-items: flex-start;">
  <img src="../../assets/estop_pedal_plug.webp" alt="The Clipper foot pedal with its cord ending in the piggyback plug" style="width: 32%; object-fit: contain;">
  <img src="../../assets/estop_pedal_wiring.webp" alt="Inside the pedal: the switch wired into the mains cord" style="width: 32%; object-fit: contain;">
  <img src="../../assets/estop_pedal_marked.webp" alt="The pedal on the floor, marked with a yellow warning triangle" style="width: 32%; object-fit: contain;">
</div>

*Left: the Clipper pedal and its piggyback plug. Middle: inside the pedal, the switch wired into the mains cord.
Right: the pedal marked as the e-stop.*

1. Plug the piggyback plug into the wall outlet.
2. Plug the power strip that feeds the arms into the piggyback plug.
3. Mark the pedal as the e-stop with high-visibility markings (the stations carry a yellow warning triangle) and keep
   it where the operator's foot reaches it.

!!! warning "A power cut, not a controlled stop"
    Pressing the pedal cuts the power to everything plugged into it at once. The YAM arms have no brakes: all four
    release their grip and drop limp, which can damage the arms, nearby equipment or people. Use the hard e-stop when
    someone or something is at risk, and the soft stop below for everything else.

## Soft E-Stop

Raiden supports an optional USB foot switch as a soft emergency stop during
teleoperation, recording, and policy evaluation.

--8<-- "assets/fig/softstop.svg"

*The soft stop: freeze, hold five seconds, return home, exit.*

!!! warning "Soft E-Stop Disclaimer"
    This is a **software-level ("soft") e-stop only**. YAM arms do not have brakes
    in their motors. When activated, the software holds all arm joints at their
    current positions for 5 seconds before commanding them to the home position and
    exiting the session. It does **not** cut motor power or guarantee immediate
    mechanical stoppage. Do not rely on it as the primary or sole safety mechanism: that is the
    [hard e-stop](#hard-e-stop) above.

### Behavior

1. Press the left pedal during teleoperation (`rd teleop`), policy evaluation (`rd serve`) or while an episode is recording. In `rd record`, outside an episode the pedal starts a take instead.
2. All active arms freeze at their current positions.
3. After 5 seconds, all arms return to the home position and the session exits cleanly.
4. Pressing the foot switch again during the 5-second hold resets the countdown.

**Ctrl-C** in any `rd` command triggers the same soft stop.

In recording mode, pressing the foot switch saves the current episode as
**incomplete**. Incomplete episodes are automatically detected and overridden
on the next run.

### Setup

The foot switch is a USB HID device. The first time you use it, install a
udev rule to grant read access without requiring `sudo`:

```bash
sudo bash scripts/install_footpedal_udev.sh
```

This only needs to be run once. After that, the foot switch is auto-detected
when Raiden starts.

The foot switch is **optional** - if it is not connected, Raiden prints a
warning and continues normally without the soft e-stop feature.

### Hardware

The switch is listed in the [bill of materials](hardware.md#bill-of-materials).

## Gripper Control

!!! warning "Gripper — Risk of Mechanical Damage"
    During leader-follower teleoperation the follower gripper position is
    controlled by mapping the leader trigger encoder **directly** (0 → fully
    open, 1 → fully closed) to the follower gripper.  **Commanding a value of
    1.0 (trigger fully depressed) drives the gripper fingers to their hard stop
    and can break the gripper fingers.**  Raiden maps the trigger one to one and
    does not clamp it, so the margin is yours: squeeze until the fingers meet
    the object and no further, and do not hold the trigger fully depressed on
    an empty gripper.  The same applies to the VR controller trigger in
    `--control vr`, which maps to the gripper the same way.
