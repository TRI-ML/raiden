# Build and mount

## Overview

Each tactile sensor is an OpenTac skin, its readout board and a micro-USB cable.
The [OpenTac](https://opentac.github.io/) documentation
([Slepyan et al., 2026](https://arxiv.org/abs/2610.31661)) covers building the skin
and the board in detail; this page goes through those steps with links to the
official guides, then shows how the sensors go on the grippers.

What one sensor needs (from [Get started](https://opentac.github.io/get-started/)):

- the flex PCB skin and a readout board (the station uses the 60-pin board, for
  skins of up to 30 x 30 taxels)
- a piezoresistive layer (LINQSTAT film or a piezoresistive textile)
- a 3D printer with TPU (85-95A) for the lid with the shear bumps
- double-sided tape and scissors
- a micro-USB **data** cable (a charge-only cable does not work)
- `dfu-util` to flash a new board (`sudo apt install dfu-util`)

## Step 1 - Design the skin

Draw the finger's outline in [OpenTac-CAD](https://opentac.github.io/cad/) (or
import a DXF, or unfold a surface of the finger's STL), choose the taxel size and
the lid, and download the design. The ZIP holds the Gerbers, the manifest that
describes the skin, the STL files of the printed case and a 1:1 printable PDF.
Choose the *shear-sensing bumps* lid to get shear as well as pressure.

Print the 1:1 PDF and hold it against the finger to check the fit before ordering.

## Step 2 - Order the flex PCB

[Order the sensor](https://opentac.github.io/build/order-sensor/) walks through a
JLCPCB order: zip the `gerber/` folder on its own, choose a flex base material,
gold fingers and a polyimide stiffener on the taxel side.

## Step 3 - Order the readout boards

[Order the readout board](https://opentac.github.io/build/order-readout/) covers
ordering assembled boards (PCBA) from the production files in the official
repository's `hardware/` folder. Order one board per sensor: four for the station.

## Step 4 - Cut the piezoresistive layer and assemble

[Assembly](https://opentac.github.io/build/assembly/): cut the piezoresistive layer
to the skin's outline (the design includes a cut file for a laser cutter and a fold
template for scissors), print the lid in TPU, then:

1. put thin double-sided tape on the flex PCB and seat it, taxels up, in the case
2. lay the cut piezoresistive layer over the taxels
3. press the bump sheet on until it holds all the way around
4. plug the skin's tail into the readout board, stiffener up and contacts down

## Step 5 - Flash the firmware

A new board has no firmware. Hold its BOOT0 button while plugging it in, then:

```bash
cd third_party/opentac
uv run opentac flash --board readout60
```

To update a board that already runs OpenTac firmware, `uv run opentac flash` is
enough. See [Flash the firmware](https://opentac.github.io/use/flash/) for other
ways to flash.

On Linux, flashing a board in its bootloader needs a udev rule (once per computer),
and reading the boards needs your user in the `dialout` group:

```bash
echo 'SUBSYSTEMS=="usb", ATTRS{idVendor}=="0483", ATTRS{idProduct}=="df11", MODE="0666"' \
    | sudo tee /etc/udev/rules.d/50-opentac-dfu.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG dialout $USER      # then log out and back in
```

## Step 6 - Load the skin's design onto the board

The board stores the skin's layout in its flash, so this is done once per board,
and again only if its skin changes:

```bash
cd third_party/opentac
uv run opentac setup my_design.zip      # the design ZIP or its manifest.json
uv run opentac view --shear             # live heatmap; press b to zero, q to quit
```

With one board plugged in, OpenTac finds it; with several, add
`--port /dev/serial/by-id/...` (from `rd list_tactile`) to choose the board.
`opentac setup` also caches the manifest in `~/.opentac/manifests/` on this
computer, which raiden needs to read the board. Press each part of the skin in the
viewer and check that the heatmap follows.

## Step 7 - Mount on the gripper

Each sensor and its readout board are stuck on one finger with double-sided tape:
the sensor on the grasping face, the board on the back, with the skin's tail
wrapping over the fingertip between them.

1. **Clean** the finger's grasping face and back, so the tape holds.
2. **Stick the sensor** on the grasping face with double-sided tape on the back of
   the skin, bump lid facing out, toward what the gripper will hold, and its tail
   at the fingertip. Press it down over its whole area.
3. **Stick the readout board** on the back of the same finger with double-sided
   tape, placed so that the tail wraps over the fingertip into the board's connector
   without being pulled tight or creased. Plug the tail in stiffener up, contacts
   down.
4. **Check the gripper's travel**: open and close it fully and make sure neither the
   tail nor the board catches on anything.

| The sensor on the grasping face | Its readout board on the back |
|---|---|
| ![An OpenTac sensor with its yellow TPU shear-bump lid taped on the grasping face of a Fin-ray finger, its tail leaving at the fingertip](../../assets/opentac_sensor_mounted.png) | ![The 60-pin readout board taped on the back of the same finger, the skin's tail wrapping over the fingertip into its connector and a micro-USB cable plugged in](../../assets/opentac_readout_board.png) |

*Left: a sensor on the grasping face of a Fin-ray finger, with the shear-bump lid
facing out. Right: its 60-pin readout board on the back of the same finger, the
skin's tail wrapped over the fingertip into the connector and the micro-USB cable
plugged in at the bottom.*

Repeat for each finger: the station has four sensors, two per gripper.

!!! warning "The tape is the only fixing"
    Press the sensor and the board down firmly, and check them before each session.
    A sensor that lifts at an edge reads pressure that is not there.

## Step 8 - Connect the cables

Connect each readout board to the station computer with its own micro-USB data
cable: four cables for four sensors. Run each cable along its arm with enough slack
for the full range of the arm and the gripper, and fasten it to the arm so that the
cable, not the board's micro-USB connector, takes any pull.

Then check that the computer sees every board:

```bash
rd list_tactile
```

All four should be listed, each with its skin and `manifest cached`. Continue with
[Software setup](setup.md) to name the pads and record.

!!! note "After moving a sensor or a cable"
    Run `rd identify_tactile` again whenever a sensor, a board or a cable is moved:
    the names in `tactile.json` are tied to the boards, not to the fingers.
