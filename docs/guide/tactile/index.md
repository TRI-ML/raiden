# Tactile sensors

## Overview

Raiden records [OpenTac](https://opentac.github.io/) tactile sensors on the gripper
fingers, alongside the cameras and the arms. `rd convert` does not put them in the
LeRobot dataset yet; [Software setup](setup.md#step-4-record-and-use-the-data) shows
how to load them from a recording.

OpenTac is an open ecosystem for designing, building and reading tactile skins.
Each skin is a flex PCB with a grid of interdigitated electrodes (the *taxels*), a
piezoresistive film on top, and a 3D-printed TPU lid with one bump over each 2x2
group of taxels, so the skin senses shear as well as pressure. The skin plugs into
a small readout board, which reads every taxel and streams the frames over USB.

The station has four sensors, one on each finger of the two grippers. Each sensor
has its own 60-pin readout board (250 taxels per skin) and its own micro-USB cable
to the station computer. Raiden reads all four at about 200 frames per second each,
in HDR so that firm contact is not clipped.

Tactile is off unless `~/.config/raiden/tactile.json` exists: a station without
sensors needs no setup, and records and converts exactly as without this feature.

## Official OpenTac resources

| | |
|---|---|
| Website and docs | [opentac.github.io](https://opentac.github.io/) ([Get started](https://opentac.github.io/get-started/)) |
| Code, firmware, readout board designs | [github.com/opentac/opentac](https://github.com/opentac/opentac) |
| Sensor design tool | [OpenTac-CAD](https://opentac.github.io/cad/) |
| Paper | [OpenTac: An Open Ecosystem for Customizable, Scalable, and Transferable 3D Tactile Sensing](https://opentac.github.io/paper/) ([arXiv:2610.31661](https://arxiv.org/abs/2610.31661)) |

Raiden includes the OpenTac Python package in `third_party/opentac` (MIT license)
and installs it with the `opentac` extra. Board designs are under CERN-OHL-P-2.0
and documentation under CC BY 4.0 in the official repository.

## From parts to a dataset

| Step | What | Where |
|---|---|---|
| 1 | Design the skin, order the flex PCB and readout board, assemble the sensor | [Build and mount](hardware.md#step-1-design-the-skin) |
| 2 | Flash the readout board and load the skin's design onto it | [Build and mount](hardware.md#step-5-flash-the-firmware) |
| 3 | Stick the sensor and board on the gripper, connect the micro-USB cable | [Build and mount](hardware.md#step-7-mount-on-the-gripper) |
| 4 | Install the `opentac` extra, find the boards, name each pad | [Software setup](setup.md) |
| 5 | Record, and load the data | [Software setup](setup.md#step-4-record-and-use-the-data) |

Raiden reads tactile sensors through a small interface, so other sensor types can
be added next to OpenTac; `raiden/tactile/config.py` describes what a new type
provides.
