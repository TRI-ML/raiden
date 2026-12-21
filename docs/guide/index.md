# User Guide

Install Raiden, then pick your station: a real one you build and align, or the simulation. From there on, collecting
data and evaluating policies is the same on either.

--8<-- "assets/fig/paths.svg"

**Installation** is three commands on Ubuntu; the [installation page](installation/index.md) has the extras for your
cameras and controllers.

```bash
git clone --recurse-submodules https://github.com/TRI-ML/raiden.git && cd raiden
uv tool install -e .      # ".[zed]" or ".[realsense]" for your cameras; plain for the simulation
rd --help
```

**Real station.** Buy and build it, then align it to our reference station: [Hardware](hardware.md),
[Assembly](assembly.md), [Calibration](calibration.md).

[Build a station :material-arrow-right:](hardware.md){ .md-button .md-button--primary }

**Simulation.** No hardware and no calibration: install raiden-sim next to Raiden and add `--sim` to every command.

[Use the simulation :material-arrow-right:](../sim/index.md#install){ .md-button .md-button--primary .md-button--sim }
