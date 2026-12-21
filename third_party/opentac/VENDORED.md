# OpenTac (vendored, trimmed)

The parts of the `opentac` package from
[github.com/opentac/opentac](https://github.com/opentac/opentac) (commit `e287c34`,
2026-11-19, MIT licensed; see `LICENSE`) that raiden uses. raiden installs it with
the `opentac` extra to read the tactile boards (`raiden/tactile/opentac/sidecar.py`),
and its `opentac` command flashes boards, loads a skin's design onto them and shows a
live heatmap. `README.md` is upstream's and describes the whole project.

Kept, unmodified:

- `opentac/device/`: the readout boards (serial link, protocol, HDR, board configs,
  flashing)
- `opentac/record.py`, `opentac/frame.py`, `opentac/manifest/`: takes, frames and
  skin manifests
- `opentac/cad/export/taxel_core.py`: decodes manifests recovered from a board's QR
  code (imported by `opentac/manifest/`); `opentac/cad/` keeps only this file
- `opentac/view.py`, `opentac/cli.py`, `opentac/__init__.py`
- `firmware/prebuilt/`: the binaries `opentac flash` writes
- the licenses, `README.md`, `CITATION.cff`

Left out: the CAD tool (`opentac/cad/` apart from `taxel_core.py`, including its web
app), the simulator (`opentac/sim/`), `opentac/transfer.py`, `opentac/calibrate.py`,
the board designs, firmware sources, examples, tests and site tooling. The
`opentac cad` command does not work in this copy; design skins with the online
[OpenTac-CAD](https://opentac.github.io/cad/) or a full upstream checkout.

Changed, in `pyproject.toml` only:

- `requires-python` `>=3.12` -> `>=3.11` (and the 3.11 classifier), and `numpy>=2.5.1`
  -> `numpy>=2.2`, so it installs next to raiden (Python 3.11, numpy 2.2)
- dependencies reduced to what the kept code imports (numpy, matplotlib, pyserial);
  the CAD, simulator, demo and docs dependencies, extras and test settings removed

To update: copy the same paths from a newer OpenTac commit, check the kept code's
imports still stay inside them, re-apply the `pyproject.toml` changes above, and
update the commit here.
