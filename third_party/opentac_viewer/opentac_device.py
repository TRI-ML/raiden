#!/usr/bin/env python3
"""Host library and CLI for OpenTAC sensors: one board on USB, or many on a bus.

    opentac_device.py provision manifest.json   describe the skin to the board
    opentac_device.py info                      what skin is it holding
    opentac_device.py erase                     forget the skin
    opentac_device.py params                    the whole tunable surface
    opentac_device.py set LED_MODE manual       set one parameter
    opentac_device.py stream                    watch frames go by

Boards on a bus controller (stm_test/v2): the same commands, aimed at a node.

    opentac_device.py nodes                     what is on the bus
    opentac_device.py --node 2 provision manifest.json
    opentac_device.py --node 2 stream

As a library:

    from opentac_device import OpenTacDevice

    with OpenTacDevice() as dev:              # autodetects the port
        dev.provision("manifest.json")
        dev["LED_MODE"] = "manual"
        dev.color(255, 0, 0)
        dev["VIB_ENABLE"] = 0
        for frame in dev.frames():
            print(frame.taxels[:8], frame.euler)

    from opentac_device import OpenTacBus

    with OpenTacBus() as bus:                 # every node is an OpenTacDevice
        bus[0].provision("manifest_a.json")
        bus[1].provision("manifest_b.json")
        for node, frame in bus.frames():      # all of them, one shared clock
            print(node, frame.t_us, max(frame.taxels))

The parameter surface is discovered FROM THE BOARD (`?`), never duplicated
here, so this file cannot drift out of sync with the firmware it drives.

There is no second config file to maintain. The DeviceConfig is derived from
the canonical OpenTAC manifest every time, so the board can only ever be
described by the same file that described the board that was fabricated.

What crosses the wire is only what the STM needs to acquire: array size, the
row/column hardware ordering, the active-taxel mask, the physical pitch, and
which taxels share a shear bump. The pixel coordinates, the outline, the bump
centres and the whole `design` recipe stay here.

Wire format is documented in ot_devcfg.h; this file is the only other place
that knows it.
"""

import argparse
import glob
import json
import os
import re
import struct
import sys
import time
import zlib
from collections import deque

MAGIC = b"OTC1"
VERSION = 2             # ot_devcfg.h OTCFG_VERSION: row/col orders are line codes
HEADER_BYTES = 28
MAX_ROWS = 32          # four cascaded 74HC595 stages
MAX_COLS = 32          # 32:1 mux
NO_SHEAR = 0xFFFF
NO_POSITION = 0xFF

CHUNK_BYTES = 64       # 128 hex chars per line, comfortably inside the CDC ring
BAUD = 115200          # ignored on USB CDC, but pyserial wants a number


# ----- Manifest -> DeviceConfig ---------------------------------------------

class ManifestError(Exception):
    pass


def derive_pitch_um(manifest):
    """Physical taxel pitch in micrometres, in x and y.

    The manifest's own _readme warns that ox/oy/px/py are scan-order fields and
    not geometry, and it is right about the rows: `pixels` confirms that
    y == oy + row_index*py holds for some rows and not others, because row
    index is pad order and the rows are a permutation. What that permutation
    does not change is the spacing, so the pitch is recovered from `pixels`
    itself -- the smallest gap between distinct coordinates -- and |px|/|py|
    and design.params.pitch_*_mm are only used to check that answer.
    """
    pixels = manifest["pixels"]
    xs = sorted({round(p[0], 6) for p in pixels})
    ys = sorted({round(p[1], 6) for p in pixels})

    def smallest_step(values, axis):
        if len(values) < 2:
            raise ManifestError(
                f"cannot derive {axis} pitch: only one distinct {axis} in pixels")
        return min(b - a for a, b in zip(values, values[1:]))

    pitch_x_mm = smallest_step(xs, "x")
    pitch_y_mm = smallest_step(ys, "y")

    for axis, derived, declared in (
            ("x", pitch_x_mm, abs(manifest.get("px", 0.0))),
            ("y", pitch_y_mm, abs(manifest.get("py", 0.0)))):
        if declared and abs(derived - declared) > 1e-4:
            warn(f"pitch_{axis} from pixels is {derived:.4f} mm but "
                 f"|{'px' if axis == 'x' else 'py'}| is {declared:.4f} mm; "
                 f"using the pixels value")

    params = manifest.get("design", {}).get("params", {})
    for axis, derived, key in (("x", pitch_x_mm, "pitch_x_mm"),
                               ("y", pitch_y_mm, "pitch_y_mm")):
        declared = params.get(key)
        if declared and abs(derived - declared) > 1e-4:
            warn(f"pitch_{axis} from pixels is {derived:.4f} mm but "
                 f"design.params.{key} is {declared:.4f} mm; "
                 f"using the pixels value")

    return round(pitch_x_mm * 1000.0), round(pitch_y_mm * 1000.0)


def derive_geometry(manifest, rows, cols, active, pitch_x_um, pitch_y_um):
    """Logical row/col index -> grid position, top-to-bottom, left-to-right.

    Logical row index is pad order, so `pixels` shows the rows permuted --
    0,1,2,5,4,3 in the old example. Scanning wants pad order and xampling wants
    physical space, so the board carries the permutation between them rather
    than giving up one for the other.

    Derived from `pixels`, which the manifest calls the authority on where
    taxels sit, and then checked by reconstructing every pixel from it.
    """
    ys, xs = {}, {}
    for x, y, r, c in manifest["pixels"]:
        ys.setdefault(r, round(y, 6))
        xs.setdefault(c, round(x, 6))

    # From the lattice, not from the rank of the values present. An empty
    # logical row leaves a real gap in physical space, and ranking what is left
    # would close that gap and shift every row below it.
    origin_x, origin_y = min(xs.values()), max(ys.values())
    pitch_x_mm, pitch_y_mm = pitch_x_um / 1000.0, pitch_y_um / 1000.0

    def grid_index(value, origin, pitch, axis, index):
        steps = (value - origin) / pitch
        nearest = round(steps)
        if abs(steps - nearest) > 1e-3:
            raise ManifestError(
                f"{axis} {index} sits {steps:.4f} pitches from the grid origin, "
                f"not a whole number: the taxels are not on one regular grid, "
                f"so the board cannot place them from pitch alone")
        return nearest

    # A logical row the mask leaves empty has no pixel and so no position.
    row_geom = [grid_index(ys[r], origin_y, -pitch_y_mm, "row", r)
                if r in ys else NO_POSITION for r in range(rows)]
    col_geom = [grid_index(xs[c], origin_x, pitch_x_mm, "col", c)
                if c in xs else NO_POSITION for c in range(cols)]

    for axis, geom, extent in (("row", row_geom, rows), ("col", col_geom, cols)):
        placed = [g for g in geom if g != NO_POSITION]
        if len(set(placed)) != len(placed):
            raise ManifestError(f"two logical {axis}s share one grid position")
        if placed and max(placed) >= extent:
            raise ManifestError(
                f"{axis}_geom reaches {max(placed)} but the grid is only "
                f"{extent} {axis}s: pixels span more grid than r/c declares")

    # The whole point of these arrays is that grid index times pitch is a real
    # position, so prove it against every pixel before shipping them.
    for k, (x, y, r, c) in enumerate(manifest["pixels"]):
        want_x = origin_x + col_geom[c] * pitch_x_mm
        want_y = origin_y - row_geom[r] * pitch_y_mm
        if abs(want_x - x) > 1e-3 or abs(want_y - y) > 1e-3:
            raise ManifestError(
                f"grid index and pitch do not reproduce pixels[{k}]: "
                f"got ({want_x:.4f}, {want_y:.4f}), pixels says ({x:.4f}, {y:.4f})")
    return row_geom, col_geom


# ----- The readout board's connector -----------------------------------------
#
# Which physical line each manifest pad lands on. This belongs to the READOUT
# BOARD, not to the skin: every skin plugged into the same board goes through
# the same map. Line codes match ot_devcfg.h: 0..31 is a shift-register step
# (driven), 32..63 is mux channel code-32 (sensed).
#
# G431 32x32 readout, measured 2026-09-10 by pressing the foot skin in a raw
# 32x32 view: its column pads (36..49) reached shift-register steps 18..31 and
# its row pads (5..35) mux channels 0..30. Counted from the connector end
# OpenTAC does not call pad 0, that is R1..R32 then C1..C32, each in order --
# linear, as designed; OpenTAC just numbers pads from the other end. Which way
# each side runs is the one reading consistent with a single contiguous
# connector; confirmed on hardware 2026-09-10 by pressing the foot in the heatmap.
READOUT_32X32_FAR_PAD = 67      # the pad that meets R1, shift-register step 0


def readout_32x32_line(pad):
    code = READOUT_32X32_FAR_PAD - pad
    if not 0 <= code < 64:
        raise ManifestError(
            f"pad {pad} is not on the 32x32 readout connector "
            f"(it carries pads {READOUT_32X32_FAR_PAD - 63}..{READOUT_32X32_FAR_PAD})")
    return code


#: Pads measured on the node (9x9 square skin, 2026-09-11). The rest of the
#: connector is a linear extension of the same two runs.
NODE16_MEASURED_PADS = range(7, 25)


def node16_line(pad):
    # The small v1 node: 16 shift-register steps, 16 mux channels.
    #
    # Measured 2026-09-11 on the 9x9 square skin (pads 7..24) in a raw 16x16
    # view. Rows are driven and columns sensed, each a linear run:
    #     row pads     7..15 -> steps 8..0          (step    = 15 - pad)
    #     column pads 16..24 -> mux channels 14..6  (channel = 30 - pad)
    # How: pressing all over gave the 18 lines used; which lines light up
    # together gave each family's physical order; the row direction is the one
    # that turns the manifest's half-reversed rows into a straight run; the
    # column direction was confirmed by eye in the viewer.
    #
    # Extended linearly to the whole connector so other skins work straight
    # away: pads 0..15 -> steps 15..0, pads 16..30 -> channels 14..0. Only pads
    # 7..24 are measured; provisioning a skin that uses others warns. Neither
    # run reaches mux channel 15 (pad 15 is step 0).
    if 0 <= pad <= 15:
        return 15 - pad                 # shift-register steps 15..0
    if 16 <= pad <= 30:
        return 32 + (30 - pad)          # mux channels 14..0
    raise ManifestError(f"pad {pad} is not on the NODE16 connector (pads 0..30)")


#: Pad -> line code, per board. The board reports its name in `?`.
BOARD_MAPS = {"READOUT32": readout_32x32_line, "NODE16": node16_line}


def unmeasured_pads(board, manifest):
    """Pads a skin uses that this board's map extends to rather than measured."""
    if board != "NODE16":
        return []
    return sorted(p for p in manifest["rp"] + manifest["cp"] if p not in NODE16_MEASURED_PADS)


def describe_lines(codes):
    """[31, 30, ..., 18] -> 'shift-register steps 31..18'."""
    sr = [c for c in codes if c < 32]
    mux = [c - 32 for c in codes if c >= 32]
    parts = []
    if sr:
        parts.append(f"shift-register steps {sr[0]}..{sr[-1]}")
    if mux:
        parts.append(f"mux channels {mux[0]}..{mux[-1]}")
    return " + ".join(parts)


def extract(manifest, pad_line=readout_32x32_line):
    """Pull the acquisition-relevant fields out and check they agree."""
    rows, cols = manifest["r"], manifest["c"]
    mask_rows = manifest["m"]
    pixels = manifest["pixels"]

    if not 1 <= rows <= MAX_ROWS:
        raise ManifestError(f"r = {rows}, outside 1..{MAX_ROWS}")
    if not 1 <= cols <= MAX_COLS:
        raise ManifestError(f"c = {cols}, outside 1..{MAX_COLS}")
    if len(mask_rows) != rows:
        raise ManifestError(f"m has {len(mask_rows)} rows, r says {rows}")
    for i, row in enumerate(mask_rows):
        if len(row) != cols:
            raise ManifestError(f"m[{i}] is {len(row)} wide, c says {cols}")
        if set(row) - {"0", "1"}:
            raise ManifestError(f"m[{i}] has characters other than 0/1")

    active = [(r, c) for r in range(rows) for c in range(cols)
              if mask_rows[r][c] == "1"]
    if len(active) != len(pixels):
        raise ManifestError(
            f"m has {len(active)} active taxels but pixels has {len(pixels)}")

    # pixels is the authority on which taxel is which, and the firmware indexes
    # frames by row-major position in the mask. Those two orders have to be the
    # same one, or sample k and pixels[k] are different taxels.
    for k, (px, (r, c)) in enumerate(zip(pixels, active)):
        if (px[2], px[3]) != (r, c):
            raise ManifestError(
                f"pixels[{k}] is at (row {px[2]}, col {px[3]}) but the "
                f"row-major walk of m expects (row {r}, col {c}); "
                f"pixels is not in row-major order")

    rp, cp = manifest["rp"], manifest["cp"]
    if len(rp) != rows:
        raise ManifestError(f"rp has {len(rp)} entries, r says {rows}")
    if len(cp) != cols:
        raise ManifestError(f"cp has {len(cp)} entries, c says {cols}")
    row_order = [pad_line(p) for p in rp]
    col_order = [pad_line(p) for p in cp]
    lines = row_order + col_order
    if len(set(lines)) != len(lines):
        raise ManifestError("two rows/columns land on the same connector line")

    # A taxel reads the same either way round, but one of its lines must be
    # driven and the other sensed. If a skin puts both on the same side of this
    # board, those taxels can never be read -- say so rather than scan a hole.
    unreadable = [(r, c) for r, c in active
                  if (row_order[r] >= 32) == (col_order[c] >= 32)]
    if unreadable:
        r, c = unreadable[0]
        side = "mux" if row_order[r] >= 32 else "shift register"
        raise ManifestError(
            f"{len(unreadable)} of {len(active)} taxels cannot be read on this "
            f"readout board: both of their lines land on the {side} (e.g. row "
            f"{r} on pad {rp[r]} and column {c} on pad {cp[c]}). This skin was "
            f"laid out for a different connector")

    pitch_x_um, pitch_y_um = derive_pitch_um(manifest)
    row_geom, col_geom = derive_geometry(manifest, rows, cols, active,
                                         pitch_x_um, pitch_y_um)

    # shear.b is parallel to pixels: bump index per active taxel, -1 for a
    # pressure-only taxel. The bump centres themselves are geometry and stay
    # here; only the grouping goes to the board.
    shear = manifest.get("shear")
    shear_groups = None
    if shear is not None and "b" in shear:
        b = shear["b"]
        if len(b) != len(pixels):
            raise ManifestError(
                f"shear.b has {len(b)} entries, pixels has {len(pixels)}")
        bump_count = len(shear.get("bumps", []))
        shear_groups = []
        for k, group in enumerate(b):
            if group == -1:
                shear_groups.append(NO_SHEAR)
                continue
            if not 0 <= group < max(bump_count, 1) and bump_count:
                raise ManifestError(
                    f"shear.b[{k}] = {group}, outside 0..{bump_count - 1}")
            if group >= NO_SHEAR:
                raise ManifestError(f"shear.b[{k}] = {group}, too large to encode")
            shear_groups.append(group)

    return {
        "rows": rows,
        "cols": cols,
        "row_order": row_order,
        "col_order": col_order,
        "row_geom": row_geom,
        "col_geom": col_geom,
        "active": active,
        "pitch_x_um": pitch_x_um,
        "pitch_y_um": pitch_y_um,
        "shear_groups": shear_groups,
    }


def build_config(spec, config_id):
    rows, cols = spec["rows"], spec["cols"]
    mask = bytearray((rows * cols + 7) // 8)
    for r, c in spec["active"]:
        bit = r * cols + c
        mask[bit >> 3] |= 1 << (bit & 7)

    shear = spec["shear_groups"]
    payload = (bytes(spec["row_order"]) + bytes(spec["col_order"]) +
               bytes(spec["row_geom"]) + bytes(spec["col_geom"]) + bytes(mask))
    if shear:
        payload += struct.pack(f"<{len(shear)}H", *shear)

    header = struct.pack(
        "<4sHBBIIHHII",
        MAGIC, VERSION, rows, cols,
        spec["pitch_x_um"], spec["pitch_y_um"],
        len(spec["active"]), len(shear) if shear else 0,
        config_id, len(payload))
    assert len(header) == HEADER_BYTES, len(header)

    body = header + payload
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


# ----- Link ------------------------------------------------------------------

def warn(message):
    print(f"warning: {message}", file=sys.stderr)


def find_port():
    candidates = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
    if not candidates:
        raise SystemExit("no USB CDC port found; pass --port")
    if len(candidates) > 1:
        raise SystemExit("several USB CDC ports found, pass --port:\n  " +
                         "\n  ".join(candidates))
    return candidates[0]


def find_bus_port(probe_s=1.0):
    """The port of an OpenTAC bus controller, or None if none is attached.

    Asks every USB CDC port `?`: a controller answers R,MCAPS, a board R,CAPS,
    and anything else (a phone, another device) nothing useful.
    """
    import serial
    for port in sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*")):
        try:
            link = serial.Serial(port, BAUD, timeout=0.1)
        except (OSError, serial.SerialException):
            continue
        try:
            time.sleep(0.2)
            link.reset_input_buffer()
            link.write(b"?\n")
            buf, deadline = b"", time.time() + probe_s
            while time.time() < deadline:
                buf += link.read(max(1, link.in_waiting))
                if b"R,MCAPS," in buf:
                    return port
                if b"R,CAPS," in buf:
                    break
        finally:
            link.close()
    return None


# Friendly names for the two enumerated parameters. Presentation only -- the
# board validates every value and refuses a mode it does not implement, so a
# stale name here produces a clean error rather than wrong behaviour.
TAC_MODES = {"raster": 0, "xamp_fixed": 1, "xamp_grow": 2}
LED_MODES = {"off": 0, "manual": 1, "identity": 2, "heartbeat": 3,
             "sensor": 4, "binary": 5}
ENUM_NAMES = {"TAC_MODE": TAC_MODES, "LED_MODE": LED_MODES}


class DeviceError(Exception):
    pass


G4_DEV_IDS = {0x468: "STM32G431/G441 (cat 2)", 0x469: "STM32G47x/G48x (cat 3)",
              0x479: "STM32G491/G4A1 (cat 4)"}
FLASH_STAGES = {1: "erase", 2: "program", 3: "verify"}


#: Board refusals that need a sentence to act on.
REFUSALS = {
    "NOBASE": "xampling needs a baseline first: zero the board (`zero`, or Z) "
              "with nothing touching the skin",
    "GROUPS": "this skin cannot be xampled: a shear group is too spread out to fill",
    "NOCFG": "no skin provisioned",
    # From a bus controller, about a node rather than from it.
    "NONODE": "the bus controller has no such node (opentac_device.py nodes lists them)",
    "OFFLINE": "that node stopped answering the bus controller; check its cable and power",
    "BUSY": "the bus controller is still sending that node earlier commands",
}


def explain_flash_error(reason):
    """`FLASH,2,00000080,...` -> a sentence. Raw text if it does not parse."""
    if reason in REFUSALS:
        return f"{reason}: {REFUSALS[reason]}"
    f = reason.split(",")
    if f[0] != "FLASH" or len(f) != 7:
        return reason
    stage, hal, sr, addr, dev, kb = int(f[1]), int(f[2], 16), int(f[3], 16), \
        int(f[4], 16), int(f[5], 16), int(f[6])
    chip = G4_DEV_IDS.get(dev, f"unknown G4 dev id {dev:#x}")
    return (f"flash {FLASH_STAGES.get(stage, stage)} failed at {addr:#010x}: "
            f"HAL error {hal:#x}, FLASH->SR {sr:#x}; chip {chip}, {kb} KB flash")


class Transport:
    """How to reach a board's command surface. Two kinds exist.

    The API above this seam is identical for both: a bus node runs the
    single-board firmware (tactile_imu_fast_cfg built with -DOT_BUS_NODE), so it
    answers the same command lines with the same replies. Only the plumbing
    differs:

                      | CdcTransport            | BusTransport (v2 bus)
        --------------+-------------------------+----------------------------
        port          | the board's own USB     | the Teensy controller's USB
        addressing    | the one board           | `@<n> <line>`, one node each
        lines back    | as the board wrote them | prefixed `<n>|`, frames
                      |                         | `<n>,<t_us>|` on one clock
        nodes         | exactly 1               | 1..18

    Replies are matched the same way for both (`_read_replies`), so a quirk
    fixed there is fixed for every board.
    """

    #: Seconds to wait for a reply. Raised around a flash commit.
    timeout = 5.0

    def command(self, text, node=0, until=None, match=None):
        raise NotImplementedError

    def readline(self, node=0):
        """The next line from `node`, or "" if none arrived for a moment."""
        raise NotImplementedError

    def reset_input_buffer(self):
        pass

    def close(self):
        pass

    def _read_chunked(self):
        """One raw line off the port, reading in chunks.

        pyserial inherits readline() from io.IOBase, which asks for one byte at
        a time: at ~190 frames/s of ~1 KB lines that is ~200k syscalls a second
        and four times the CPU of reading whatever is waiting and splitting it
        here. With two boards and a GUI on one interpreter, that was the
        difference between a responsive window and a badly lagging one.
        """
        while b"\n" not in self._buf:
            chunk = self.link.read(max(1, self.link.in_waiting))
            if not chunk:                      # read timeout: no complete line yet
                return ""
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("ascii", "replace").strip()

    def _read_replies(self, node, until=None, match=None):
        """Collect R, lines until `until`, or until one satisfies `match`.

        Replies are matched rather than counted. Some commands answer with more
        than one line, and a host that assumed one reply per command would fall
        a reply behind and then misread every answer after it -- which is how a
        `LED_BRIGHT` reply once came back as the value of `LED_MODE`.
        """
        replies, deadline = [], time.time() + self.timeout
        while time.time() < deadline:
            line = self.readline(node)
            if not line.startswith("R,"):
                continue
            if line.startswith("R,ERR,"):
                raise DeviceError(explain_flash_error(line.split(",", 2)[2]))
            replies.append(line)
            if match is not None:
                if match(line):
                    return replies
                if line == "R,END":
                    raise DeviceError(f"no matching reply to {self._sent!r}")
                continue
            if until is None or line == until:
                return replies
        raise DeviceError(f"no reply to {self._sent!r} in {self.timeout:.0f} s")


class CdcTransport(Transport):
    """One board on USB CDC, speaking the ASCII line protocol in ot_api.h."""

    def __init__(self, port=None, timeout=5.0):
        import serial  # imported late so `--help` works without pyserial
        self.link = serial.Serial(port or find_port(), BAUD, timeout=0.2)
        self.timeout = timeout
        self._sent = ""
        self._buf = b""
        time.sleep(0.3)          # let the CDC endpoint settle
        self.link.reset_input_buffer()

    def readline(self, node=0):
        return self._read_chunked()

    def reset_input_buffer(self):
        self._buf = b""
        self.link.reset_input_buffer()

    def command(self, text, node=0, until=None, match=None):
        self._sent = text
        self.link.write((text + "\n").encode("ascii"))
        self.link.flush()
        return self._read_replies(node, until, match)

    def close(self):
        self.link.close()


class BusTransport(Transport):
    """A bus controller (stm_test/v2/ot2_master) and the nodes behind it.

    The controller routes `@<n> <line>` to node n and prefixes whatever a node
    writes with its number. Lines are sorted into a queue per node as they are
    read, so a command to one node can wait for its reply while the others
    keep streaming. Node `None` is the controller itself: its own replies, and
    the J (joined) / L (lost) records, which are also kept in `events`.

    Not thread-safe. Talk to the nodes first, then read frames from one thread.
    """

    NODE_LINE = re.compile(r"^(\d+)(?:,(\d+))?\|(.*)$")
    #: Lines kept per node that nobody is reading yet. A node streaming frames
    #: while the host talks to another fills this; the oldest are dropped.
    QUEUE_LINES = 4096

    def __init__(self, port=None, timeout=5.0, link=None):
        if link is None:
            import serial
            port = port or find_bus_port()
            if port is None:
                raise DeviceError("no OpenTAC bus controller found; plug one in, or pass --port")
            link = serial.Serial(port, BAUD, timeout=0.2)
            time.sleep(0.3)
            link.reset_input_buffer()
        self.link = link
        self.timeout = timeout
        self._sent = ""
        self._buf = b""
        self._queues = {}
        #: node -> the controller clock (us) of the last frame line readline() returned
        self.last_t_us = {}
        #: J / L records seen, newest last
        self.events = deque(maxlen=256)

    def _queue(self, node):
        q = self._queues.get(node)
        if q is None:
            q = self._queues[node] = deque(maxlen=self.QUEUE_LINES)
        return q

    def _pump(self):
        """Read one line and sort it. (node, t_us, text), or None on a timeout."""
        line = self._read_chunked()
        if not line:
            return None
        m = self.NODE_LINE.match(line)
        if m:
            node, t_us = int(m.group(1)), (int(m.group(2)) if m.group(2) else None)
            return node, t_us, m.group(3)
        if line.startswith(("J,", "L,")):
            self.events.append(line)
        return None, None, line

    def readline(self, node=0):
        q = self._queue(node)
        deadline = time.time() + 0.2
        while not q:
            # Checked every line, not only on a quiet port: other nodes keep
            # streaming, and a caller waiting on its own deadline must get "".
            if time.time() >= deadline:
                return ""
            got = self._pump()
            if got is not None:
                self._queue(got[0]).append(got[1:])
        t_us, line = q.popleft()
        self.last_t_us[node] = t_us
        return line

    def readline_any(self):
        """The next line from anyone, as (node, t_us, text); None on a timeout."""
        for node, q in self._queues.items():
            if q:
                return (node,) + q.popleft()
        return self._pump()

    def reset_input_buffer(self):
        self._buf = b""
        self._queues.clear()
        self.link.reset_input_buffer()

    def command(self, text, node=0, until=None, match=None):
        self._sent = text if node is None else f"@{node} {text}"
        self.link.write((self._sent + "\n").encode("ascii"))
        self.link.flush()
        return self._read_replies(node, until, match)

    def list_nodes(self):
        """Every slot the controller knows, online or not."""
        nodes = []
        for line in self.command("N", node=None, until="R,END"):
            f = line.split(",")
            if f[1] == "NODE":
                nodes.append({"node": int(f[2]), "addr": int(f[3], 16), "uid": f[4],
                              "board": f[5], "online": f[6] == "1"})
        return nodes

    def close(self):
        self.link.close()


class Param:
    __slots__ = ("id", "name", "lo", "hi", "value")

    def __init__(self, pid, name, lo, hi, value):
        self.id, self.name, self.lo, self.hi, self.value = pid, name, lo, hi, value

    def __repr__(self):
        shown = self.value
        names = ENUM_NAMES.get(self.name, {})
        for label, number in names.items():
            if number == self.value:
                shown = f"{self.value} ({label})"
                break
        return f"{self.name:<14} {shown:<16} [{self.lo}..{self.hi}]  id {self.id}"


#: What an X frame puts in `taxels` for a taxel it did not read.
UNSAMPLED = -1


class Frame:
    """One F or X record: taxels in the manifest's `pixels` order, plus the IMU.

    An F record (raster) reads every taxel. An X record (xampling) reads only
    some: `sampled` lists their indices, `taxels` holds counts above the
    board's baseline for those and UNSAMPLED (-1) for the rest, so it is still
    one value per taxel in `pixels` order. `sampled` is None for raster.

    `t_us` is the bus controller's clock when the node published the frame --
    one clock for every node on a bus, so sensors can be lined up. None for a
    board on USB, where the host's receive time is the only clock there is.
    """
    __slots__ = ("index", "generation", "mode", "dt_us", "dropped",
                 "taxels", "sampled", "accel", "gyro", "quat", "euler", "t_us")

    def __init__(self, fields, active, sparse=False):
        self.t_us = None
        self.index, self.generation, self.mode = (int(v) for v in fields[:3])
        self.dt_us, self.dropped = int(fields[3]), int(fields[4])
        if sparse:
            # <n>,<mask hex>,<n values>: bit k of mask byte j is taxel 8j+k,
            # and the values follow in ascending taxel order.
            n, mask = int(fields[5]), bytes.fromhex(fields[6])
            self.sampled = [8 * j + k for j, byte in enumerate(mask)
                            for k in range(8) if byte >> k & 1]
            if len(self.sampled) != n or (self.sampled and self.sampled[-1] >= active):
                raise ValueError(f"X mask marks {len(self.sampled)} taxels, record says {n}")
            at = 7
            self.taxels = [UNSAMPLED] * active
            for taxel, value in zip(self.sampled, fields[at:at + n]):
                self.taxels[taxel] = int(value)
            at += n
        else:
            at = 5
            self.sampled = None
            self.taxels = [int(v) for v in fields[at:at + active]]; at += active
        self.accel = [int(v) for v in fields[at:at + 3]]; at += 3
        self.gyro = [int(v) for v in fields[at:at + 3]]; at += 3
        self.quat = [float(v) for v in fields[at:at + 4]]; at += 4
        self.euler = [float(v) for v in fields[at:at + 3]]

    def __repr__(self):
        read = len(self.taxels) if self.sampled is None else len(self.sampled)
        return (f"Frame({self.index}, gen {self.generation}, mode {self.mode}, "
                f"{read}/{len(self.taxels)} taxels, {self.dt_us} us)")


def parse_record(line, active):
    """An F or X line (prefix already stripped) as a Frame; None for anything else.

    A record whose field count does not add up is skipped with a warning rather
    than parsed into a frame that puts values on the wrong taxels.
    """
    sparse = line.startswith("X,")
    if not (sparse or line.startswith("F,")):
        return None
    fields = line.split(",")[1:]
    try:
        expected = (7 + int(fields[5]) if sparse else 5 + active) + 13
    except (IndexError, ValueError):
        expected = -1
    if len(fields) != expected:
        warn(f"skipping malformed frame: {len(fields)} fields, expected {expected}")
        return None
    try:
        return Frame(fields, active, sparse)
    except ValueError as exc:
        warn(f"skipping malformed frame: {exc}")
        return None


class OpenTacDevice:
    """A board, as a Python object -- on its own USB port, or a node on a bus.

    The board free-runs its data stream, so every reply arrives interleaved
    with V/F/M records; `_command` picks the reply out and discards the rest.
    A bus node is the same object with a BusTransport and its node number
    (OpenTacBus builds them); everything below works unchanged.
    """

    def __init__(self, port=None, timeout=5.0, transport=None, node=0):
        self._owns_transport = transport is None
        self.transport = transport or CdcTransport(port, timeout)
        self.node = node
        self.params = {}
        self.caps = {}
        try:
            self.refresh()
        except Exception:
            if self._owns_transport:
                self.transport.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        # A bus node shares its controller's port with every other node; the
        # OpenTacBus that opened it closes it.
        if self._owns_transport:
            self.transport.close()

    # --- transport ---------------------------------------------------------

    def _command(self, text, until=None, match=None):
        return self.transport.command(text, self.node, until, match)

    def _param_command(self, text, pid):
        """Send a command answered by R,PARAM and pick out this id's reply."""
        prefix = f"R,PARAM,{pid},"
        replies = self._command(text, match=lambda ln: ln.startswith(prefix))
        return int(replies[-1].split(",")[6])

    # --- capabilities and parameters ---------------------------------------

    def refresh(self):
        """Read the capability line and the whole parameter table.

        The surface is discovered from the board, never duplicated here, so
        this file cannot drift out of sync with the firmware driving it.
        """
        lines = self._command("?", until="R,END")
        for line in lines:
            f = line.split(",")
            if f[1] == "MCAPS":
                raise DeviceError("this port is an OpenTAC bus controller, not a board: "
                                  "use OpenTacBus, or --node N on the command line")
            if f[1] == "CAPS":
                self.caps = {
                    "api_version": int(f[2]), "max_rows": int(f[3]),
                    "max_cols": int(f[4]), "max_taxels": int(f[5]),
                    "tactile_modes": int(f[6], 16), "led_modes": int(f[7], 16),
                    # Modes that need a shear-equipped skin. Implemented is not
                    # the same as usable: the board refuses one of these on a
                    # pressure-only sensor.
                    "modes_need_shear": int(f[9], 16) if len(f) > 9 else 0,
                    # Older builds predate the field and were all readouts.
                    "board": f[10] if len(f) > 10 else "READOUT32",
                }
            elif f[1] == "PARAM":
                p = Param(int(f[2]), f[3], int(f[4]), int(f[5]), int(f[6]))
                self.params[p.name] = p
        return self.params

    def _resolve(self, name, value):
        if isinstance(value, str):
            # The CLI hands every value over as text, so "8" must mean 8. Only
            # text that is not a number is looked up as a setting name.
            try:
                return int(value)
            except ValueError:
                pass
            names = ENUM_NAMES.get(name, {})
            if value not in names:
                raise DeviceError(
                    f"{name} has no setting called {value!r}; "
                    f"try one of {sorted(names)} or a number")
            value = names[value]
        return int(value)

    def set(self, name, value):
        """Set one parameter. Returns what the board actually stored."""
        if name not in self.params:
            raise DeviceError(f"no parameter {name!r}; "
                              f"the board offers {sorted(self.params)}")
        p = self.params[name]
        p.value = self._param_command(f"p {p.id} {self._resolve(name, value)}", p.id)
        return p.value

    def set_imu(self, on):
        """Both IMU streams on or off (VIB_ENABLE, ORIENT_ENABLE). Returns `on`.

        The logging scripts default to off. The FIFO drain is I2C in the middle
        of the tactile scan, and on the 206B31A45143 readout the reads just
        after it spiked by ~600-750 counts (5% of the first read at an 8 us mux
        settle; none with the IMU off). Session state: a reboot turns it on.
        """
        for name in ("VIB_ENABLE", "ORIENT_ENABLE"):
            if self.set(name, int(bool(on))) != int(bool(on)):
                raise DeviceError(f"board refused {name} {int(bool(on))}")
        return bool(on)

    def get(self, name, refresh=True):
        p = self.params[name]
        if refresh:
            p.value = self._param_command(f"P {p.id}", p.id)
        return p.value

    __setitem__ = set
    __getitem__ = get

    def supported_tactile_modes(self, usable_only=False):
        """Modes this build implements; `usable_only` also requires the skin.

        A shear mode on a pressure-only skin is implemented but not usable, and
        the board refuses it -- so a host that offers it as a choice is offering
        an error.
        """
        modes = [m for m in range(16) if self.caps["tactile_modes"] >> m & 1]
        if usable_only and not self.has_shear:
            need = self.caps.get("modes_need_shear", 0)
            modes = [m for m in modes if not (need >> m) & 1]
        return modes

    @property
    def has_shear(self):
        """Whether the provisioned skin has shear bumps at all.

        Not a firmware property -- it belongs to the skin, and changes when a
        different sensor is provisioned.
        """
        stored = self.config()
        return bool(stored and stored["shear"])

    def supported_led_modes(self):
        return [m for m in range(8) if self.caps["led_modes"] >> m & 1]

    # --- actions -----------------------------------------------------------

    def color(self, r, g, b):
        """Manual LED colour. Only visible in LED_MODE manual."""
        self._command(f"c {r} {g} {b}")

    def stats(self):
        f = self._command("t")[0].split(",")
        return {"frames": int(f[2]), "vib_dropped": int(f[3]),
                "scan_us_max": int(f[4]), "loop_us_max": int(f[5]),
                "generation": int(f[6])}

    def reset_stats(self):
        self._command("z")

    def zero(self):
        """Capture the board's per-taxel baseline and noise for xampling.

        Nothing may touch the skin. The board scans XAMP_ZERO_FRAMES raster
        frames: the baseline is the mean of the first 16, and each taxel's noise
        is its highest reading above that. A taxel then triggers at its own
        noise plus XAMP_THRESH. It is session state -- lost on reboot, and
        discarded when the config or ROW/MUX_SETTLE_US changes -- so set the
        settle times first.
        """
        frames = self.params["XAMP_ZERO_FRAMES"].value if "XAMP_ZERO_FRAMES" in self.params else 64
        saved = self.transport.timeout
        # ~25 ms a frame on a full 32x32; allow for a slow skin and settle.
        self.transport.timeout = max(saved, 10.0 + frames * 0.1)
        try:
            reply = self._command("Z", match=lambda ln: ln.startswith("R,OK,Z"))[-1]
        finally:
            self.transport.timeout = saved
        f = [int(v) for v in reply.split(",")[3:]]
        keys = ("frames", "baseline_mean", "baseline_max", "noise_median", "noise_max", "noisy")
        return dict(zip(keys, f))

    def enter_dfu(self):
        """Reboot into the STM32 bootloader for reflashing. No BOOT0 needed."""
        self._command("B")

    def config(self):
        """The sensor DeviceConfig the board is holding, or None."""
        reply = self._command("G")[0]
        if reply == "R,NOCFG":
            return None
        f = reply.split(",")
        return {"version": int(f[2]), "rows": int(f[3]), "cols": int(f[4]),
                "active": int(f[5]), "pitch_x_um": int(f[6]),
                "pitch_y_um": int(f[7]), "shear": int(f[8]),
                "config_id": int(f[9], 16), "crc": int(f[10], 16),
                "bytes": int(f[11])}

    def erase(self):
        self._command("X")
        if self.config() is not None:
            raise DeviceError("board still reports a config after erase")

    def pad_line(self):
        """This board's pad -> line map."""
        board = self.caps.get("board", "READOUT32")
        if board not in BOARD_MAPS:
            raise DeviceError(f"no connector map for board {board!r}")
        return BOARD_MAPS[board]

    def provision(self, manifest_path, pad_line=None):
        """Derive a DeviceConfig from an OpenTAC manifest and store it."""
        raw = open(manifest_path, "rb").read()
        manifest = json.loads(raw)
        spec = extract(manifest, pad_line or self.pad_line())
        extended = unmeasured_pads(self.caps.get("board"), manifest) if pad_line is None else []
        if extended:
            warn(f"pads {extended[0]}..{extended[-1]} are extended, not measured, on "
                 f"{self.caps.get('board')}: check that a press lands where you press")
        config_id = zlib.crc32(raw) & 0xFFFFFFFF
        blob = build_config(spec, config_id)
        crc = struct.unpack("<I", blob[-4:])[0]

        self._command(f"S{len(blob)}")
        try:
            for offset in range(0, len(blob), CHUNK_BYTES):
                chunk = blob[offset:offset + CHUNK_BYTES]
                self._command(f"D{offset},{chunk.hex().upper()}")
            # Commit erases and reprograms flash, stalling the CPU and the USB
            # stack with it for tens of milliseconds.
            saved = self.transport.timeout
            self.transport.timeout = max(saved, 10.0)
            try:
                self._command("E")
            finally:
                self.transport.timeout = saved
        except DeviceError:
            try:
                self._command("A")
            except DeviceError:
                pass
            raise

        stored = self.config()
        if stored is None:
            raise DeviceError("board reports no config after commit")
        # The CRC covers every byte, so matching it is the whole verification.
        if stored["crc"] != crc or stored["config_id"] != config_id:
            raise DeviceError(
                f"stored config does not match: sent crc {crc:08X} "
                f"id {config_id:08X}, board has crc {stored['crc']:08X} "
                f"id {stored['config_id']:08X}")
        return spec, stored

    # --- streaming ---------------------------------------------------------

    def frames(self, limit=None):
        """Yield Frame objects. Needs a provisioned skin to produce anything."""
        stored = self.config()
        if stored is None:
            raise DeviceError("no skin provisioned; nothing to stream")
        active, seen = stored["active"], 0
        stamps = getattr(self.transport, "last_t_us", None)
        while limit is None or seen < limit:
            frame = parse_record(self.transport.readline(self.node), active)
            if frame is None:
                continue
            if stamps is not None:
                frame.t_us = stamps.get(self.node)
            seen += 1
            yield frame


def _terminal_keys():
    """Single keypresses from the terminal, no Enter needed; lines if not a terminal."""
    if not sys.stdin.isatty():
        for line in sys.stdin:                  # piped: one line per key, empty = Enter
            yield line.rstrip("\n")[:1]
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            yield sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class OpenTacBus:
    """Every sensor on a bus controller, each an OpenTacDevice.

        with OpenTacBus() as bus:                # autodetects the port
            for dev in bus.devices:              # one per online node
                print(dev.node, dev.config())
            bus[0].provision("manifest_a.json")  # exactly as for a USB board
            bus[1]["XAMP_M"] = 64
            for node, frame in bus.frames():     # every node's frames, in arrival order
                print(node, frame.t_us, max(frame.taxels))

    A node is a whole single board -- provision(), parameters, zero(),
    xampling -- reached through the controller instead of its own USB port.
    Nodes boot with the IMU off, tactile streaming every taxel, xampling off.
    """

    def __init__(self, port=None, timeout=5.0, link=None):
        self.transport = BusTransport(port, timeout, link=link)
        try:
            caps = self.transport.command("?", node=None, until="R,END")
            mcaps = [c for c in caps if c.startswith("R,MCAPS,")]
            if not mcaps:
                raise DeviceError("this port did not answer as an OpenTAC bus controller")
            self.version = int(mcaps[0].split(",")[2])
            self.nodes = self.transport.list_nodes()
            self.devices = [OpenTacDevice(transport=self.transport, node=n["node"])
                            for n in self.nodes if n["online"]]
        except Exception:
            self.transport.close()
            raise

    def __getitem__(self, node):
        for dev in self.devices:
            if dev.node == node:
                return dev
        known = [d.node for d in self.devices]
        raise DeviceError(f"no online node {node}; online: {known}")

    def __len__(self):
        return len(self.devices)

    def __iter__(self):
        return iter(self.devices)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.transport.close()

    def pick(self, colour=(255, 0, 0), keys=None):
        """Choose a node by its LED: one lights up, Space moves on, Enter picks it.

        Node numbers are invisible on the bench, but an LED is not. Each node's
        LED goes dark except the candidate's, which lights `colour`; every LED
        goes back to its own mode afterwards. Returns the chosen OpenTacDevice,
        or None if cancelled (q). `keys` is an iterable of keys, for scripts and
        tests; by default they are read from the terminal.
        """
        if not self.devices:
            raise DeviceError("no online node to pick from")
        saved = {d.node: d.get("LED_MODE") for d in self.devices}
        keys = iter(keys) if keys is not None else _terminal_keys()
        try:
            for d in self.devices:
                d.set("LED_MODE", "manual")
                d.color(0, 0, 0)
            k = 0
            while True:
                for j, d in enumerate(self.devices):
                    if j == k:
                        d.color(*colour)
                    elif j == (k - 1) % len(self.devices):
                        d.color(0, 0, 0)          # the one we just left
                dev = self.devices[k]
                stored = dev.config()
                skin = (f"skin {stored['config_id']:08X}, {stored['active']} taxels"
                        if stored else "no skin")
                # \033[K clears the rest of the line, so a shorter status does not
                # leave the tail of the previous one behind.
                print(f"\r\033[K  lit: node {dev.node} ({dev.caps.get('board')}, {skin})"
                      f"   Space next · Enter choose · q cancel", end="", flush=True)
                key = next(keys, "q")
                if key in ("\r", "\n", ""):
                    print()
                    return dev
                if key in ("q", "\x1b", "\x03"):
                    print()
                    return None
                k = (k + 1) % len(self.devices)
        finally:
            # Leave no pick colour behind. A board that was in manual mode gets
            # its mode back but stays dark: its old colour cannot be read back.
            for d in self.devices:
                d.color(0, 0, 0)
                d.set("LED_MODE", saved[d.node])

    def frames(self, limit=None):
        """Yield (node, Frame) from every provisioned node, as they arrive.

        Each frame's `t_us` is on the controller's clock, shared by all nodes.
        Reads the port directly, so ask the nodes for anything first.
        """
        active = {}
        for dev in self.devices:
            stored = dev.config()
            if stored is not None:
                active[dev.node] = stored["active"]
        if not active:
            raise DeviceError("no node on this bus holds a skin; provision one first")
        seen = 0
        while limit is None or seen < limit:
            got = self.transport.readline_any()
            if got is None or got[0] not in active:
                continue
            node, t_us, line = got
            frame = parse_record(line, active[node])
            if frame is None:
                continue
            frame.t_us = t_us
            seen += 1
            yield node, frame


# ----- CLI -------------------------------------------------------------------

def describe_config(config, indent="  "):
    lines = [
        f"version      {config['version']}",
        f"array        {config['rows']} x {config['cols']}",
        f"active       {config['active']} taxels",
        f"pitch        {config['pitch_x_um'] / 1000:.3f} x "
        f"{config['pitch_y_um'] / 1000:.3f} mm",
        f"shear        {config['shear']} taxels grouped"
        if config["shear"] else "shear        none (pressure only)",
        f"config id    {config['config_id']:08X}",
        f"crc32        {config['crc']:08X}",
        f"size         {config['bytes']} bytes",
    ]
    return "\n".join(indent + line for line in lines)


def cmd_provision(args, dev):
    raw = open(args.manifest, "rb").read()
    # The pad map belongs to the board: ask the attached one, or --board for a
    # dry run with nothing attached.
    pad_line = BOARD_MAPS[args.board] if dev is None else dev.pad_line()
    spec = extract(json.loads(raw), pad_line)
    extended = unmeasured_pads(args.board, json.loads(raw)) if dev is None else []
    if extended:
        warn(f"pads {extended[0]}..{extended[-1]} are extended, not measured, on {args.board}")
    blob = build_config(spec, zlib.crc32(raw) & 0xFFFFFFFF)

    shear = spec["shear_groups"]
    if shear:
        groups = {g for g in shear if g != NO_SHEAR}
        pressure_only = sum(1 for g in shear if g == NO_SHEAR)
        note = f"{len(shear) - pressure_only} taxels in {len(groups)} shear groups"
        if pressure_only:
            note += f", {pressure_only} pressure-only"
    else:
        note = "no shear"
    print(f"{os.path.basename(args.manifest)}: "
          f"{spec['rows']}x{spec['cols']}, {len(spec['active'])} active taxels, "
          f"pitch {spec['pitch_x_um'] / 1000:.3f} x "
          f"{spec['pitch_y_um'] / 1000:.3f} mm, {note}")
    print(f"connector: rows -> {describe_lines(spec['row_order'])}; "
          f"columns -> {describe_lines(spec['col_order'])}")
    print(f"DeviceConfig: {len(blob)} bytes")

    if args.out:
        open(args.out, "wb").write(blob)
        print(f"written to {args.out}")
    if args.dry_run:
        return 0

    _, stored = dev.provision(args.manifest, pad_line)
    print("verified, stored config matches:")
    print(describe_config(stored))
    return 0


def cmd_info(args, dev):
    print(f"board {dev.caps['board']}, API version {dev.caps['api_version']}, "
          f"up to {dev.caps['max_rows']}x{dev.caps['max_cols']} "
          f"({dev.caps['max_taxels']} taxels)")
    print(f"tactile modes {dev.supported_tactile_modes()}, "
          f"LED modes {dev.supported_led_modes()}")
    stored = dev.config()
    if stored is None:
        print("no skin provisioned; tactile acquisition is disabled")
        return 1
    print("stored skin:")
    print(describe_config(stored))
    s = dev.stats()
    print(f"  generation   {s['generation']}")
    print(f"  frames       {s['frames']} "
          f"(scan max {s['scan_us_max']} us, loop max {s['loop_us_max']} us)")
    return 0


def cmd_erase(args, dev):
    dev.erase()
    print("erased; tactile acquisition is disabled until reprovisioned")
    return 0


def cmd_dfu(args, dev):
    dev.enter_dfu()
    print("rebooting into DFU; flash with:")
    print("  dfu-util -a 0 -d 0483:df11 -s 0x08000000:leave -D <sketch>.ino.bin")
    return 0


def cmd_params(args, dev):
    print("parameters (session config -- not persisted, re-asserted each boot):")
    for name in sorted(dev.params, key=lambda n: dev.params[n].id):
        print(f"  {dev.params[name]}")
    return 0


def cmd_set(args, dev):
    stored = dev.set(args.name, args.value)
    print(f"  {dev.params[args.name]}")
    if str(stored) != str(args.value) and args.value not in ENUM_NAMES.get(args.name, {}):
        warn(f"{args.name} was coerced to {stored}")
    return 0


def describe_zero(z):
    return (f"zeroed over {z['frames']} frames: baseline mean {z['baseline_mean']}, "
            f"max {z['baseline_max']}; noise median <={z['noise_median']}, max "
            f"{z['noise_max']}; {z['noisy']} taxels with noise >= 100 counts")


def cmd_zero(args, dev):
    z = dev.zero()
    print(describe_zero(z))
    return 0


def cmd_stream(args, dev):
    for frame in dev.frames(limit=args.count):
        peak = max(frame.taxels) if frame.taxels else 0
        read = "" if frame.sampled is None else f"  read {len(frame.sampled):4}"
        print(f"{frame.index:>7} gen {frame.generation} mode {frame.mode}  "
              f"{1e6 / frame.dt_us:6.1f} fps  peak {peak:4}{read}  "
              f"rpy {frame.euler[0]:7.2f} {frame.euler[1]:7.2f} {frame.euler[2]:7.2f}")
    return 0


def cmd_nodes(args, bus):
    """The bus controller's nodes and the skin each one holds."""
    print(f"bus controller, protocol v{bus.version}: {len(bus.nodes)} node(s)")
    for n in bus.nodes:
        state = "online" if n["online"] else "OFFLINE"
        line = f"  node {n['node']:2}  {n['board']:<9}  uid {n['uid']}  {state}"
        if n["online"]:
            stored = bus[n["node"]].config()
            line += (f"  skin {stored['config_id']:08X}: {stored['rows']}x{stored['cols']}, "
                     f"{stored['active']} taxels" if stored else "  no skin")
        print(line)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", help="serial port (autodetected if omitted)")
    parser.add_argument("--node",
                        help="talk to node N on a bus controller instead of a USB board; "
                             "`pick` lights the nodes' LEDs one at a time to choose")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("nodes", help="list the nodes on a bus controller"
                   ).set_defaults(func=cmd_nodes)

    p = sub.add_parser("provision", help="describe a skin to the board")
    p.add_argument("manifest", help="OpenTAC manifest JSON")
    p.add_argument("--out", help="also write the binary config here")
    p.add_argument("--dry-run", action="store_true",
                   help="build and report without opening the port")
    p.add_argument("--board", choices=sorted(BOARD_MAPS), default="READOUT32",
                   help="connector map for a --dry-run (a live board reports its own)")
    p.set_defaults(func=cmd_provision)

    sub.add_parser("info", help="capabilities and the stored skin"
                   ).set_defaults(func=cmd_info)
    sub.add_parser("erase", help="forget the stored skin"
                   ).set_defaults(func=cmd_erase)
    sub.add_parser("params", help="the whole tunable surface"
                   ).set_defaults(func=cmd_params)
    sub.add_parser("dfu", help="reboot into the bootloader for reflashing"
                   ).set_defaults(func=cmd_dfu)

    p = sub.add_parser("set", help="set one parameter")
    p.add_argument("name")
    p.add_argument("value")
    p.set_defaults(func=cmd_set)

    sub.add_parser("zero", help="capture the xampling baseline (nothing touching)"
                   ).set_defaults(func=cmd_zero)

    p = sub.add_parser("stream", help="watch frames go by")
    p.add_argument("-n", "--count", type=int, help="stop after this many")
    p.set_defaults(func=cmd_stream)

    args = parser.parse_args(argv)

    # provision --dry-run is the one path that must work with no board attached.
    dev = bus = None
    try:
        if args.func is cmd_nodes or args.node is not None:
            bus = OpenTacBus(args.port)
            if args.func is cmd_nodes:
                dev = bus
            elif args.node == "pick":
                print("which board? its LED is lit red")
                dev = bus.pick()
                if dev is None:
                    raise SystemExit("cancelled")
                print(f"node {dev.node}")
            elif args.node.isdigit():
                dev = bus[int(args.node)]
            else:
                raise SystemExit(f"--node takes a number or `pick`, not {args.node!r}")
        elif not (args.func is cmd_provision and args.dry_run):
            dev = OpenTacDevice(args.port)
        return args.func(args, dev)
    except (ManifestError, DeviceError) as exc:
        raise SystemExit(f"error: {exc}")
    except KeyError as exc:
        raise SystemExit(f"error: manifest is missing field {exc}")
    finally:
        if bus is not None:
            bus.close()
        elif dev is not None:
            dev.close()


if __name__ == "__main__":
    sys.exit(main())
