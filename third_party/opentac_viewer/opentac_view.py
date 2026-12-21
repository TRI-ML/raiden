#!/usr/bin/env python3
"""Live heatmap of an OpenTAC skin, drawn where the taxels physically are.

    python3 opentac_view.py manifest_foot.json
    python3 opentac_view.py manifest_foot.json --mux-settle 8
    python3 opentac_view.py manifest_foot.json --shear     # shear arrows per bump
    python3 opentac_view.py manifest_foot.json --shear --shear-shift-rows 1
    python3 opentac_view.py manifest_foot.json --shear --shear-ratio   # tilt, not size
    python3 opentac_view.py manifest_foot.json --snapshot foot.png
    python3 opentac_view.py manifest_32x32.json --mux-settle 8 --xample grow --m 64
    python3 opentac_view.py manifest_triangle.json --mux-settle 8 --force v2   # N per taxel
    python3 opentac_view.py manifest_leap_palm.json --save --description "tape roll, rolled edge-on"

With --force VELOSTAT each taxel is drawn in newtons from opentac_force.py's
calibration for this skin's design (pitch and electrode gap from the manifest)
and that velostat; the title shows the frame total. Press b with nothing
touching first: the curve is on counts above the zero.

With --xample the board runs OpenTAC-Xampling instead of a raster scan. It
zeroes itself first (keep hands off for a moment), then streams sparse frames:
taxels it did not read this frame are drawn in the "unsampled" colour, and the
values it did read are counts above that board-side baseline.

The board and the screen need different halves of the manifest. The board was
given what it needs to SCAN (which taxels exist, how to reach them) when it was
provisioned. The screen needs what the board never gets: where each taxel
sits, from `pixels`. Frames arrive in `pixels` order, so sample k is drawn at
pixels[k] -- no reshaping on this side at all.

Passing a manifest says "this is the sensor attached". The board cannot find
that out for itself -- there is no id on the skin -- so after a swap it keeps
scanning with the previous skin's layout until told otherwise, producing frames
that look plausible and mean nothing. So before drawing, this compares the
board's config id (the CRC-32 of the manifest it was provisioned from) against
this manifest, and if they differ it SENDS this manifest to the board. Plugging
in a new sensor is therefore: swap it, run this with its manifest. Pass
--no-provision to refuse instead of sending, e.g. to check what a board holds.

With --save, Enter starts and stops a take: every frame the reader sees
between the two presses (not the ~30 a second the window draws) is written to
<outdir>/<timestamp>[_slug]/ as tactile.npz, a copy of the manifest, and
take.json. --description is free text stored in take.json, and its first words
become the folder's slug. The npz carries the skin's geometry -- taxel centres
in mm, taxel size, outline -- next to the counts, so a take says by itself
where on a physical skin each number was read, which is what puts two different
skins' takes on one metric scale. See the `notes` in take.json.

Keys:  b  zero against the current frames (baseline); with --xample, re-zero
          the board instead -- nothing touching
       c  clear the baseline (raster only)
       a  toggle autoscale
       s  toggle shear arrows and bump boxes (skins with shear bumps)
       x  toggle just the bump boxes
       d  toggle a dark plot background (or start dark with --dark)
   Enter start / stop a take (--save only)
       q  quit
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opentac_device import (OpenTacDevice, DeviceError, ManifestError,  # noqa: E402
                            build_config, derive_pitch_um, describe_zero, extract)

BASELINE_FRAMES = 30
TAKE_FORMAT = "opentac_view_take/1"   # what a take.json is; bump if the layout changes
DEFAULT_TAKE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
RATIO_FULL_TILT = 1 / np.sqrt(2)   # a 2x2 with all its load on one side, in --shear-ratio
UNSAMPLED_COLOR = "#3a6ea5"   # below the colour scale: xampling did not read it
# Shear overlay. Arrows green, because inferno (black-purple-red-yellow) has
# none, so an arrow reads at every pressure; outlined in black so it holds on
# the yellow core too. Bump boxes stay cyan, a different hue from the arrows --
# when both were cyan, 256 boxes on a 32x32 skin drowned the arrows. `x` hides
# the boxes alone.
SHEAR_ARROW_COLOR = "#39ff6a"
BUMP_OUTLINE_COLOR = "cyan"
# Plot background for `d` / --dark. On a dense skin the white showing between
# taxels makes a grid of its own; near-black merges it into the colour scale's
# low end, so only the pressure stands out.
DARK_BACKGROUND = "0.12"


def check_board_matches(dev, manifest_path, raw, pixels, provision):
    """Make the board hold this manifest's config, or refuse.

    Compares the CRC of the WHOLE config the board holds against the one this
    manifest produces on this board -- not just the manifest id. The config
    also carries the board's connector map, so a map fix (or a config format
    change) re-provisions on the next run instead of being silently skipped
    because the manifest file itself did not change.
    """
    want_id = zlib.crc32(raw) & 0xFFFFFFFF
    try:
        spec = extract(json.loads(raw), dev.pad_line())
    except ManifestError as exc:
        raise SystemExit(f"{os.path.basename(manifest_path)}: {exc}")
    blob = build_config(spec, want_id)
    want_crc = struct.unpack("<I", blob[-4:])[0]
    stored = dev.config()
    if stored is not None and stored["crc"] == want_crc:
        if stored["active"] != len(pixels):
            raise SystemExit(f"board reports {stored['active']} taxels, "
                             f"manifest has {len(pixels)}")
        return stored

    if stored is None:
        held = "no skin"
    elif stored["config_id"] == want_id:
        held = "this manifest laid out with an older connector map or format"
    else:
        held = f"a different skin (id {stored['config_id']:08X})"
    name = os.path.basename(manifest_path)
    if not provision:
        raise SystemExit(
            f"the board holds {held}, not {name} (id {want_id:08X}).\n"
            f"Drawing its frames with this manifest's geometry would put every "
            f"taxel in the wrong place.\nRe-run without --no-provision to send "
            f"this manifest to the board.")
    print(f"board held {held}; sending {name} to it...")
    _, stored = dev.provision(manifest_path)
    print(f"  stored and verified: {stored['rows']}x{stored['cols']}, "
          f"{stored['active']} taxels, id {stored['config_id']:08X}")
    return stored


class FrameReader(threading.Thread):
    """Reads frames as fast as they come; the plot only ever takes the newest.

    The board streams far faster than a window can redraw, so decoupling the
    two keeps the serial buffer drained -- a plot that read one frame per redraw
    would fall seconds behind the sensor.
    """

    def __init__(self, dev, sink=None):
        super().__init__(daemon=True)
        self.dev = dev
        self.lock = threading.Lock()
        self.latest = None
        self.recent = []
        self.fps = 0.0
        self.rebooted = False
        self.error = None
        # An open Take, or None. Set here rather than in the redraw: the board
        # streams many frames per redraw, so a take built from what the window
        # drew would keep a tenth of them, unevenly.
        self.sink = sink
        self._halt = threading.Event()

    def run(self):
        count, t0, last_gen = 0, time.time(), None
        try:
            for frame in self.dev.frames():
                if self._halt.is_set():
                    return
                values = np.asarray(frame.taxels, dtype=float)
                now = time.time()
                with self.lock:
                    self.latest = (frame, values)
                    self.recent.append(values)
                    del self.recent[:-BASELINE_FRAMES]
                    if self.sink is not None:
                        self.sink.add(now, frame, values)
                    # A generation that goes backwards means the board reset
                    # and dropped its session settings (v1/API.md 2.7).
                    if last_gen is not None and frame.generation < last_gen:
                        self.rebooted = True
                last_gen = frame.generation
                count += 1
                if time.time() - t0 >= 1.0:
                    self.fps, count, t0 = count / (time.time() - t0), 0, time.time()
        except Exception as exc:          # surfaced in the window title
            self.error = exc

    def stop(self):
        self._halt.set()


def slugify(text, limit=40):
    """The first words of a description, as a folder-name suffix."""
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:limit].rstrip("_")


def take_geometry(view):
    """The drawn skin's physical layout, as plain arrays to store beside the counts.

    From the VIEW manifest (display_manifest's), so a simplified skin stores
    where its taxels really are rather than the regular grid the board scans.
    """
    pixels = view["pixels"]
    return dict(
        xy=np.array([[p[0], p[1]] for p in pixels], dtype=float),
        grid_rc=np.array([[p[2], p[3]] for p in pixels], dtype=np.int32),
        taxel_wh=np.array([view["w"], view["h"]], dtype=float),
        pixel_rot_deg=float(view.get("pixel_rot_deg", 0.0) or 0.0),
        outline=np.array(view.get("outline") or [], dtype=float).reshape(-1, 2))


class Take:
    """Frames between two Enter presses, and enough context to read them later.

    Collected in the reader thread and written when the take stops. Values are
    kept as int16 as they arrive (a float64 copy of a 32x32 skin at 1 kHz is
    8 MB a second); xampling's -1 for "not read this frame" is kept as a
    separate boolean mask, so a genuine -1 count stays a -1 count.
    """

    def __init__(self, outdir, description, context, geometry, manifest_path):
        self.outdir = outdir
        self.description = description or ""
        self.context = context
        self.geometry = geometry
        self.manifest_path = manifest_path
        self.t_start = time.time()
        self.t, self.raw, self.meta, self.imu, self.sampled = [], [], [], [], []

    def add(self, t, frame, values):
        """Called from the reader thread, under its lock. Keep it cheap."""
        self.t.append(t)
        self.raw.append(values.astype(np.int16))
        self.meta.append((frame.index, frame.generation, frame.dt_us, frame.dropped))
        self.imu.append(frame.accel + frame.gyro + frame.quat + frame.euler)
        self.sampled.append(frame.sampled)

    def __len__(self):
        return len(self.t)

    def _dir(self):
        stem = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.t_start))
        slug = slugify(self.description)
        name = f"{stem}_{slug}" if slug else stem
        path = os.path.join(self.outdir, name)
        n = 2
        while os.path.exists(path):          # two takes inside one second
            path = os.path.join(self.outdir, f"{name}_{n}")
            n += 1
        return path

    def save(self, t_stop, baseline):
        """Write the take; returns its directory, or None if it caught no frames."""
        if not self.t:
            return None
        path = self._dir()
        os.makedirs(path)
        n_taxels = len(self.raw[0])
        raw = np.stack(self.raw)
        t = np.asarray(self.t, dtype=float)
        meta = np.asarray(self.meta, dtype=np.int64)
        imu = np.asarray(self.imu, dtype=float)
        arrays = dict(
            raw=raw, t_host=t, frame_id=meta[:, 0], generation=meta[:, 1].astype(np.int32),
            dt_us=meta[:, 2].astype(np.uint32), dropped=meta[:, 3].astype(np.int32),
            accel=imu[:, 0:3], gyro=imu[:, 3:6], quat=imu[:, 6:10], euler=imu[:, 10:13],
            **self.geometry)
        # Raster reads every taxel, so a mask would be all-true: only store one
        # when the board was xampling and it means something.
        if any(s is not None for s in self.sampled):
            mask = np.zeros((len(raw), n_taxels), dtype=bool)
            for k, s in enumerate(self.sampled):
                mask[k, s if s is not None else slice(None)] = True
            arrays["sampled"] = mask
        if baseline is not None:
            arrays["baseline"] = np.asarray(baseline, dtype=np.float32)
        np.savez_compressed(os.path.join(path, "tactile.npz"), **arrays)
        shutil.copyfile(self.manifest_path, os.path.join(path, "manifest.json"))

        span = float(t[-1] - t[0])
        info = dict(self.context)
        info.update(
            format=TAKE_FORMAT, take=os.path.basename(path), description=self.description,
            t_start=self.t_start, t_stop=t_stop, duration_s=t_stop - self.t_start,
            n_frames=len(t), n_taxels=n_taxels,
            fps=(len(t) - 1) / span if span > 0 else None,
            missing_frames=int(meta[-1, 0] - meta[0, 0] + 1 - len(t)),
            dropped_by_board=int(meta[:, 3].max()) - int(meta[:, 3].min()),
            baseline=("subtracted on screen only; stored in the npz as `baseline`"
                      if baseline is not None else
                      "none: the board's own zero, for xampling, or no zero at all"),
            files=["tactile.npz", "manifest.json", "take.json"],
            notes=dict(
                clock="t_host is Mac unix time (s) when the frame's last byte arrived; "
                      "the scan happened over the dt_us before it",
                units="raw is ADC counts, unfiltered, as the board sent them. In raster that "
                      "is an absolute 12-bit reading; with xampling it is already counts above "
                      "the board's own zero, and `sampled` says which taxels a frame read "
                      "(raw is -1 elsewhere). --force is NOT applied here: recompute newtons "
                      "from raw with opentac_force.SkinForce(manifest, force.velostat)",
                ordering="raw[k, j] is taxel j of frame k, in the manifest's `pixels` order. "
                         "Taxel j sits at xy[j] mm and is taxel_wh mm across, so a take "
                         "carries its own physical scale: two skins with different pitches "
                         "land on one mm grid without needing their manifests",
                geometry="xy/outline are the DRAWN layout (pixels_true for a simplified skin, "
                         "else pixels), in the manifest's mm frame. pixel_rot_deg turns each "
                         "taxel about its own centre"))
        with open(os.path.join(path, "take.json"), "w") as f:
            json.dump(info, f, indent=2)
        return path


def shifted_groups(pix, group, centres, pitch_x, pitch_y, shift_rows, shift_cols):
    """Re-pair taxels under the manifest's bump lattice moved by whole taxels.

    The manifest's grouping follows from where OpenTactileCAD anchored its bump
    lattice. With an odd number of rows one row is left over, and the foot's
    manifest pairs from the cable end, leaving the far row as half-bumps. A bump
    sheet paired from the other end sits one row over from that, so every 2x2
    straddles two of the manifest's groups and the arrows come out wrong.

    This keeps the manifest's bump spacing and moves the lattice origin by
    `shift_rows` taxel pitches (positive = toward the cable) and `shift_cols`
    (positive = +x), then gives every grouped taxel to its nearest lattice
    centre. Taxels the manifest marks pressure-only (-1) stay that way.
    """
    grouped = group >= 0
    xs = np.unique(np.round(centres[:, 0], 6))
    ys = np.unique(np.round(centres[:, 1], 6))
    sx = float(np.min(np.diff(xs))) if len(xs) > 1 else 2 * pitch_x
    sy = float(np.min(np.diff(ys))) if len(ys) > 1 else 2 * pitch_y
    x0 = centres[0, 0] + shift_cols * pitch_x
    y0 = centres[0, 1] - shift_rows * pitch_y
    cell = np.stack([np.round((pix[grouped, 0] - x0) / sx),
                     np.round((pix[grouped, 1] - y0) / sy)], axis=1).astype(int)
    cells, inverse = np.unique(cell, axis=0, return_inverse=True)
    new_group = np.full(len(pix), -1)
    new_group[grouped] = np.asarray(inverse).ravel()
    new_centres = np.stack([x0 + cells[:, 0] * sx, y0 + cells[:, 1] * sy], axis=1)
    return new_group, new_centres


def display_manifest(manifest):
    """What to DRAW: a simplified manifest's true layout, else the manifest itself.

    simplify_manifest.py snaps a hand-laid skin onto one regular grid, because
    the board places taxels by grid index x pitch and a hand-laid layout is not
    one grid. It keeps where the taxels really sit in `pixels_true`, index-
    parallel to `pixels` -- so frame order is unchanged -- and the real outline
    in `outline_true`. The board is still sent the grid; only the drawing, and
    the shear directions, which are geometry, come from the true layout.
    """
    true = manifest.get("pixels_true")
    if not true:
        return manifest
    if [p[2:4] for p in true] != [p[2:4] for p in manifest["pixels"]]:
        raise SystemExit("pixels_true is not index-parallel to pixels; re-run simplify_manifest.py")
    view = dict(manifest, pixels=true)
    if "pixel_rot_deg_true" in manifest:        # the board's copy was turned square
        view["pixel_rot_deg"] = manifest["pixel_rot_deg_true"]
    if manifest.get("outline_true"):
        view["outline"] = manifest["outline_true"]
    shear = manifest.get("shear")
    if shear and shear.get("bumps"):
        xy = np.array([p[:2] for p in true], dtype=float)
        b = np.asarray(shear["b"])
        view["shear"] = dict(shear, bumps=[xy[b == g].mean(axis=0).tolist() if (b == g).any() else c
                                           for g, c in enumerate(shear["bumps"])])
    return view


class ShearField:
    """One shear vector per bump, exactly as the manifest defines it.

    From the manifest's own readme: "Shear direction is the differential across
    the taxels of one group, signed by (pixel - bump centre); a group of fewer
    than 4 is a block the outline cut short and is degenerate on any axis with
    taxels on one side only."

    So each taxel under a bump pulls that bump's vector along its unit direction
    from the bump centre, weighted by its reading. On a 2x2 group that is
    (right - left, top - bottom). A component is zeroed on any axis where the
    group's taxels all sit on one side, since no difference exists there.

    This is a proxy -- a difference of ADC counts, not a calibrated force -- and
    it only measures shear with the bump sheet on the skin. Which way a real
    sideways push tips it depends on the bump mechanics; the sign here is the
    manifest's convention.
    """

    def __init__(self, manifest, shift_rows=0, shift_cols=0):
        shear = manifest.get("shear") or {}
        if not shear.get("bumps") or "b" not in shear:
            raise ValueError("this skin's manifest has no shear bumps")
        pix = np.array([[p[0], p[1]] for p in manifest["pixels"]], dtype=float)
        group = np.asarray(shear["b"])
        self.centres = np.asarray(shear["bumps"], dtype=float)
        if shift_rows or shift_cols:
            pitch_x_um, pitch_y_um = derive_pitch_um(manifest)
            group, self.centres = shifted_groups(pix, group, self.centres,
                                                 pitch_x_um / 1000.0, pitch_y_um / 1000.0,
                                                 shift_rows, shift_cols)
        n_bumps = len(self.centres)
        # Per taxel: its bump and its unit direction from that bump's centre.
        # Summed per bump with bincount rather than a bumps x taxels matrix
        # product: each bump has at most four taxels, and numpy 2.0's matmul on
        # macOS Accelerate raises spurious divide-by-zero warnings every frame.
        self.member = np.nonzero(group >= 0)[0]
        self.group = group[self.member]
        self.member_xy = pix[self.member]
        d = pix[self.member] - self.centres[self.group]
        norm = np.linalg.norm(d, axis=1)
        norm[norm == 0] = 1.0
        self.ux, self.uy = d[:, 0] / norm, d[:, 1] / norm
        eps = 1e-6
        self.valid = np.zeros((n_bumps, 2), dtype=bool)
        for g in range(n_bumps):
            dg = d[self.group == g]
            if len(dg):
                self.valid[g] = [(dg[:, 0] > eps).any() and (dg[:, 0] < -eps).any(),
                                 (dg[:, 1] > eps).any() and (dg[:, 1] < -eps).any()]
        self.degenerate = int((~self.valid.all(axis=1)).sum())
        if n_bumps > 1:   # arrow scale: one bump spacing
            dist = np.linalg.norm(self.centres[:, None] - self.centres[None], axis=2)
            np.fill_diagonal(dist, np.inf)
            self.spacing = float(np.median(dist.min(axis=1)))
        else:
            self.spacing = 5.0

    def vectors(self, values, min_total, ratio=False):
        """(sx, sy, total) per bump; bumps below min_total get no arrow.

        ratio: divide each bump's vector by its own total, so the arrow is the
        load's tilt across the bump (at most 1/sqrt(2) on a 2x2, all of it on
        one side) whatever the press strength -- tangential over normal, the
        quantity that says how near a contact is to slipping. In counts, so the
        velostat's nonlinearity is still in it.
        """
        n = len(self.centres)
        v = np.asarray(values, dtype=float)[self.member]
        sx = np.bincount(self.group, weights=self.ux * v, minlength=n) * self.valid[:, 0]
        sy = np.bincount(self.group, weights=self.uy * v, minlength=n) * self.valid[:, 1]
        total = np.bincount(self.group, weights=v, minlength=n)
        quiet = total < min_total
        if ratio:
            loaded = total > 0
            sx[loaded] /= total[loaded]
            sy[loaded] /= total[loaded]
            quiet |= ~loaded
        sx[quiet] = 0.0
        sy[quiet] = 0.0
        return sx, sy, total


def build_figure(manifest, pixels, vmax, show_bumps, shear_field=None,
                 shear_visible=False, shear_scale=1.0, label="ADC counts", shear_counts=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon, Rectangle

    w, h = manifest["w"], manifest["h"]
    # Taxels tilted in this frame (Palm_thumb: 20 deg) are drawn at their tilt.
    # Built from corners rather than Rectangle(angle=...), which older
    # matplotlib rotates about a corner instead of the centre.
    tilt = np.radians(float(manifest.get("pixel_rot_deg", 0.0) or 0.0))
    cos_t, sin_t = np.cos(tilt), np.sin(tilt)

    def tilted_box(cx, cy, x0, y0, x1, y1):
        """Box [x0,x1]x[y0,y1] in the tilted frame about (cx, cy), as a board-frame polygon."""
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return Polygon([(cx + u * cos_t - v * sin_t, cy + u * sin_t + v * cos_t)
                        for u, v in corners], closed=True)

    fig, ax = plt.subplots(figsize=(7, 8))
    if tilt:
        rects = [tilted_box(x, y, -w / 2, -h / 2, w / 2, h / 2) for x, y, _, _ in pixels]
    else:
        rects = [Rectangle((x - w / 2, y - h / 2), w, h) for x, y, _, _ in pixels]
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_under(UNSAMPLED_COLOR)
    taxels = PatchCollection(rects, cmap=cmap, edgecolor="none")
    taxels.set_array(np.zeros(len(pixels)))
    taxels.set_clim(0, vmax)
    ax.add_collection(taxels)

    # The shape the user drew, for orientation. Same frame as `pixels`.
    outline = manifest.get("outline")
    if outline:
        xs, ys = zip(*(outline + [outline[0]]))
        ax.plot(xs, ys, color="0.6", lw=1)

    shear = manifest.get("shear")
    if show_bumps and shear and shear.get("bumps"):
        bx, by = zip(*shear["bumps"])
        ax.plot(bx, by, "x", color=BUMP_OUTLINE_COLOR, ms=4, alpha=0.6)

    xs = [p[0] for p in pixels] + ([p[0] for p in outline] if outline else [])
    ys = [p[1] for p in pixels] + ([p[1] for p in outline] if outline else [])
    pad = max(w, h)
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.colorbar(taxels, ax=ax, label=label)

    arrows = None
    boxes = None
    if shear_field is not None:
        # One box per bump around the taxels it groups, so the pairing can be
        # checked against the physical sheet by eye.
        outlines = []
        for g in range(len(shear_field.centres)):
            xy = shear_field.member_xy[shear_field.group == g]
            if len(xy) and tilt:
                c = xy.mean(axis=0)
                d = xy - c        # into the tilted frame, where the block is square
                u, v = d[:, 0] * cos_t + d[:, 1] * sin_t, -d[:, 0] * sin_t + d[:, 1] * cos_t
                outlines.append(tilted_box(c[0], c[1], u.min() - w / 2, v.min() - h / 2,
                                           u.max() + w / 2, v.max() + h / 2))
            elif len(xy):
                x0, y0 = xy.min(axis=0) - (w / 2, h / 2)
                x1, y1 = xy.max(axis=0) + (w / 2, h / 2)
                outlines.append(Rectangle((x0, y0), x1 - x0, y1 - y0))
        boxes = PatchCollection(outlines, facecolor="none", edgecolor=BUMP_OUTLINE_COLOR,
                                linewidth=0.8 if len(outlines) <= 50 else 0.5,
                                alpha=0.7, zorder=2)
        ax.add_collection(boxes)
        boxes.set_visible(shear_visible)
        # A differential of `vmax` counts draws one bump spacing long.
        k = (shear_counts or vmax) / (shear_field.spacing * shear_scale)
        n = len(shear_field.centres)
        arrows = ax.quiver(shear_field.centres[:, 0], shear_field.centres[:, 1],
                           np.zeros(n), np.zeros(n), color=SHEAR_ARROW_COLOR, angles="xy",
                           scale_units="xy", scale=k, width=0.006, zorder=3,
                           edgecolor="black", linewidth=0.5,
                           minlength=0)   # no hexagon "dot" on a bump with no shear
        arrows.set_visible(shear_visible)
        arrows.boxes = boxes      # toggled together with the arrows
    return fig, ax, taxels, arrows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", help="OpenTAC manifest JSON for the attached skin")
    parser.add_argument("--port", help="serial port (autodetected if omitted)")
    parser.add_argument("--no-provision", dest="provision", action="store_false",
                        help="refuse instead of sending the manifest when the "
                             "board holds a different skin")
    parser.add_argument("--mux-settle", type=int,
                        help="MUX_SETTLE_US for this session; higher = cleaner untouched "
                             "taxels, lower fps (see README, known issue)")
    parser.add_argument("--imu", action="store_true",
                        help="keep the IMU streaming (default: off; its mid-scan I2C reads "
                             "spike the tactile reads on some boards)")
    parser.add_argument("--vmax", type=float,
                        help="top of the colour scale (default 4095 counts, 12-bit ADC full scale; "
                             "with --force, one taxel's force at the highest count the calibration saw)")
    parser.add_argument("--force", metavar="VELOSTAT", choices=["v1", "v2", "v3"],
                        help="draw N per taxel using the press calibration for this skin's design "
                             "and this velostat (opentac_force.py)")
    parser.add_argument("--bump-centres", dest="bump_centres", action="store_true",
                        help="overlay shear bump centres")
    parser.add_argument("--shear", action="store_true",
                        help="draw a shear arrow per bump (toggle with the s key)")
    parser.add_argument("--shear-min", type=float, default=300,
                        help="hide arrows for bumps with less total pressure than this (counts)")
    parser.add_argument("--shear-scale", type=float, default=1.0,
                        help="stretch the shear arrows by this factor")
    parser.add_argument("--shear-ratio", action="store_true",
                        help="draw each bump's shear divided by its own total: the load's tilt "
                             "(tangential/normal), independent of press strength. "
                             "Full tilt on a 2x2 is one bump spacing long")
    parser.add_argument("--shear-shift-rows", type=int, default=0,
                        help="re-pair the 2x2 groups with the bump lattice moved this many "
                             "taxel rows (positive = toward the cable)")
    parser.add_argument("--shear-shift-cols", type=int, default=0,
                        help="likewise for columns (positive = +x)")
    parser.add_argument("--snapshot", help="save one frame to this PNG and exit")
    parser.add_argument("--save", nargs="?", const=DEFAULT_TAKE_DIR, metavar="DIR",
                        help="record takes: Enter starts one, Enter stops and writes it to "
                             f"DIR/<timestamp>[_slug]/ (default DIR: {DEFAULT_TAKE_DIR})")
    parser.add_argument("--description", default="",
                        help="what this take is (object, sensor, how it was pressed); stored "
                             "in take.json, and its first words name the take's folder")
    parser.add_argument("--xample", choices=["fixed", "grow"],
                        help="run OpenTAC-Xampling: fixed = M samples per frame, "
                             "grow = M search samples plus unbounded growth")
    parser.add_argument("--m", type=int, help="XAMP_M, the xampling budget")
    parser.add_argument("--thresh", type=int,
                        help="XAMP_THRESH, margin above each taxel's own hands-off noise")
    parser.add_argument("--search-min", type=int,
                        help="XAMP_SEARCH_MIN, pattern samples before any growth")
    parser.add_argument("--dark", action="store_true",
                        help="start with a dark plot background (toggle with d)")
    parser.add_argument("--bumps", action="store_true",
                        help="xampling growth fills whole shear bumps, so shear stays "
                             "computable at a contact's edge (default: 8 neighbours only)")
    args = parser.parse_args()

    if args.description and not args.save:
        raise SystemExit("--description only means something with --save; "
                         "add --save so the take is written somewhere")
    if args.save and args.snapshot:
        raise SystemExit("--snapshot takes one frame and exits; there is no take to record")

    raw = open(args.manifest, "rb").read()
    manifest = json.loads(raw)
    pixels = manifest["pixels"]

    skin_force = None
    if args.force:
        from opentac_force import SkinForce, ForceCalibrationError
        try:
            skin_force = SkinForce(manifest, args.force)
        except ForceCalibrationError as exc:
            raise SystemExit(f"--force: {exc}")
        print("force: " + skin_force.curve.describe())
    vmax = args.vmax if args.vmax is not None else (
        skin_force.curve.fitted_max_force if skin_force else 4095)

    if args.snapshot:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        dev = OpenTacDevice(args.port)
    except DeviceError as exc:
        raise SystemExit(f"error: {exc}")
    stored = check_board_matches(dev, args.manifest, raw, pixels, args.provision)
    if args.mux_settle is not None:
        got = dev.set("MUX_SETTLE_US", args.mux_settle)
        print(f"MUX_SETTLE_US = {got} us for this session")
    dev.set_imu(args.imu)
    print(f"IMU {'on' if args.imu else 'off'} for this session")

    # Mode is session state and survives until the board reboots, so assert it
    # either way rather than inherit whatever the last host left selected.
    if args.xample:
        if "XAMP_M" not in dev.params:
            raise SystemExit("error: this board's firmware has no xampling; reflash it")
        for name, value in (("XAMP_M", args.m), ("XAMP_THRESH", args.thresh),
                            ("XAMP_SEARCH_MIN", args.search_min),
                            ("XAMP_BUMP_FILL", int(args.bumps))):
            if value is not None:
                dev.set(name, value)
        print("zeroing the board -- nothing touching the skin...")
        print("  " + describe_zero(dev.zero()))
        dev.set("TAC_MODE", f"xamp_{args.xample}")
        print(f"xampling {args.xample}: M {dev.get('XAMP_M')}, margin "
              f"{dev.get('XAMP_THRESH')} over each taxel's noise, search min "
              f"{dev.get('XAMP_SEARCH_MIN')}, bump fill "
              f"{'on' if dev.get('XAMP_BUMP_FILL') else 'off'}")
    elif dev.get("TAC_MODE") != 0:
        dev.set("TAC_MODE", "raster")
    if skin_force and dev.get("MUX_SETTLE_US") != skin_force.curve.mux_settle_us:
        print(f"warning: --force was calibrated at MUX_SETTLE_US {skin_force.curve.mux_settle_us}, "
              f"the board is at {dev.get('MUX_SETTLE_US')}; untouched taxels may read as force")

    name = os.path.basename(args.manifest)
    view = display_manifest(manifest)
    if view is not manifest:
        simp = manifest.get("simplified", {})
        note = f", up to {simp['max_move_mm']} mm off" if "max_move_mm" in simp else ""
        print(f"drawing the true layout (pixels_true); the board holds the simplified grid{note}")
        if args.shear_shift_rows or args.shear_shift_cols:
            raise SystemExit("--shear-shift-* needs a regular grid; not supported with pixels_true")
    try:
        field = ShearField(view, args.shear_shift_rows, args.shear_shift_cols)
    except ValueError as exc:
        if args.shear:
            raise SystemExit(f"--shear: {exc}")
        field = None
    if field is not None and (args.shear_shift_rows or args.shear_shift_cols):
        print(f"shear: 2x2 groups re-paired with the bump lattice moved "
              f"{args.shear_shift_rows} row(s), {args.shear_shift_cols} col(s); the "
              f"manifest's own grouping, which the board also stores, is unchanged")
    if args.shear and field.degenerate:
        print(f"shear: {field.degenerate} of {len(field.centres)} bumps are cut short by "
              f"the outline; their one-sided axis reads 0")
    fig, ax, taxels, arrows = build_figure(view, view["pixels"], vmax, args.bump_centres,
                                           field, args.shear, args.shear_scale,
                                           label="N per taxel" if skin_force else "ADC counts",
                                           shear_counts=(RATIO_FULL_TILT if args.shear_ratio else
                                                         args.vmax if args.vmax is not None else 4095))

    def force_view(raw, zero):
        """N per taxel for drawing (-1 = unread, below the colour scale) and a title note."""
        newtons = skin_force.taxel_force(raw, zero)
        sat = int(skin_force.saturated(raw).sum())
        extra = int(skin_force.extrapolated(raw, zero).sum())
        note = f"\ntotal {np.nansum(newtons):5.2f} N" + ("≥" if sat else "")
        note += f"  sat {sat}" if sat else ""
        note += f"  extrap {extra}" if extra else ""
        return np.where(np.isnan(newtons), -1.0, newtons), note

    def draw_shear(values):
        if arrows is None or not arrows.get_visible():
            return 0
        sx, sy, _ = field.vectors(values, args.shear_min, ratio=args.shear_ratio)
        arrows.set_UVC(sx, sy)
        return int(np.count_nonzero(np.hypot(sx, sy)))
    state = {"baseline": None, "autoscale": False, "boxes": True}
    light_background = ax.get_facecolor()

    def set_dark(on):
        state["dark"] = on
        ax.set_facecolor(DARK_BACKGROUND if on else light_background)
    set_dark(args.dark)

    if args.snapshot:
        frames = list(dev.frames(limit=20))
        values = np.asarray(frames[-1].taxels, dtype=float)
        shown, note = force_view(values, None) if skin_force else (values, "")
        taxels.set_array(shown)
        draw_shear(values)
        ax.set_title(f"{name}: {stored['active']} taxels, gen {frames[-1].generation}, "
                     f"peak {values.max():.0f}{note}")
        fig.savefig(args.snapshot, dpi=120, bbox_inches="tight")
        dev.close()
        print(f"saved {args.snapshot}")
        return 0

    # --- takes -------------------------------------------------------------
    # The static half of take.json: what this session is, decided once. The
    # per-take half (frame counts, timing, the description) is added on save.
    # Built BEFORE the reader starts: commands and the frame reader share one
    # serial stream, so the dev.get()s below have to happen while nothing else
    # is draining it (the same reason rezero_board stops the reader first).
    geometry = context = None
    if args.save:
        geometry = take_geometry(view)
        context = dict(
            manifest=dict(file=os.path.basename(args.manifest),
                          id=f"{zlib.crc32(raw) & 0xFFFFFFFF:08X}",
                          n_taxels=len(pixels), units=manifest.get("units", "mm"),
                          drawn_from="pixels_true" if view is not manifest else "pixels",
                          simplified=manifest.get("simplified")),
            board=dict(config_id=f"{stored['config_id']:08X}", rows=stored["rows"],
                       cols=stored["cols"], active=stored["active"],
                       port=getattr(getattr(dev.transport, "link", None), "port", None)),
            settings=dict(mode=f"xamp_{args.xample}" if args.xample else "raster",
                          mux_settle_us=dev.get("MUX_SETTLE_US"), imu=args.imu, vmax=vmax,
                          xamp=dict(m=dev.get("XAMP_M"), thresh=dev.get("XAMP_THRESH"),
                                    search_min=dev.get("XAMP_SEARCH_MIN"),
                                    bump_fill=bool(dev.get("XAMP_BUMP_FILL")))
                          if args.xample else None),
            force=dict(velostat=args.force, curve=skin_force.curve.describe(),
                       mux_settle_us=skin_force.curve.mux_settle_us) if skin_force else None)
    take = [None]

    readers = [FrameReader(dev)]
    readers[0].start()

    def toggle_take():
        reader = readers[0]
        if take[0] is None:
            if not os.path.isdir(args.save):
                os.makedirs(args.save, exist_ok=True)
            take[0] = Take(args.save, args.description, context, geometry, args.manifest)
            with reader.lock:
                reader.sink = take[0]
            print(f"recording... ({args.description or 'no description'}) — Enter to stop")
            return
        open_take, take[0] = take[0], None
        with reader.lock:
            reader.sink = None
        t_stop = time.time()
        path = open_take.save(t_stop, state["baseline"])
        if path is None:
            print("take caught no frames; nothing written")
        else:
            print(f"saved {path}: {len(open_take)} frames, "
                  f"{t_stop - open_take.t_start:.1f} s")

    def rezero_board():
        # Commands and the frame reader share one serial stream, so the reader
        # has to stop before the board is asked for anything.
        readers[0].stop()
        readers[0].join(timeout=2.0)
        dev.transport.reset_input_buffer()
        try:
            print("board re-zeroed: " + describe_zero(dev.zero()))
        except DeviceError as exc:
            print(f"re-zero failed: {exc}")
        # An open take carries on across a re-zero, into the new reader: the
        # zero that produced its later frames is in take.json's settings.
        readers[0] = FrameReader(dev, sink=take[0])
        readers[0].start()

    def on_close():
        if take[0] is not None:          # don't lose a take to a closed window
            toggle_take()
        readers[0].stop()

    def on_key(event):
        reader = readers[0]
        # macosx and Qt both name Return "enter"; "return" costs nothing.
        if event.key in ("enter", "return"):
            if args.save:
                toggle_take()
            else:
                print("no --save: re-run with --save to record takes")
        elif event.key == "b" and args.xample:
            rezero_board()
        elif event.key == "b":
            with reader.lock:
                if reader.recent:
                    state["baseline"] = np.mean(reader.recent, axis=0)
        elif event.key == "c":
            state["baseline"] = None
        elif event.key == "s":
            if arrows is None:
                print("this skin's manifest has no shear bumps")
            else:
                arrows.set_visible(not arrows.get_visible())
                arrows.boxes.set_visible(arrows.get_visible() and state["boxes"])
        elif event.key == "x":
            if arrows is None:
                print("this skin's manifest has no shear bumps")
            else:
                state["boxes"] = not state["boxes"]
                arrows.boxes.set_visible(arrows.get_visible() and state["boxes"])
        elif event.key == "d":
            set_dark(not state["dark"])
        elif event.key == "a":
            state["autoscale"] = not state["autoscale"]
            if not state["autoscale"]:
                taxels.set_clim(0, vmax)

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda _: on_close())

    def update(_):
        reader = readers[0]
        with reader.lock:
            latest, rebooted = reader.latest, reader.rebooted
        if reader.error is not None:
            ax.set_title(f"stream stopped: {reader.error}", color="red")
            return (taxels,)
        if latest is None:
            return (taxels,)
        frame, values = latest
        raw = values
        sparse = frame.sampled is not None
        if sparse:
            read = f"  read {len(frame.sampled)}/{len(values)}"
        else:
            read = ""
            if state["baseline"] is not None:
                values = np.clip(values - state["baseline"], 0, None)
        # Sparse frames already arrive above the board's own baseline.
        shown, force_note = (force_view(raw, None if sparse else state["baseline"])
                             if skin_force else (values, ""))
        taxels.set_array(shown)
        # An unread taxel has no value; shear treats it as unloaded.
        sheared = draw_shear(np.clip(values, 0, None))
        if state["autoscale"]:
            taxels.set_clim(0, max(shown.max(), 1e-6 if skin_force else 1))
        note = force_note + ("  BOARD RESET: session settings lost" if rebooted else "")
        if arrows is not None and arrows.get_visible():
            note = f"  shear{' ratio' if args.shear_ratio else ''} {sheared} bumps" + note
        zeroed = sparse or state["baseline"] is not None
        rec = ""
        if take[0] is not None:
            with reader.lock:
                caught = len(take[0])
            rec = (f"  ● REC {time.time() - take[0].t_start:4.1f} s, {caught} frames")
        ax.set_title(f"{name}  {reader.fps:4.0f} fps  gen {frame.generation}  "
                     f"peak {values.max():4.0f}{read}"
                     f"{'  (zeroed)' if zeroed else ''}{rec}{note}",
                     color="red" if (rebooted or take[0] is not None) else "black")
        return (taxels,)

    from matplotlib.animation import FuncAnimation
    anim = FuncAnimation(fig, update, interval=33, cache_frame_data=False)  # noqa: F841
    print("keys: b = zero, c = clear zero, a = autoscale, s = shear arrows, "
          "x = bump boxes, d = dark background, q = quit"
          + ("\n      Enter = start/stop a take -> " + args.save if args.save else ""))
    try:
        plt.show()
    finally:
        on_close()
        dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
