"""Live OpenTac window: tactile, and optionally cameras and proprio, in one figure.

raiden opens it tactile only, through :func:`raiden.tactile.opentac.open_viewer`:

    rd record --tactile-preview   # every pad for the whole session
    rd identify_tactile           # every pad while naming them (--no-viewer: off)

:class:`LivePreview` can also show some cameras and the follower proprio (rows
below), when given cameras and fed by the recorder's grab and robot loops.

The figure has up to three rows:

- cameras: about 15 fps per camera, 640 px wide.
- tactile: one panel per OpenTac sensor, drawn by the lab's opentac_sensor_code
  viewer (third_party/opentac_viewer/opentac_view.py): its
  ``display_manifest``, ``ShearField`` and ``build_figure`` (taxel rectangles in
  mm, inferno scale in ADC counts, cyan bump boxes, green shear arrows), updated
  the way that viewer does it: counts above the baseline, clipped at 0. The
  baseline is the one the sidecar resets at every episode start (the same zero
  saved with the take); before the first episode it is taken from the first
  frames. Keys, as in opentac_view.py: ``b`` zero against the current frames,
  ``c`` clear the zero, ``a`` dynamic / fixed colour scale, ``s`` shear arrows and bump boxes,
  ``x`` bump boxes only, ``d`` dark background.
- proprio: the last 10 s of follower gripper position, gripper effort and the
  norm of the arm joint efforts. The arms are only powered during an episode, so
  these traces only move while recording.

It runs for the whole session. Between episodes a small thread keeps grabbing
the preview cameras (nothing is written to disk then); while recording, the
recorder's own loops hand over a copy of each frame, so the preview never takes
a frame away from the recording. The figure lives in a separate process, so a
slow display cannot slow down recording, and closing the window does not stop
the session.
"""

from __future__ import annotations

import collections
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PREVIEW_FPS = 15.0  # camera frames offered per camera per second
ROBOT_HZ = 20.0  # proprio samples offered per second
PREVIEW_W = 640  # camera tile width (px)
HISTORY_S = 10.0  # proprio trace length
REDRAW_HZ = 30.0  # window refresh cap; a refresh only redraws what changes (blitting)
FULL_REDRAW_MIN_S = (
    1.0  # data-driven full redraws (colour bars, proprio axes) at most this often
)
ZERO_LIVE_FRAMES = 8  # live frames (~0.5 s at 15 Hz) averaged by the `b` key
# The opentac_sensor_code viewer and its defaults (opentac_view.py's argparse).
VIEWER_DIR = Path(__file__).resolve().parents[3] / "third_party" / "opentac_viewer"
TACTILE_VMAX = 4095.0  # --vmax default: 12-bit ADC full scale (the fixed colour scale)
# Dynamic colour scale (default; `a` switches to the fixed 0..TACTILE_VMAX): each pad's
# colour bar follows its own peak. In HDR the counts run well past 4095. The top steps
# through 1-1.5-2-3-5-7.5 x 10^k: it grows at once when the peak passes it and shrinks
# once the peak has stayed under 30 % of it for TACTILE_DYN_SHRINK_S.
TACTILE_DYNAMIC = True
TACTILE_DYN_FLOOR = 300.0  # lowest top, so sensor noise does not fill the scale
TACTILE_DYN_SHRINK_S = 2.0
# HDR pads: log colour scale. HDR counts span ~1000 (a normal touch) to ~140000 (a hard
# squeeze), so on a linear bar a normal touch draws black once a squeeze has raised the
# top. The bar runs from TACTILE_LOG_FLOOR to the top (dynamic as above, or
# TACTILE_HDR_FIXED_TOP with `a`); counts under the floor draw as the floor's colour.
# Set False to go back to the linear bar.
TACTILE_HDR_LOG = True
TACTILE_LOG_FLOOR = 30.0  # counts above baseline (noise is ~1-2 counts)
TACTILE_HDR_FIXED_TOP = 150000.0
SHEAR_ARROW_SCALE = 0.25  # shear arrow length factor (1 = the OpenTac viewer's: 4095 counts = one bump spacing)
SHEAR_ARROW_WIDTH = (
    0.012  # shaft width, fraction of the panel (OpenTac viewer: 0.006; was 0.003)
)
# Direction only: every sheared bump gets an arrow of the same length, so the
# magnitude is not shown. Set False to go back to length ~ shear (SHEAR_ARROW_SCALE).
SHEAR_DIRECTION_ONLY = True
SHEAR_ARROW_LENGTH = 1.0  # direction-only arrow length, in bump spacings (was 0.7)
# Global shear: one big arrow per pad, at its centre, along the net shear (the mean of
# every bump's shear vector). Direction only when SHEAR_DIRECTION_ONLY, like the rest.
SHEAR_GLOBAL = True
SHEAR_GLOBAL_LENGTH = 4.0  # in bump spacings (direction only), or x bump-arrow scale
SHEAR_GLOBAL_WIDTH = 0.03  # shaft width, fraction of the panel
SHEAR_GLOBAL_COLOR = "#ff2d55"
SHEAR_MIN = 300.0  # --shear-min default: counts under a bump before its arrow is drawn

_FOLLOWERS = (("follower_l", "left"), ("follower_r", "right"))


# ---------------------------------------------------------------------------
# Figure process
# ---------------------------------------------------------------------------


def _nice_ceil(x: float) -> float:
    """Smallest 1-1.5-2-3-5-7.5 x 10^k at or above x."""
    e = 10.0 ** np.floor(np.log10(max(x, 1e-9)))
    for m in (1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0):
        if m * e >= x:
            return float(m * e)
    return float(10.0 * e)


def _decade_ceil(x: float) -> float:
    """Smallest power of ten at or above x."""
    return float(10.0 ** np.ceil(np.log10(max(x, 1e-9))))


def _skin_panel(ov, plt, fig, ax, manifest: dict, label: str = "ADC counts"):
    """Draw one skin into `ax` with the viewer's own build_figure.

    build_figure makes its figure with plt.subplots(); for the length of the call
    plt.subplots hands back this figure and axes instead, so everything it draws
    (taxels, colour bar, bump boxes, shear arrows) lands in our panel unchanged.
    Returns (taxels, arrows or None, ShearField or None).
    """
    view = ov.display_manifest(manifest)
    try:
        field = ov.ShearField(view)
    except ValueError:  # no shear bumps on this skin
        field = None
    real_subplots = plt.subplots
    plt.subplots = lambda *a, **k: (fig, ax)
    try:
        _, _, taxels, arrows = ov.build_figure(
            view,
            view["pixels"],
            TACTILE_VMAX,
            False,
            field,
            shear_visible=True,
            shear_scale=SHEAR_ARROW_SCALE,
            label=label,
            shear_counts=TACTILE_VMAX,
        )
    finally:
        plt.subplots = real_subplots
    if arrows is not None:
        arrows.width = SHEAR_ARROW_WIDTH
    return taxels, arrows, field


def _viz_process(
    q: "mp.Queue",
    cam_names: List[str],
    geometry: Dict[str, dict],
    title: str = "rd record - live view",
    robot: bool = True,
) -> None:
    import signal
    import sys

    # Ctrl-C belongs to rd record, which closes this window when it is done.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import os

    parent = os.getppid()  # rd record; the window closes when it exits

    import cv2
    import matplotlib

    matplotlib.use("TkAgg")
    matplotlib.rcParams["figure.raise_window"] = False
    matplotlib.rcParams[
        "keymap.quit"
    ] = []  # `q` ends the session in the terminal, not here
    # The viewer's keys (s, c) must not also save the figure or go back a view.
    matplotlib.rcParams["keymap.save"] = ["ctrl+s"]
    matplotlib.rcParams["keymap.back"] = ["left", "backspace"]
    import matplotlib.pyplot as plt

    tac_names = [
        n for n, g in geometry.items() if isinstance(g, dict) and g.get("manifest")
    ]
    ov = None
    if tac_names:
        try:
            sys.path.insert(0, str(VIEWER_DIR))
            import opentac_view as ov  # the lab's opentac_sensor_code viewer
        except Exception as exc:
            print(
                f"  Warning: opentac_sensor_code viewer not available ({exc}); "
                "tactile panels off"
            )
            tac_names = []

    rows, heights = [], []
    if cam_names:
        rows.append("cam")
        heights.append(3.0)
    if tac_names:
        rows.append("tac")
        heights.append(3.2)
    if robot:
        rows.append("robot")
        heights.append(1.6)

    fig = plt.figure(title, figsize=(16, 3.0 * sum(heights)))
    gs = fig.add_gridspec(
        len(rows),
        1,
        height_ratios=heights,
        hspace=0.32,
        left=0.04,
        right=0.99,
        top=0.93,
        bottom=0.05,
    )
    status = fig.suptitle("", fontsize=13, fontweight="bold")
    fig.text(
        0.99,
        0.965,
        "tactile keys:  b zero   c clear zero   a dynamic/fixed scale   "
        "s shear arrows   x bump boxes   d dark",
        ha="right",
        va="center",
        fontsize=9,
        color="0.4",
    )

    # -- cameras --------------------------------------------------------------
    cam_img: Dict[str, object] = {}
    if cam_names:
        sub = gs[rows.index("cam")].subgridspec(1, len(cam_names), wspace=0.02)
        blank = np.zeros((360, PREVIEW_W, 3), np.uint8)
        for i, n in enumerate(cam_names):
            ax = fig.add_subplot(sub[0, i])
            cam_img[n] = ax.imshow(blank, interpolation="none")
            ax.set_title(n.replace("_camera", ""), fontsize=10)
            ax.axis("off")

    # -- tactile (opentac_sensor_code viewer) ---------------------------------
    panels: Dict[str, tuple] = {}  # name -> (ax, taxels, arrows, field)
    tac_latest: Dict[str, np.ndarray] = {}
    tac_recent: Dict[str, collections.deque] = {
        n: collections.deque(maxlen=ZERO_LIVE_FRAMES) for n in tac_names
    }
    tac_hz: Dict[str, float] = {}
    tac_seen: Dict[str, int] = {n: 0 for n in tac_names}
    baseline: Dict[str, Optional[np.ndarray]] = {n: None for n in tac_names}
    dyn_top: Dict[str, float] = {n: TACTILE_DYN_FLOOR for n in tac_names}
    dyn_low_since: Dict[str, Optional[float]] = {n: None for n in tac_names}
    view_state = {
        "autoscale": TACTILE_DYNAMIC,
        "boxes": True,
        "dark": False,
        "auto_zeroed": False,
    }
    log_pads = {n for n in tac_names if TACTILE_HDR_LOG and geometry[n].get("hdr")}

    def set_scale(n: str, taxels, top: float) -> None:
        """Colour bar 0..top (linear) or TACTILE_LOG_FLOOR..top (log, HDR pads)."""
        if n in log_pads:
            taxels.set_clim(TACTILE_LOG_FLOOR, max(top, 2 * TACTILE_LOG_FLOOR))
        else:
            taxels.set_clim(0, top)

    def fixed_top(n: str) -> float:
        return TACTILE_HDR_FIXED_TOP if n in log_pads else TACTILE_VMAX

    if tac_names:
        sub = gs[rows.index("tac")].subgridspec(1, len(tac_names), wspace=0.25)
        for i, n in enumerate(tac_names):
            ax = fig.add_subplot(sub[0, i])
            label = (
                ("counts (HDR, log)" if n in log_pads else "counts (HDR)")
                if geometry[n].get("hdr")
                else "ADC counts"
            )
            taxels, arrows, field = _skin_panel(
                ov, plt, fig, ax, geometry[n]["manifest"], label
            )
            ax.xaxis.label.set_size(8)
            ax.yaxis.label.set_size(8)
            ax.tick_params(labelsize=7)
            panels[n] = (ax, taxels, arrows, field)
            if n in log_pads:
                from matplotlib.colors import LogNorm

                taxels.set_norm(
                    LogNorm(vmin=TACTILE_LOG_FLOOR, vmax=TACTILE_HDR_FIXED_TOP)
                )
                taxels.set_array(
                    np.full(len(taxels.get_array()), TACTILE_LOG_FLOOR)
                )  # no 0s
            set_scale(n, taxels, dyn_top[n] if TACTILE_DYNAMIC else fixed_top(n))
    light_bg = {n: p[0].get_facecolor() for n, p in panels.items()}

    # Global shear arrow per pad (U, V in mm: scale 1 in data units).
    net_arrows: Dict[str, object] = {}
    if SHEAR_GLOBAL:
        for n, (ax, _, arrows, field) in panels.items():
            if arrows is None:
                continue
            c = field.centres.mean(axis=0)
            net = ax.quiver(
                [c[0]],
                [c[1]],
                [0.0],
                [0.0],
                color=SHEAR_GLOBAL_COLOR,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                width=SHEAR_GLOBAL_WIDTH,
                zorder=4,
                edgecolor="black",
                linewidth=0.8,
                minlength=0,
            )
            net.set_visible(arrows.get_visible())
            net_arrows[n] = net

    def zero_now() -> None:  # opentac_view.py's `b`: mean of the recent frames
        for n in tac_names:
            if tac_recent[n]:
                baseline[n] = np.mean(np.stack(tac_recent[n]), axis=0)

    # -- proprio --------------------------------------------------------------
    robot_ax: list = []
    robot_lines: Dict[str, list] = {}
    robot_note = None
    if robot:
        sub = gs[rows.index("robot")].subgridspec(1, 3, wspace=0.18)
        robot_titles = ("Gripper position", "Gripper effort", "Arm joint effort  ‖τ‖")
        robot_ax = [fig.add_subplot(sub[0, i]) for i in range(3)]
        for i, ax in enumerate(robot_ax):
            ax.set_title(robot_titles[i], fontsize=10)
            ax.set_xlim(-HISTORY_S, 0)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
            ax.set_xlabel("s", fontsize=8)
        for key, label in _FOLLOWERS:
            color = "tab:blue" if label == "left" else "tab:orange"
            robot_lines[key] = [
                ax.plot([], [], color=color, lw=1.4, label=label)[0] for ax in robot_ax
            ]
        robot_ax[0].legend(loc="upper left", fontsize=8)
        robot_note = robot_ax[1].text(
            0.5,
            0.5,
            "",
            transform=robot_ax[1].transAxes,
            ha="center",
            va="center",
            color="0.45",
            fontsize=10,
        )
    robot_hist: collections.deque = collections.deque()

    # "text", when set, replaces the recording/idle status line.
    state = {"recording": False, "since": time.time(), "episode": "", "text": ""}
    panel_label: Dict[str, str] = {}  # sensor -> name shown in its panel title

    # Blitting: a full draw of this figure takes ~110 ms (every axes, tick label and
    # colour bar), which held the window to ~6 fps and made it trail the robot. The
    # static parts are drawn once and kept as a background; each refresh pastes that
    # back and draws only the artists that change. A full draw happens only when
    # something static changes (window resize, `a`/`d` keys, proprio y range, colour
    # bars under autoscale).
    dynamic = list(cam_img.values())
    for n, (ax, taxels, arrows, _) in panels.items():
        dynamic.append(taxels)
        if arrows is not None:  # bump boxes sit on top of the taxels
            dynamic += (
                [arrows.boxes, arrows]
                if getattr(arrows, "boxes", None) is not None
                else [arrows]
            )
        if n in net_arrows:
            dynamic.append(net_arrows[n])
        dynamic.append(ax.title)
    for lines in robot_lines.values():
        dynamic += lines
    dynamic += [status] if robot_note is None else [robot_note, status]
    for a in dynamic:
        a.set_animated(True)
    # "full": redraw now (keys, resize). "want": a colour bar or proprio axis changed;
    # redrawn at most every FULL_REDRAW_MIN_S (the data artists already use the new
    # scale, only tick labels lag), since a full redraw costs ~100 ms or more.
    blit = {"bg": None, "full": True, "want": False, "last_full": 0.0}

    def draw_dynamic() -> None:
        for a in dynamic:
            fig.draw_artist(a)

    def on_draw(_event) -> None:  # after every full draw (also on window resize)
        blit["bg"] = fig.canvas.copy_from_bbox(fig.bbox)
        draw_dynamic()

    fig.canvas.mpl_connect("draw_event", on_draw)

    def fit_robot_ylim() -> None:
        """Proprio y limits with hysteresis: grow at once, shrink only when the data
        uses under a third of the range, so full redraws stay rare."""
        for i, ax in enumerate(robot_ax):
            ys = [
                line.get_ydata()
                for ls in robot_lines.values()
                for line in ls[i : i + 1]
                if len(line.get_ydata())
            ]
            ys = np.concatenate(ys) if ys else np.array([])
            ys = ys[np.isfinite(ys)]
            if not ys.size:
                continue
            lo, hi = float(ys.min()), float(ys.max())
            clo, chi = ax.get_ylim()
            # A flat trace (a gripper standing still) used to refit every frame: its
            # range is always under a third of any span. Pad to a minimum span, and
            # shrink only when the fitted span is under a third of the current one.
            pad = max(0.15 * (hi - lo), 0.05 * max(abs(lo), abs(hi)), 0.05)
            nlo, nhi = lo - pad, hi + pad
            inside = lo >= clo and hi <= chi
            if inside and (nhi - nlo) >= (chi - clo) / 3:
                continue
            ax.set_ylim(nlo, nhi)
            blit["want"] = True

    def on_key(event) -> None:  # the keys of opentac_view.py
        if event.key == "b":
            zero_now()
        elif event.key == "c":
            for n in tac_names:
                baseline[n] = None
        elif event.key == "a":
            view_state["autoscale"] = not view_state["autoscale"]
            for n, (_, taxels, _, _) in panels.items():
                dyn_low_since[n] = None
                set_scale(
                    n, taxels, dyn_top[n] if view_state["autoscale"] else fixed_top(n)
                )
            blit["full"] = True  # colour bars
        elif event.key == "s":
            for _, _, arrows, _ in panels.values():
                if arrows is not None:
                    arrows.set_visible(not arrows.get_visible())
                    arrows.boxes.set_visible(
                        arrows.get_visible() and view_state["boxes"]
                    )
            for n, net in net_arrows.items():
                net.set_visible(panels[n][2].get_visible())
        elif event.key == "x":
            view_state["boxes"] = not view_state["boxes"]
            for _, _, arrows, _ in panels.values():
                if arrows is not None:
                    arrows.boxes.set_visible(
                        arrows.get_visible() and view_state["boxes"]
                    )
        elif event.key == "d":
            view_state["dark"] = not view_state["dark"]
            for n, (ax, _, _, _) in panels.items():
                ax.set_facecolor(
                    ov.DARK_BACKGROUND if view_state["dark"] else light_bg[n]
                )
            blit["full"] = True  # panel backgrounds

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=False)

    period = 1.0 / REDRAW_HZ
    while plt.fignum_exists(fig.number):
        tick = time.monotonic()
        if os.getppid() != parent:  # rd record died without closing us (Ctrl-C, crash)
            plt.close(fig)
            return
        newest_jpg: Dict[str, bytes] = {}
        try:
            while True:
                item = q.get_nowait()
                if item is None:
                    plt.close(fig)
                    return
                kind = item[0]
                if kind == "cam":
                    newest_jpg[item[1]] = item[2]
                elif kind == "tac":
                    frames, hz = item[2], item[3]
                    for n, raw in frames.items():
                        if n in tac_recent:
                            v = raw.astype(np.float64)
                            tac_latest[n] = v
                            tac_recent[n].append(v)
                            tac_seen[n] += 1
                    tac_hz.update(hz or {})
                elif kind == "tac_baseline":
                    # The sidecar's per-episode baseline: the same zero as the take.
                    for n, b in item[1].items():
                        if n in baseline:
                            baseline[n] = np.asarray(b, dtype=np.float64)
                elif kind == "robot":
                    robot_hist.append((item[1], item[2]))
                elif kind == "status":
                    state.update(item[1])
                elif kind == "tac_label":
                    panel_label.update(item[1])
        except queue.Empty:
            pass

        now = time.time()

        # status line
        if state["text"]:
            status.set_text(state["text"])
            status.set_color("tab:blue")
        elif state["recording"]:
            status.set_text(
                f"●  RECORDING  {state['episode']}   {now - state['since']:5.1f} s"
            )
            status.set_color("tab:red")
        else:
            status.set_text("idle - start an episode to record")
            status.set_color("0.35")

        # cameras (decode only the newest frame per camera)
        for n, jpg in newest_jpg.items():
            if n in cam_img:
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    cam_img[n].set_data(img[:, :, ::-1])  # BGR -> RGB

        # tactile: opentac_view.py's update(), per panel
        if (
            tac_names
            and not view_state["auto_zeroed"]
            and all(tac_seen[n] >= ZERO_LIVE_FRAMES for n in tac_names)
        ):
            if all(b is None for b in baseline.values()):
                zero_now()  # a zero to start from, before any episode
            view_state["auto_zeroed"] = True
        for n, (ax, taxels, arrows, field) in panels.items():
            raw = tac_latest.get(n)
            if raw is None:
                continue
            values = raw if baseline[n] is None else np.clip(raw - baseline[n], 0, None)
            values = np.where(raw < 0, -1.0, values)  # not read: below the colour scale
            if (
                n in log_pads
            ):  # log: 0 would be masked; unread (-1) stays under the scale
                taxels.set_array(
                    np.where(
                        values < 0,
                        0.5 * TACTILE_LOG_FLOOR,
                        np.maximum(values, TACTILE_LOG_FLOOR),
                    )
                )
            else:
                taxels.set_array(values)
            sheared = 0
            if arrows is not None and arrows.get_visible():
                sx, sy, _ = field.vectors(np.clip(values, 0, None), SHEAR_MIN)
                if n in net_arrows:  # net shear, before any rescaling
                    gx, gy = float(np.mean(sx)), float(np.mean(sy))
                    g = float(np.hypot(gx, gy))
                    if SHEAR_DIRECTION_ONLY:  # fixed length, in mm
                        k = SHEAR_GLOBAL_LENGTH * field.spacing / g if g > 0 else 0.0
                    else:  # bump-arrow mm per count, x SHEAR_GLOBAL_LENGTH
                        k = (
                            SHEAR_GLOBAL_LENGTH
                            * field.spacing
                            * SHEAR_ARROW_SCALE
                            / TACTILE_VMAX
                        )
                    net_arrows[n].set_UVC([gx * k], [gy * k])
                if SHEAR_DIRECTION_ONLY:
                    # The quiver draws TACTILE_VMAX counts as SHEAR_ARROW_SCALE bump
                    # spacings; rescale each nonzero vector to SHEAR_ARROW_LENGTH spacings.
                    mag = np.hypot(sx, sy)
                    unit = SHEAR_ARROW_LENGTH * TACTILE_VMAX / SHEAR_ARROW_SCALE
                    f = np.divide(
                        unit, mag, out=np.zeros_like(mag, dtype=float), where=mag > 0
                    )
                    sx, sy = sx * f, sy * f
                arrows.set_UVC(sx, sy)
                sheared = int(np.count_nonzero(np.hypot(sx, sy)))
            if view_state["autoscale"]:
                peak, top, new = float(max(values.max(), 0.0)), dyn_top[n], None
                # log bars step in whole decades: a press ramping 1e3 -> 1e5 is 2 steps, not 11
                ceil = _decade_ceil if n in log_pads else _nice_ceil
                if peak > top:
                    new = ceil(peak * 1.1)
                elif peak < (0.1 if n in log_pads else 0.3) * top:
                    if dyn_low_since[n] is None:
                        dyn_low_since[n] = now
                    elif now - dyn_low_since[n] > TACTILE_DYN_SHRINK_S:
                        new = ceil(max(peak * 1.5, TACTILE_DYN_FLOOR))
                else:
                    dyn_low_since[n] = None
                if new is not None and new != top:
                    dyn_top[n], dyn_low_since[n] = new, None
                    set_scale(n, taxels, new)
                    blit["want"] = True  # its colour bar (throttled)
            note = (
                f"  shear {sheared} bumps"
                if arrows is not None and arrows.get_visible()
                else ""
            )
            ax.set_title(
                f"{panel_label.get(n, n)}  {tac_hz.get(n, 0):4.0f} fps  "
                f"peak {values.max():4.0f}"
                f"{'  (zeroed)' if baseline[n] is not None else ''}{note}",
                fontsize=9,
            )

        # proprio
        while robot_hist and now - robot_hist[0][0] > HISTORY_S:
            robot_hist.popleft()
        if robot_hist:
            ts = np.array([t for t, _ in robot_hist]) - now
            for key, _ in _FOLLOWERS:
                vals = [s.get(key) for _, s in robot_hist]
                if all(v is None for v in vals):
                    continue
                arr = np.array([v if v is not None else (np.nan,) * 3 for v in vals])
                for i, line in enumerate(robot_lines[key]):
                    line.set_data(ts, arr[:, i])
            fit_robot_ylim()
        stale = not robot_hist or now - robot_hist[-1][0] > 1.0
        if robot_note is not None:
            robot_note.set_text("arms are only read while recording" if stale else "")

        if (
            blit["full"]
            or blit["bg"] is None
            or (blit["want"] and now - blit["last_full"] >= FULL_REDRAW_MIN_S)
        ):
            blit["full"] = blit["want"] = False
            blit["last_full"] = now
            fig.canvas.draw()  # on_draw keeps the new background
        else:
            fig.canvas.restore_region(blit["bg"])
            draw_dynamic()
            fig.canvas.blit(fig.bbox)
        fig.canvas.flush_events()
        time.sleep(max(0.0, period - (time.monotonic() - tick)))


# ---------------------------------------------------------------------------
# Recorder side
# ---------------------------------------------------------------------------


class LivePreview:
    """Session-long live view: some cameras, every tactile sensor, follower proprio."""

    def __init__(
        self,
        cameras,
        names: List[str],
        tactile=None,
        title: str = "rd record - live view",
        robot: bool = True,
    ):
        self.cameras = [c for c in cameras if c.name in names]
        self.names = [c.name for c in self.cameras]
        self._last: Dict[str, float] = {}
        self._last_robot = 0.0
        geometry = dict(tactile.geometry) if tactile is not None else {}
        for n, g in geometry.items():  # HDR sensors: colour bar label
            if isinstance(g, dict):
                geometry[n] = {
                    **g,
                    "hdr": bool((tactile.sensors.get(n) or {}).get("hdr")),
                }
        ctx = mp.get_context("spawn")
        self._q: "mp.Queue" = ctx.Queue(maxsize=64)
        self._proc = ctx.Process(
            target=_viz_process,
            args=(self._q, self.names, geometry, title, robot),
            daemon=True,
            name="rd-live-view",
        )
        self._proc.start()
        self._alive_checked = 0.0
        self._alive = True
        self._tactile = tactile
        if tactile is not None and geometry:
            tactile.live_callback = self.offer_tactile
        self._idle_on = threading.Event()
        self._idle_lock = threading.Lock()
        self._closing = threading.Event()
        self._idle = threading.Thread(
            target=self._idle_loop, daemon=True, name="preview-idle"
        )
        self._idle.start()

    # -- plumbing -----------------------------------------------------------

    def is_open(self) -> bool:
        """False once the window was closed (checked at most once a second)."""
        now = time.monotonic()
        if self._alive and now - self._alive_checked > 1.0:
            self._alive_checked = now
            self._alive = self._proc.is_alive()
        return self._alive

    def _put(self, item) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass  # display is behind: drop this one
        except Exception:
            pass  # never let the preview hurt recording

    # -- data in ------------------------------------------------------------

    def maybe_offer(self, camera) -> None:
        """Called right after a successful grab(), on the grabbing thread."""
        if camera.name not in self.names or not self.is_open():
            return
        now = time.monotonic()
        if now - self._last.get(camera.name, 0.0) < 1.0 / PREVIEW_FPS:
            return
        self._last[camera.name] = now
        try:
            import cv2

            color = camera.get_frame().color
            h, w = color.shape[:2]
            small = cv2.resize(
                color,
                (PREVIEW_W, int(round(h * PREVIEW_W / w))),
                interpolation=cv2.INTER_AREA,
            )
            from raiden.dataset.geometry import FLIP_CAMERAS  # mounted upside down

            if camera.name in FLIP_CAMERAS:  # show it upright, as converted
                small = cv2.rotate(small, cv2.ROTATE_180)
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self._put(("cam", camera.name, jpg.tobytes()))
        except Exception:
            pass

    def offer_tactile(self, msg: dict) -> None:
        """TactileSensors.live_callback: latest frame per sensor, ~15 Hz."""
        if not self.is_open():
            return
        try:
            frames = {
                n: np.asarray(v, dtype=np.int32) for n, v in msg["sensors"].items()
            }  # HDR > int16
            self._put(
                ("tac", float(msg.get("t", time.time())), frames, msg.get("hz") or {})
            )
        except Exception:
            pass

    def maybe_offer_robot(self, obs: Dict[str, Dict[str, np.ndarray]]) -> None:
        """Called from the recorder's robot loop with get_all_observations()."""
        now = time.monotonic()
        if now - self._last_robot < 1.0 / ROBOT_HZ or not self.is_open():
            return
        self._last_robot = now
        try:
            sample = {}
            for key, _ in _FOLLOWERS:
                o = obs.get(key)
                if not o:
                    continue
                sample[key] = (
                    float(np.ravel(o.get("gripper_pos", [np.nan]))[0]),
                    float(np.ravel(o.get("gripper_eff", [np.nan]))[0]),
                    float(np.linalg.norm(o["joint_eff"]))
                    if "joint_eff" in o
                    else np.nan,
                )
            if sample:
                self._put(("robot", time.time(), sample))
        except Exception:
            pass

    def episode_started(
        self, label: str = "", tactile_baselines: Optional[dict] = None
    ) -> None:
        """The episode began; `tactile_baselines` ({sensor: counts}) is the baseline the
        sidecar just reset, so the window shows the same zero the take stores."""
        if tactile_baselines:
            try:
                self._q.put(
                    ("tac_baseline", tactile_baselines), timeout=0.5
                )  # must not drop
            except Exception:
                pass
        self._put(
            ("status", {"recording": True, "since": time.time(), "episode": label})
        )

    def episode_stopped(self) -> None:
        self._put(("status", {"recording": False}))

    def set_status(self, text: str, tactile_baselines: Optional[dict] = None) -> None:
        """Show ``text`` as the status line (for commands other than rd record), and
        zero the tactile panels against ``tactile_baselines`` ({sensor: counts})."""
        try:
            if tactile_baselines:
                self._q.put(("tac_baseline", tactile_baselines), timeout=0.5)
            self._q.put(("status", {"text": text}), timeout=0.5)
        except Exception:
            pass

    def label_tactile(self, sensor: str, label: str) -> None:
        """Show ``label`` instead of ``sensor`` in that sensor's panel title."""
        try:
            self._q.put(("tac_label", {sensor: label}), timeout=0.5)
        except Exception:
            pass

    # -- between episodes ---------------------------------------------------

    def _idle_loop(self) -> None:
        while not self._closing.is_set():
            if not self._idle_on.wait(timeout=0.2):
                continue
            if not self.cameras or not self.is_open():
                time.sleep(0.2)
                continue
            with self._idle_lock:
                if not self._idle_on.is_set():
                    continue
                for cam in self.cameras:
                    try:
                        if cam.grab():
                            self.maybe_offer(cam)
                    except Exception:
                        time.sleep(0.05)

    def resume_idle(self) -> None:
        """Keep the window live while no episode is recording."""
        self._idle_on.set()

    def pause_idle(self) -> None:
        """Hand the cameras back to the recorder; returns once no idle grab is running."""
        self._idle_on.clear()
        with self._idle_lock:
            pass

    def close(self) -> None:
        self._closing.set()
        self.pause_idle()
        if (
            self._tactile is not None
            and self._tactile.live_callback == self.offer_tactile
        ):
            self._tactile.live_callback = None
        try:
            self._q.put(None, timeout=1.0)
        except Exception:
            pass
        self._proc.join(timeout=3.0)
        if self._proc.is_alive():
            self._proc.terminate()


def preview_names(cameras, which: str) -> Optional[List[str]]:
    """Cameras for --preview: 'all', 'wrist' or 'none' (None = no window at all).
    With 'wrist' and no wrist camera the window still shows tactile and proprio."""
    if which == "none":
        return None
    if which == "all":
        return [c.name for c in cameras]
    return [c.name for c in cameras if "wrist" in c.name]
