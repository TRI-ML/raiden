"""Tactile sidecar for raiden: streams OpenTac boards and writes one take per sensor per episode.

raiden starts it with its own Python (the opentac extra must be installed) and talks
to it over stdin/stdout (see raiden/tactile/opentac/sensors.py):

    python raiden/tactile/opentac/sidecar.py --config ~/.config/raiden/tactile.json

Protocol: one JSON object per line.
    in : {"cmd": "start", "dir": "<episode>/tactile"}   start a take for every sensor
         {"cmd": "stop"}                                save the takes, reply with stats
         {"cmd": "quit"}                                close the boards and exit
         {"cmd": "zero"}                                reset every baseline (as "start"
                                                        does) without starting a take
         {"cmd": "stream", "on": true|false}            send every frame (for policies)
    out: {"event": "ready", "sensors": {...}, "geometry": {...}} once, then one
         {"ok": ..., ...} reply per command. Between replies, {"event": "live", ...}
         lines carry each sensor's latest frame at LIVE_HZ for raiden's live view, and
         while streaming, {"event": "frames", "sensors": {name: {"t": [...], "raw": [[...]]}}}
         lines carry every new frame, STREAM_HZ times a second (t = host unix s,
         raw = int counts exactly as a take stores them, -1 = not read).
Logs go to stderr.

Every sensor reads continuously from start-up, so a take begins on the first frame
after "start". The baseline is reset at every "start": the mean of each sensor's last
BASELINE_FRAMES frames (the same zero as opentac_view.py's `b` key) is saved with the
take as `baseline` and sent back to raiden, so the live view uses the same zero.
Keep hands off the sensors when you press start: a sensor whose baseline sits well
above its zero at the start of the session is reported as pressed.

HDR (on unless tactile.json has "hdr": false): each board reads every taxel at the highest gain
and re-reads the ones that saturate (3800 counts) at lower gains, in the same frame
(opentac Sensor.hdr()). At start-up each board first measures its zero at every gain
(~1 s), so nothing may touch the pads then. Every value this script hands out (live,
stream, baseline) is the reading the highest gain would give without saturating: the
HDR counts above zero plus that gain's zero. Below saturation that is exactly the
plain reading, so HDR and non-HDR data are on one scale; saturated taxels just go
past 4095. Takes store the board's encoded values plus the tables (opentac's format);
raiden's converter decodes them the same way.

List the boards plugged in, with the stable path to put in tactile.json:

    rd list_tactile
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

BASELINE_S = 0.5  # history kept per sensor
BASELINE_FRAMES = (
    30  # frames averaged into an episode's baseline (opentac_view.py's value)
)
PRESSED_COUNTS = 150  # a baseline taxel this far above the session's zero looks pressed
PRESSED_TAXELS = 5  # ... and this many such taxels make the sensor "pressed"
LIVE_HZ = 15.0
STREAM_HZ = 100.0  # batches per second while streaming every frame
STREAM_MAX = 2000  # frames kept per sensor if nobody reads the stream
# Board LED while raiden uses it ("led_mode" in tactile.json overrides): off, or one of
# OpenTac's modes (manual, identity, heartbeat, sensor). The firmware does not keep
# it across power cycles, so it is set every time a board is opened.
LED_MODE = "off"
# Per-taxel mux settle, µs ("mux_settle_us" in tactile.json overrides). It sets the
# frame rate of the free-running raster scan, and every frame is saved: on a
# 250-taxel READOUT60 skin, 8 -> ~240 Hz, 4 -> ~310 Hz, 1 -> ~400 Hz (the firmware's
# minimum). OpenTac uses 8: untouched taxels read higher at shorter settles, and its
# force calibration was made at 8.
MUX_SETTLE_US = 8
# High dynamic range ("hdr" in tactile.json overrides): on, so firm contact is read
# past 4095 counts instead of clipping there.
HDR = True


def enable_hdr(sensor, name: str) -> None:
    """HDR on (zero at every gain first: nothing may touch the skin)."""
    table = sensor.hdr()
    log(
        f"{name}: HDR on, gains {', '.join(table.labels())}, re-read at {table.clip} counts"
    )


def counts(frame) -> np.ndarray:
    """A frame's taxels as the reading the highest gain would give: in HDR, counts above
    the zero at that gain plus that zero (= the plain reading below saturation)."""
    v = np.asarray(frame.taxels, dtype=np.float32)
    table = getattr(frame, "hdr", None)
    return v + table.zero[0].astype(np.float32) if table is not None else v


def set_led(sensor, mode: str, name: str) -> None:
    try:
        sensor.set("LED_MODE", mode)
    except Exception as exc:  # never stop recording over an LED
        log(f"{name}: could not set LED_MODE={mode}: {exc}")


_stdout_lock = threading.Lock()  # replies and live frames share stdout


def log(msg: str) -> None:
    print(f"[tactile] {msg}", file=sys.stderr, flush=True)


def reply(obj: dict) -> None:
    line = json.dumps(obj) + "\n"
    with _stdout_lock:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):  # raiden already closed its end
            pass


def by_id_paths() -> dict[str, str]:
    """/dev/ttyACMn -> /dev/serial/by-id/... (stable across replugging)."""
    out = {}
    root = Path("/dev/serial/by-id")
    if root.is_dir():
        for link in root.iterdir():
            out[os.path.realpath(link)] = str(link)
    return out


def list_boards() -> int:
    from opentac.device import Sensor
    from opentac.device.link import not_found, survey

    stable = by_id_paths()
    ports = survey()
    found = {p: k for p, k in ports.items() if k == "board"}
    if not found:
        print(not_found("board", ports))  # says why: no device, permissions, busy
        return 1
    print(
        f"{len(found)} board(s). Put the by-id paths in ~/.config/raiden/tactile.json:\n"
    )
    for port in sorted(found):
        try:
            with Sensor(port, raster=False, mux_settle_us=None, imu=None) as s:
                stored = s.stored
                skin = f"skin {stored['config_id']:08X}" if stored else "no skin"
                have = (
                    "manifest cached"
                    if s.manifest is not None
                    else "NO manifest on this computer"
                )
                print(f"  {port}  {s.board_name}, {skin}, {have}")
        except Exception as exc:  # one bad board should not hide the rest
            print(f"  {port}  could not open: {exc}")
        print(
            f"      {stable.get(os.path.realpath(port), '(no /dev/serial/by-id link)')}"
        )
    return 0


class Stream(threading.Thread):
    """One board: reads every frame, keeps a short history for the baseline,
    and adds frames to the current take while recording."""

    def __init__(
        self,
        name: str,
        port: str,
        led_mode: str = LED_MODE,
        mux_settle_us: int = MUX_SETTLE_US,
        hdr: bool = False,
    ):
        super().__init__(daemon=True, name=f"tactile-{name}")
        from opentac.device import Sensor

        self.name, self.port, self.led_mode = name, port, led_mode
        self.mux_settle_us = int(mux_settle_us)
        self.hdr = bool(hdr)
        self.sensor = Sensor(port, mux_settle_us=self.mux_settle_us)
        if self.sensor.manifest is None:
            self.sensor.close()
            raise RuntimeError(
                f"{name} ({port}): this computer has no manifest for the board's skin. "
                f"Run `opentac setup <manifest> --port {port}` first"
            )
        # LED and the board's settings (saved with every take). Done here, before
        # the reader thread starts: the serial port must only ever have one reader.
        set_led(self.sensor, self.led_mode, name)
        if self.hdr:
            enable_hdr(self.sensor, name)
        from opentac.record import session

        self.context = session(self.sensor)
        self.recent: collections.deque = collections.deque()
        self.baseline = None  # reset at every episode start
        self.session_zero = (
            None  # first baseline of the session, to spot a pressed sensor
        )
        self.first_t = None
        self.hz = 0.0  # frames per second, for the live view
        self.take = None
        self.streaming = False  # queue every frame for publish_stream
        self.outbox: collections.deque = collections.deque(maxlen=STREAM_MAX)
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.error: Exception | None = None
        self.n_seen = 0

    def run(self) -> None:
        """Read frames; if the board drops off USB, keep trying to reopen it.
        Frames missed while it is away are simply absent from the take
        (take.json's missing_frames and the t_host gaps show where)."""
        from opentac.device import Sensor

        while not self.halt.is_set():
            try:
                for frame in self.sensor.frames():
                    if self.halt.is_set():
                        return
                    with self.lock:
                        if self.error is not None:
                            log(f"{self.name}: back")
                            self.error = None
                        self.n_seen += 1
                        values = counts(frame)
                        self.recent.append((frame.t, values))
                        while self.recent and frame.t - self.recent[0][0] > BASELINE_S:
                            self.recent.popleft()
                        if len(self.recent) > 1:
                            span = self.recent[-1][0] - self.recent[0][0]
                            self.hz = (len(self.recent) - 1) / span if span > 0 else 0.0
                        if self.first_t is None:
                            self.first_t = frame.t
                        elif (
                            self.session_zero is None
                            and frame.t - self.first_t > 1.0
                            and len(self.recent) >= BASELINE_FRAMES
                        ):
                            self.session_zero = self._mean_recent()
                        if self.take is not None:
                            self.take.add(frame)
                        if self.streaming:
                            # as opentac.record.Take.add, but int32 (HDR goes past int16)
                            v = np.where(
                                frame.mask, np.nan_to_num(np.rint(values), nan=-1), -1
                            )
                            self.outbox.append((frame.t, v.astype(np.int32)))
            except Exception as exc:
                if self.halt.is_set():
                    return
                if self.error is None:
                    log(f"{self.name}: stream stopped ({exc}); reconnecting")
                self.error = exc
                with self.lock:
                    self.recent.clear()  # no baseline from before the gap
                try:
                    self.sensor.close()
                except Exception:
                    pass
                while not self.halt.is_set():
                    time.sleep(1.0)
                    try:
                        sensor = Sensor(self.port, mux_settle_us=self.mux_settle_us)
                    except Exception:
                        continue
                    set_led(
                        sensor, self.led_mode, self.name
                    )  # a replug boots it to heartbeat
                    if self.hdr:
                        try:  # HDR's zero is measured now, maybe under load
                            enable_hdr(sensor, self.name)
                            log(
                                f"{self.name}: HDR zero re-measured after the reconnect"
                            )
                        except Exception as exc:
                            log(f"{self.name}: HDR failed after the reconnect ({exc})")
                    try:
                        from opentac.record import session

                        self.context = session(sensor)  # same thread as the reads
                    except Exception:
                        pass
                    self.sensor = sensor
                    break

    def _mean_recent(self):
        """Mean of the last BASELINE_FRAMES frames (call with self.lock held)."""
        stack = [v for _, v in list(self.recent)[-BASELINE_FRAMES:]]
        return np.nanmean(np.stack(stack), axis=0) if stack else None

    def reset_baseline(self, wait_s: float = 1.0) -> dict:
        """A fresh baseline from the latest frames (waits up to `wait_s` for enough
        of them, e.g. right after a reconnect). Returns a summary for raiden."""
        deadline = time.time() + wait_s
        while True:
            with self.lock:
                n = min(len(self.recent), BASELINE_FRAMES)
                if n >= BASELINE_FRAMES or time.time() > deadline:
                    self.baseline = self._mean_recent()
                    zero = self.session_zero
                    break
            time.sleep(0.02)
        info = dict(frames=n)
        if self.baseline is None:
            info["error"] = "no frames"
            return info
        info["mean"] = round(float(np.nanmean(self.baseline)), 1)
        if zero is not None:
            above = self.baseline - zero
            info["pressed_taxels"] = int(np.sum(above > PRESSED_COUNTS))
            info["max_above_session_zero"] = round(float(np.nanmax(above)), 1)
        return info

    def start_take(self, outdir: Path) -> None:
        from opentac.record import Take

        class EpisodeTake(Take):
            def _dir(
                self_inner,
            ) -> Path:  # write straight into <episode>/tactile/<name>
                return self_inner.outdir

        target = outdir / self.name
        if target.exists():  # a take left by an aborted attempt
            import shutil

            shutil.rmtree(target)
        context = dict(self.context)  # no board I/O here: the reader owns the port
        context["raiden_sensor"] = self.name
        context["baseline_frames"] = BASELINE_FRAMES
        with self.lock:  # self.baseline was just reset
            self.take = EpisodeTake(
                outdir / self.name,
                self.sensor.manifest,
                description=self.name,
                context=context,
            )

    def stop_take(self) -> dict:
        with self.lock:
            take, self.take = self.take, None
        if take is None:
            return dict(frames=0)
        path = take.save(baseline=self.baseline)
        if path is None:
            return dict(frames=0, path=None)
        span = take.t[-1] - take.t[0] if len(take) > 1 else 0.0
        return dict(
            frames=len(take),
            path=str(path),
            hz=round((len(take) - 1) / span, 1) if span > 0 else None,
            t_first=take.t[0],
            t_last=take.t[-1],
        )

    def close(self) -> None:
        self.halt.set()
        try:
            self.sensor.close()
        except Exception:
            pass


def live_geometry(manifest) -> dict:
    """What raiden's live view needs to draw a skin: the board's manifest itself
    (the opentac_sensor_code viewer draws from it: `pixels`, `w`/`h`, `outline`,
    `shear`)."""
    raw = getattr(manifest, "raw", manifest)
    return {"manifest": json.loads(json.dumps(raw))}


def publish_live(streams: "dict[str, Stream]", halt: threading.Event) -> None:
    """Each sensor's newest frame, LIVE_HZ times a second, for raiden's live view.
    Counts are rounded to int; -1 = taxel not read. Takes are unaffected."""
    period = 1.0 / LIVE_HZ
    while not halt.wait(period):
        out, hz = {}, {}
        for n, s in streams.items():
            with s.lock:
                latest = s.recent[-1] if s.recent else None
                hz[n] = round(s.hz, 1)
            if latest is not None:
                v = latest[1]
                out[n] = np.where(np.isnan(v), -1, np.rint(v)).astype(int).tolist()
        if out:
            reply(dict(event="live", t=time.time(), sensors=out, hz=hz))


def publish_stream(streams: "dict[str, Stream]", halt: threading.Event) -> None:
    """Every frame read since the last batch, STREAM_HZ times a second, for sensors
    with streaming on."""
    period = 1.0 / STREAM_HZ
    while not halt.wait(period):
        out = {}
        for n, s in streams.items():
            with s.lock:
                if not s.outbox:
                    continue
                batch = list(s.outbox)
                s.outbox.clear()
            out[n] = dict(
                t=[t for t, _ in batch], raw=np.stack([v for _, v in batch]).tolist()
            )
        if out:
            reply(dict(event="frames", sensors=out))


def serve(config_path: Path, hdr: "bool | None" = None) -> int:
    cfg = json.loads(config_path.read_text())
    if hdr is not None:  # --hdr on|off overrides tactile.json's "hdr"
        cfg["hdr"] = hdr
    sensors = cfg.get("sensors", {})
    if not sensors:
        reply(dict(event="error", error=f"no sensors listed in {config_path}"))
        return 1

    streams: dict[str, Stream] = {}
    try:
        led_mode = str(cfg.get("led_mode", LED_MODE))
        mux_settle_us = int(cfg.get("mux_settle_us", MUX_SETTLE_US))
        for name, port in sensors.items():
            streams[name] = Stream(
                name, port, led_mode, mux_settle_us, bool(cfg.get("hdr", HDR))
            )
            log(f"{name}: {streams[name].sensor!r}")
    except Exception as exc:
        for s in streams.values():
            s.close()
        reply(dict(event="error", error=str(exc)))
        return 1
    for s in streams.values():
        s.start()

    # Wait for the first frames so a dead board shows up now, not mid-episode.
    deadline = time.time() + 3.0
    while time.time() < deadline and not all(s.n_seen for s in streams.values()):
        time.sleep(0.05)
    silent = [n for n, s in streams.items() if not s.n_seen]
    if silent:
        for s in streams.values():
            s.close()
        reply(dict(event="error", error=f"no frames from: {', '.join(silent)}"))
        return 1

    reply(
        dict(
            event="ready",
            sensors={
                n: dict(
                    port=s.port,
                    board=s.sensor.board_name,
                    skin=f"{s.sensor.manifest.config_id:08X}",
                    n_taxels=int(s.sensor.manifest.n),
                    hdr=bool(getattr(s.sensor, "hdr_on", False)),
                )
                for n, s in streams.items()
            },
            geometry={n: live_geometry(s.sensor.manifest) for n, s in streams.items()},
        )
    )

    halt_live = threading.Event()
    threading.Thread(
        target=publish_live, args=(streams, halt_live), daemon=True, name="tactile-live"
    ).start()
    threading.Thread(
        target=publish_stream,
        args=(streams, halt_live),
        daemon=True,
        name="tactile-stream",
    ).start()

    recording = False
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = msg.get("cmd")
            dead = {n: str(s.error) for n, s in streams.items() if s.error is not None}
            if cmd == "start":
                # Every sensor gets a take, even one that is reconnecting right now:
                # its frames start arriving when it comes back.
                outdir = Path(msg["dir"])
                outdir.mkdir(parents=True, exist_ok=True)
                # Reset every sensor's baseline from its latest frames, then start.
                info = {n: s.reset_baseline() for n, s in streams.items()}
                t_start = time.time()
                for s in streams.values():
                    s.start_take(outdir)
                recording = True
                pressed = {
                    n: i["pressed_taxels"]
                    for n, i in info.items()
                    if i.get("pressed_taxels", 0) >= PRESSED_TAXELS
                }
                notes = []
                if dead:
                    notes.append(f"not streaming at start: {dead}")
                if pressed:
                    notes.append(
                        "baseline taken while pressed? taxels well above the session's "
                        f"zero: {pressed}"
                    )
                baselines = {
                    n: np.round(np.nan_to_num(s.baseline, nan=-1.0), 1).tolist()
                    for n, s in streams.items()
                    if s.baseline is not None
                }
                reply(
                    dict(
                        ok=True,
                        t_start=t_start,
                        baseline=info,
                        baselines=baselines,
                        **({"warning": "; ".join(notes)} if notes else {}),
                    )
                )
            elif cmd == "stop":
                t_stop = time.time()
                stats = {n: s.stop_take() for n, s in streams.items()}
                recording = False
                empty = [n for n, st in stats.items() if not st.get("frames")]
                problems = {}
                if dead:
                    problems["not streaming at stop"] = dead
                if empty:
                    problems["no frames"] = empty
                reply(
                    dict(
                        ok=not empty,
                        t_stop=t_stop,
                        sensors=stats,
                        **({"warning": problems} if problems else {}),
                        **(
                            {"error": f"no tactile frames from: {', '.join(empty)}"}
                            if empty
                            else {}
                        ),
                    )
                )
            elif cmd == "zero":
                # The baseline reset of "start", without a take. The full-precision
                # baseline is what a take saves (float32) and what zeroing subtracts.
                info = {n: s.reset_baseline() for n, s in streams.items()}
                baselines = {
                    n: np.nan_to_num(s.baseline, nan=-1.0).astype(np.float32).tolist()
                    for n, s in streams.items()
                    if s.baseline is not None
                }
                pressed = {
                    n: i["pressed_taxels"]
                    for n, i in info.items()
                    if i.get("pressed_taxels", 0) >= PRESSED_TAXELS
                }
                notes = []
                if dead:
                    notes.append(f"not streaming: {dead}")
                if pressed:
                    notes.append(
                        "baseline taken while pressed? taxels well above the session's "
                        f"zero: {pressed}"
                    )
                reply(
                    dict(
                        ok=len(baselines) == len(streams),
                        baseline=info,
                        baselines=baselines,
                        **({"warning": "; ".join(notes)} if notes else {}),
                        **(
                            {}
                            if len(baselines) == len(streams)
                            else {
                                "error": "no baseline for: "
                                + ", ".join(n for n in streams if n not in baselines)
                            }
                        ),
                    )
                )
            elif cmd == "stream":
                on = bool(msg.get("on", True))
                for s in streams.values():
                    with s.lock:
                        s.outbox.clear()
                        s.streaming = on
                reply(dict(ok=True, streaming=on))
            elif cmd == "quit":
                break
            else:
                reply(dict(ok=False, error=f"unknown command {cmd!r}"))
        except Exception as exc:
            reply(dict(ok=False, error=f"{type(exc).__name__}: {exc}"))

    halt_live.set()
    if recording:  # raiden went away mid-episode: keep what we have
        for s in streams.values():
            s.stop_take()
    for s in streams.values():
        s.close()
    reply(dict(ok=True, event="closed"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--config",
        type=Path,
        default=Path.home() / ".config" / "raiden" / "tactile.json",
    )
    ap.add_argument(
        "--list", action="store_true", help="list the boards plugged in and exit"
    )
    ap.add_argument(
        "--hdr",
        choices=("on", "off"),
        default=None,
        help='HDR on or off for this session (default: tactile.json\'s "hdr")',
    )
    args = ap.parse_args()
    if args.list:
        return list_boards()
    return serve(args.config, None if args.hdr is None else args.hdr == "on")


if __name__ == "__main__":
    sys.exit(main())
