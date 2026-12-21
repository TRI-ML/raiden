"""Tests for the press detection behind ``rd identify_tactile``.

WHY THIS EXISTS: identify_tactile names a board after the pad the operator presses.
If press detection picks up noise, unread taxels or a light brush, pads get the
wrong names and every recording after that has its tactile channels swapped.

Run with::

    uv run pytest tests/tactile/test_identify.py
"""

from raiden.tactile.identify import (
    PRESSED_COUNTS,
    PRESSED_TAXELS,
    _board_label,
    pressed_sensors,
)

N = 250
BASE = [1000.0] * N


def frame(n_pressed: int, above: float = PRESSED_COUNTS + 50) -> list:
    return [int(1000 + above)] * n_pressed + [1000] * (N - n_pressed)


def test_only_the_pressed_pad_is_reported():
    frames = {"a": frame(PRESSED_TAXELS + 10), "b": frame(0)}
    assert pressed_sensors(frames, {"a": BASE, "b": BASE}) == {"a": PRESSED_TAXELS + 10}


def test_too_few_taxels_is_not_a_press():
    frames = {"a": frame(PRESSED_TAXELS - 1)}
    assert pressed_sensors(frames, {"a": BASE}) == {}


def test_small_rise_is_not_a_press():
    frames = {"a": frame(N, above=PRESSED_COUNTS - 1)}
    assert pressed_sensors(frames, {"a": BASE}) == {}


def test_thresholds_can_be_raised():
    frames = {"a": frame(20, above=500)}
    assert pressed_sensors(frames, {"a": BASE}, min_counts=400, min_taxels=10)
    assert not pressed_sensors(frames, {"a": BASE}, min_counts=600)
    assert not pressed_sensors(frames, {"a": BASE}, min_taxels=30)


def test_unread_taxels_are_ignored():
    # -1 marks a taxel the board did not read, in the frame or in the baseline.
    frames = {"a": [-1] * N}
    baseline = [-1.0] * PRESSED_TAXELS + [1000.0] * (N - PRESSED_TAXELS)
    assert pressed_sensors(frames, {"a": baseline}) == {}
    assert pressed_sensors({"a": frame(N)}, {"a": [-1.0] * N}) == {}


def test_two_pads_pressed_are_both_reported():
    frames = {"a": frame(20), "b": frame(20)}
    assert sorted(pressed_sensors(frames, {"a": BASE, "b": BASE})) == ["a", "b"]


def test_board_label_from_usb_serial():
    port = (
        "/dev/serial/by-id/"
        "usb-STMicroelectronics_GENERIC_G431KBUX_CDC_in_FS_Mode_2000000000A1-if00"
    )
    assert _board_label(port, 0) == "board_2000000000A1"
    assert _board_label("/dev/ttyACM3", 2) == "board_2"
