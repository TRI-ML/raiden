"""OpenTac tactile data: load the takes ``rd record`` saved, decode HDR, zero, compute
shear, and write the full-rate streams ``rd convert`` keeps.

Plain numpy; nothing here imports OpenTac.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    import numpy as np

# ---------------------------------------------------------------------------
# Conversion helpers (used by rd convert; plain numpy, no OpenTac import)
# ---------------------------------------------------------------------------


def load_tactile_takes(rec_path: Path, rec_meta: dict) -> Dict[str, dict]:
    """Each sensor's take from <recording>/tactile/, with its frame times put on
    the reference camera's clock (ns). Empty when the episode has no tactile data."""
    import numpy as np

    tac_dir = Path(rec_path) / "tactile"
    meta = rec_meta.get("tactile") or {}
    if not tac_dir.is_dir():
        return {}
    offsets = [
        meta[k] for k in ("clock_offset_ns_start", "clock_offset_ns_stop") if k in meta
    ]
    if not offsets:
        print(
            "  Warning: tactile/ present but metadata.json has no clock offset; "
            "assuming the camera clock is the host clock"
        )
    offset_ns = float(np.mean(offsets)) if offsets else 0.0
    if len(offsets) == 2 and abs(offsets[1] - offsets[0]) > 5e6:
        print(
            f"  Warning: camera/host clock drifted {abs(offsets[1] - offsets[0]) / 1e6:.1f} ms "
            "during the episode; tactile aligned with the mean offset"
        )

    takes: Dict[str, dict] = {}
    for sensor_dir in sorted(p for p in tac_dir.iterdir() if p.is_dir()):
        npz_path = sensor_dir / "tactile.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as npz:
            take = {k: npz[k] for k in npz.files}
        if "hdr_table" in take:  # read in HDR: one scale for every frame
            take["raw_hdr"] = take["raw"]
            take["raw"] = hdr_plain_counts(take)
        take["t_ns"] = take["t_host"].astype(np.float64) * 1e9 + offset_ns
        take["dir"] = sensor_dir
        # Derived at full rate: zeroed counts and, when the skin has shear bumps,
        # each bump's shear (see compute_shear).
        take["zeroed"] = zero_tactile(take["raw"], take.get("baseline"))
        man_path = sensor_dir / "manifest.json"
        field = None
        if man_path.exists():
            with open(man_path) as f:
                field = shear_field(json.load(f), n_taxels=take["raw"].shape[1])
        if field is not None and take["zeroed"] is not None:
            take["shear"], take["shear_total"] = compute_shear(take["zeroed"], field)
            take["bump_centres_mm"] = field["centres"].astype(np.float32)
            take["bump_valid"] = field["valid"]
        elif field is None:
            print(
                f"  Note: tactile {sensor_dir.name}: no shear bumps in its manifest; "
                "shear not computed"
            )
        takes[sensor_dir.name] = take
    return takes


def physical_grid_rc(manifest: dict) -> "np.ndarray":
    """(n_taxels, 2) int [row, col] of each taxel on a regular grid, from where it physically
    sits: the manifest's `pixels` x/y in mm (`pixels_true` when present), y up, so row 0 is
    the top of the pad and col 0 its left edge -- the picture opentac_view draws.

    Not the `grid_rc` stored with the takes: that is [row_index, col_index] from `pixels`,
    the board's scan order, whose rows are pad order rather than position (the manifest:
    "Use 'pixels' for geometry"); drawn as an image it scrambles part of the pad.
    """
    import numpy as np

    pix = np.array(
        [p[:2] for p in (manifest.get("pixels_true") or manifest["pixels"])],
        dtype=np.float64,
    )
    xs, ys = np.unique(np.round(pix[:, 0], 3)), np.unique(np.round(pix[:, 1], 3))
    px = float(np.median(np.diff(xs))) if len(xs) > 1 else 1.0
    py = float(np.median(np.diff(ys))) if len(ys) > 1 else 1.0
    fc, fr = (pix[:, 0] - xs.min()) / px, (ys.max() - pix[:, 1]) / py
    col, row = np.round(fc).astype(np.int64), np.round(fr).astype(np.int64)
    off = max(np.abs(fc - col).max(), np.abs(fr - row).max())
    if off > 0.25:
        raise ValueError(f"taxels are not on a regular grid (off by {off:.2f} pitch)")
    rc = np.stack([row, col], axis=1)
    if len(np.unique(rc, axis=0)) != len(rc):
        raise ValueError("two taxels fall in the same grid cell")
    return rc


def shear_field(manifest: dict, n_taxels: Optional[int] = None) -> Optional[dict]:
    """The skin's shear bumps as weight matrices, following opentac.view.ShearField.

    Each taxel under a bump pulls that bump's vector along its unit direction from
    the bump centre (on a 2x2 group: right - left, top - bottom). An axis where all
    of a bump's taxels sit on one side (a bump the outline cut short) has no
    difference to measure, so its weights are zero. Positions are the skin's true
    layout (`pixels_true` when the manifest has one, else `pixels`), with bump
    centres recomputed from them, as opentac.manifest.drawn does.

    Returns {"wx", "wy", "wt": (n_taxels, n_bumps), "centres": (n_bumps, 2) mm,
    "valid": (n_bumps, 2) bool [x, y]}, or None when the manifest has no bumps.
    """
    import numpy as np

    shear = manifest.get("shear") or {}
    if not shear.get("bumps") or "b" not in shear:
        return None
    true = manifest.get("pixels_true")
    pix = np.array([p[:2] for p in (true or manifest["pixels"])], dtype=np.float64)
    group = np.asarray(shear["b"], dtype=np.int64)
    if len(group) != len(pix) or (n_taxels is not None and len(pix) != n_taxels):
        print(
            "  Warning: tactile manifest's shear grouping does not match its taxels; "
            "shear not computed"
        )
        return None
    centres = np.asarray(shear["bumps"], dtype=np.float64)
    if true:
        centres = np.array(
            [
                pix[group == g].mean(axis=0) if (group == g).any() else c
                for g, c in enumerate(centres)
            ]
        )
    n_bumps = len(centres)
    member = np.nonzero(group >= 0)[0]
    g = group[member]
    d = pix[member] - centres[g]
    norm = np.linalg.norm(d, axis=1)
    norm[norm == 0] = 1.0
    valid = np.zeros((n_bumps, 2), dtype=bool)
    for k in range(n_bumps):
        dk = d[g == k]
        if len(dk):
            valid[k] = [
                (dk[:, 0] > 1e-6).any() and (dk[:, 0] < -1e-6).any(),
                (dk[:, 1] > 1e-6).any() and (dk[:, 1] < -1e-6).any(),
            ]
    wx = np.zeros((len(pix), n_bumps))
    wy = np.zeros_like(wx)
    wt = np.zeros_like(wx)
    wx[member, g] = d[:, 0] / norm * valid[g, 0]
    wy[member, g] = d[:, 1] / norm * valid[g, 1]
    wt[member, g] = 1.0
    return dict(wx=wx, wy=wy, wt=wt, centres=centres, valid=valid)


def compute_shear(zeroed, field: dict):
    """Per-bump shear and pressure from zeroed counts.

    Taxels below their zero count as 0 (as in OpenTac). Returns
    (shear (n_frames, n_bumps, 2) float32 [x, y] in ADC counts, in the manifest's
    mm frame and sign convention; total (n_frames, n_bumps) float32, the bump's
    summed counts above zero). Not thresholded: OpenTac's viewer hides bumps with
    total < 300. This is a difference of counts, not a calibrated force.
    """
    import numpy as np

    v = np.asarray(zeroed, dtype=np.float64).clip(0, None)
    shear = np.stack([v @ field["wx"], v @ field["wy"]], axis=-1)
    return shear.astype(np.float32), (v @ field["wt"]).astype(np.float32)


def hdr_plain_counts(take: dict):
    """An HDR take's values as the reading the highest gain would give without
    saturating, (frames, taxels) int32, -1 where a taxel was not read.

    The board sends each value with its pass in bits 12-15 (value = raw + 4096 x pass).
    As opentac.record.hdr_counts: counts above the zero at the highest gain are
    (raw - zero[pass]) / gain[pass]; adding the zero at the highest gain gives the plain
    reading, which is exactly the value sent for a taxel that did not saturate (pass 0).
    So HDR and non-HDR takes share one scale; saturated taxels go past 4095. Frames not
    read in HDR (hdr_table -1) are kept as sent. (Raster only: what the sidecar uses.)
    """
    import numpy as np

    raw = take["raw"].astype(np.int64)
    index = np.asarray(take["hdr_table"])
    read = (take["sampled"] if "sampled" in take else np.ones(raw.shape, bool)) & (
        raw >= 0
    )
    out = raw.copy()
    taxel = np.arange(raw.shape[1])
    for i in np.unique(index[index >= 0]):
        rows = index == i
        r = np.where(read[rows], raw[rows], 0)
        p = np.minimum(r >> 12, take["hdr_gain"].shape[1] - 1)
        zero = take["hdr_zero"][i].astype(np.float64)  # (passes, taxels)
        c = ((r & 0x0FFF) - zero[p, taxel]) / take["hdr_gain"][i][p] + zero[0, taxel]
        out[rows] = np.where(read[rows], np.rint(c), -1)
    return out.astype(np.int32)


def zero_tactile(raw, baseline):
    """raw ADC counts minus the episode's baseline, rounded to int32 (HDR goes past
    int16; without HDR the values fit in int16 as before).

    Taxels not read (raw -1) or with no baseline (NaN, stored as -1) become 0.
    Returns None when there is no baseline.
    """
    import numpy as np

    if baseline is None:
        return None
    base = np.asarray(baseline, dtype=np.float64)
    raw = np.asarray(raw)
    z = np.rint(raw.astype(np.float64) - base)
    z[(raw < 0) | ~np.isfinite(np.broadcast_to(base, raw.shape)) | (base < 0)] = 0
    return z.astype(np.int32)


def write_tactile_streams(seq_dir: Path, takes: Dict[str, dict]) -> None:
    """Full-rate copy of every take in seq_dir/tactile/<sensor>.npz, timestamps on the
    camera clock, plus the sensor's manifest.json."""
    import shutil

    import numpy as np

    out_dir = Path(seq_dir) / "tactile"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, take in takes.items():
        # Everything in the take plus the derived zeroed / shear / shear_total /
        # bump_centres_mm / bump_valid (absent when they could not be computed).
        arrays = {
            k: v
            for k, v in take.items()
            if k not in ("dir", "t_ns", "t_host") and v is not None
        }
        arrays["timestamps_ns"] = take["t_ns"].astype(np.int64)
        arrays["t_host"] = take["t_host"]
        np.savez_compressed(out_dir / f"{name}.npz", **arrays)
        man = take["dir"] / "manifest.json"
        if man.exists():
            shutil.copy(man, out_dir / f"{name}_manifest.json")
