"""Default paths for user configuration files."""

import json
import os
from pathlib import Path

from raiden import robot_models as _robot_models

# A hardware backend (e.g. ``rd --sim``) may redirect the whole configuration
# tree: camera config, calibration, rig overrides and the recording database.
CONFIG_DIR = Path(
    os.environ.get("RAIDEN_CONFIG_DIR") or Path.home() / ".config" / "raiden"
).expanduser()
DB_DIR = CONFIG_DIR / "db"
WEIGHTS_DIR = CONFIG_DIR / "weights"

CAMERA_CONFIG = str(CONFIG_DIR / "camera.json")
CALIBRATION_FILE = str(CONFIG_DIR / "calibration_results.json")
CALIBRATION_POSES_FILE = str(
    CONFIG_DIR / "calibration_poses.json"
)  # legacy per-user location (superseded by rig_config)
# Separate poses file for the fidex wrist calibration replay, so it never
# collides with the ChArUco/handeye poses above.
# Rig configuration: shared defaults COMMITTED TO THE REPO (rig_config/),
# with per-user overrides in ~/.config/raiden/rig_config/.
#   calibration_reference.json     blessed camera placement, USER DIR ONLY
#                                  (see USER_ONLY_RIG_FILES): the first
#                                  calibration on a rig blesses it; later
#                                  recalibrations >=10cm/10deg off it block
#                                  recording until `rd align`
#   fidex_calibration_poses.json   arm pose(s) the fidex calibration replays
#   handeye_calibration_poses.json arm poses the ChArUco hand-eye flow replays
#
# READS resolve the user override first, then the repo default (a one-line
# provenance message is printed). WRITES (re-recording poses, blessing a new
# reference) always go to the USER dir — running a CLI never dirties the git
# tree. Promoting a personal file to the shared default is an explicit act:
# copy it into rig_config/ and commit.
_REPO_RIG_CONFIG_DIR = Path(__file__).resolve().parents[1] / "rig_config"
# A checkout (including editable installs) reads the repo's rig_config/; an installed
# wheel (raiden as a dependency) carries a copy inside the package (pyproject:
# [tool.hatch.build.targets.wheel.force-include]).
RIG_CONFIG_DIR = (
    _REPO_RIG_CONFIG_DIR
    if _REPO_RIG_CONFIG_DIR.is_dir()
    else Path(__file__).resolve().parent / "_rig_defaults"
)
USER_RIG_CONFIG_DIR = CONFIG_DIR / "rig_config"


def rig_file(name: str) -> str:
    """Resolve a rig-config file: user override if present, else repo default.
    Files in USER_ONLY_RIG_FILES never fall back to the repo (the path is
    returned even if it does not exist yet). Prints which source is used
    (once per file per process)."""
    user = USER_RIG_CONFIG_DIR / name
    repo = RIG_CONFIG_DIR / name
    if name in USER_ONLY_RIG_FILES:
        chosen, tag = user, ("user" if user.exists() else "user, not yet created")
    else:
        chosen, tag = (
            (user, "user override") if user.exists() else (repo, "repo default")
        )
    if name not in _rig_announced:
        _rig_announced.add(name)
        print(f"  [rig_config] {name}: {tag} ({chosen})")
    return str(chosen)


def rig_file_for_write(name: str) -> str:
    """Where rig-config WRITES go: always the user dir, never the repo."""
    USER_RIG_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    return str(USER_RIG_CONFIG_DIR / name)


_rig_announced: set = set()

CALIBRATION_REFERENCE = "calibration_reference.json"
# Per-rig state, never shipped as a repo default: another rig's placement
# would block every recording on a new station.
USER_ONLY_RIG_FILES = frozenset({CALIBRATION_REFERENCE})
FIDEX_CALIBRATION_POSES = "fidex_calibration_poses.json"
HANDEYE_CALIBRATION_POSES = "handeye_calibration_poses.json"
GRIPPER_CONFIG = "gripper.json"  # which gripper the arms carry (see gripper())
GRIPPERS = tuple(_robot_models.GRIPPERS)  # ("finray", "linear_4310")


def gripper() -> str:
    """The gripper the station's arms carry: ``finray`` (Fin-Ray fingers on i2rt's linear-4310 carriages, the YAM
    stations' fingers; the default) or ``linear_4310`` (i2rt's stock parallel jaws); see
    ``raiden.robot_models.GRIPPERS``. Read from the rig config's ``gripper.json`` (``{"gripper": "finray"}``; a
    station's own copy in ~/.config/raiden/rig_config/ wins over the repo default) or the ``RAIDEN_GRIPPER``
    environment variable, which wins over both.

    It sets the gripper the viewers draw, the point VR teleop moves with the hand (between the jaw tips), and the
    ``gripper`` recorded in each episode's metadata. The motor, stroke, command and kinematics are the same for both,
    so the gripper command, the recorded joints and the end-effector poses (i2rt's grasp_site) mean the same."""
    name = os.environ.get("RAIDEN_GRIPPER")
    if not name:
        try:
            name = json.loads(Path(rig_file(GRIPPER_CONFIG)).read_text()).get("gripper")
        except (OSError, ValueError):
            name = None
    name = (name or _robot_models.DEFAULT_GRIPPER).strip().lower()
    if name not in GRIPPERS:
        raise ValueError(
            f"gripper must be one of {GRIPPERS}, got {name!r} (rig_config/{GRIPPER_CONFIG} or RAIDEN_GRIPPER)"
        )
    return name


SPACEMOUSE_CONFIG = str(CONFIG_DIR / "spacemouse.json")
# Tactile sensors (raiden.tactile); tactile is off when it does not exist.
TACTILE_CONFIG = str(CONFIG_DIR / "tactile.json")

# S3 dataset layout.  The local data/ tree (raw/processed/shards) is mirrored
# under a single S3 base, stage-first:
#     s3://<bucket>/<base>/raw/<task>/<recording>/
#     s3://<bucket>/<base>/processed/<task>/<episode>/
#     s3://<bucket>/<base>/shards/<task>/
# RAIDEN_S3_BUCKET accepts a bare bucket ("my-bucket") or a full URI with an
# embedded base ("s3://my-bucket/yam_datasets/"); the embedded base wins.
from typing import Optional, Tuple  # noqa: E402

# Stage sub-paths within the base (mirror the local data/ layout). A hardware
# backend other than a physical station sets a namespace so its data lands in
# ``<base>/<namespace>/raw/...`` and never mixes with physical recordings.
_DATA_NAMESPACE = os.environ.get("RAIDEN_DATA_NAMESPACE", "").strip("/")
_STAGE_PREFIX = f"{_DATA_NAMESPACE}/" if _DATA_NAMESPACE else ""
S3_RAW_STAGE = _STAGE_PREFIX + "raw"
S3_PROCESSED_STAGE = _STAGE_PREFIX + "processed"
S3_SHARDS_STAGE = _STAGE_PREFIX + "shards"


def station_name() -> str:
    """Name of this collection station, from the active hardware backend.

    Used to make S3 recording folders unique across machines (local recording
    dirs are per-machine counters that would otherwise collide). A physical
    station uses its hostname.
    """
    from raiden.hardware import active  # noqa: PLC0415

    return active().station_name()


def _parse_s3_location(
    raw: Optional[str], default_prefix: str
) -> Tuple[Optional[str], str]:
    """Split a bucket env value into (bucket, base_prefix).

    Accepts ``my-bucket``, ``s3://my-bucket``, or ``s3://my-bucket/some/base/``.
    """
    if not raw:
        return None, default_prefix
    s = raw.strip()
    if s.startswith("s3://"):
        s = s[len("s3://") :]
    s = s.strip("/")
    if "/" in s:
        bucket, prefix = s.split("/", 1)
        return bucket, prefix
    return s, default_prefix


S3_BUCKET, S3_BASE_PREFIX = _parse_s3_location(
    os.environ.get("RAIDEN_S3_BUCKET"),
    os.environ.get("RAIDEN_S3_BASE_PREFIX", "demonstrations"),
)

# Passive GELLO leader configs (raiden.control.gello).
#   GELLO_CONFIG_DIR/<nickname>.json  — one per physical GELLO device
#       {nickname, port, baudrate, joint_ids, joint_offsets, joint_signs, gripper_config}
#   GELLO_TELEOP_CONFIG               — role -> nickname map, e.g. {"left": "pikachu"}
GELLO_CONFIG_DIR = CONFIG_DIR / "gello"
GELLO_TELEOP_CONFIG = str(CONFIG_DIR / "gello_teleop.json")
