"""Discover and upload demonstration recordings on S3.

The local ``data/`` tree is mirrored stage-first under one S3 base:
``s3://<bucket>/<base>/raw/<task>/<recording>/`` (beside ``processed`` and
``shards``), each recording holding a ``metadata.json`` plus ``robot_data.npz``
and ``cameras/``.  :func:`upload_dir` is the single transfer primitive shared by
``rd record`` and ``rd upload``.  Episode uploads (``rd record``,
``rd upload``) also publish ``manifest.json`` as the last object under the
recording — see :func:`_put_episode_manifest`.

:func:`discover_s3_demonstrations` lists recordings under ``<base>/raw`` and
returns one :class:`S3Demo` each; :func:`import_new_s3_demonstrations` syncs them
into the local DB so the console can surface demos that live only on S3.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class S3Demo:
    """A demonstration recording found on S3.

    Attributes
    ----------
    s3_path : str        full ``s3://bucket/prefix/<task>/<recording>`` URI.
    rel_path : str       ``<task>/<recording>`` (identity within the prefix).
    metadata : dict      parsed recording metadata.json.
    """

    s3_path: str
    rel_path: str
    metadata: Dict

    @property
    def task_name(self) -> str:
        return self.metadata.get("task_name", "")

    @property
    def task_instruction(self) -> str:
        return self.metadata.get("task_instruction", "")

    @property
    def timestamp(self) -> str:
        return self.metadata.get("timestamp", "")

    @property
    def teacher_name(self) -> Optional[str]:
        return self.metadata.get("teacher_name")

    @property
    def status(self) -> str:
        return self.metadata.get("status", "success")

    @property
    def station_name(self) -> Optional[str]:
        return self.metadata.get("station_name")

    @property
    def control(self) -> Optional[str]:
        return self.metadata.get("control")


def _s3_client():
    import boto3

    return boto3.client("s3")


def discover_s3_demonstrations(bucket: str, prefix: str, client=None) -> List[S3Demo]:
    """List demonstration recordings under ``s3://bucket/prefix/``.

    A recording is any directory that directly contains ``metadata.json``.
    Returns one :class:`S3Demo` per recording (metadata parsed from S3).

    Args:
        bucket: S3 bucket name.
        prefix: Key prefix to scan (e.g. ``"demonstrations"``).
        client: Optional pre-built boto3 S3 client (else one is created).
    """
    s3 = client or _s3_client()
    prefix = prefix.rstrip("/") + "/"

    # Find every ".../metadata.json" key under the prefix — each marks a recording.
    paginator = s3.get_paginator("list_objects_v2")
    meta_keys: List[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/metadata.json"):
                meta_keys.append(key)

    demos: List[S3Demo] = []
    for key in sorted(meta_keys):
        rec_key = key[: -len("/metadata.json")]  # ".../<task>/<recording>"
        rel_path = rec_key[len(prefix) :]  # "<task>/<recording>"
        try:
            body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            metadata = json.loads(body)
        except Exception:
            # Skip recordings whose metadata can't be read/parsed.
            continue
        demos.append(
            S3Demo(
                s3_path=f"s3://{bucket}/{rec_key}",
                rel_path=rel_path,
                metadata=metadata,
            )
        )
    return demos


def _path_tail(path: Optional[str]) -> Optional[str]:
    """Return the ``<task>/<recording>`` tail of a local raw path, or None."""
    if not path:
        return None
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else None


def _sanitize(s: str) -> str:
    """Make a string safe for an S3 key segment (no slashes/colons/spaces)."""
    out = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in s.strip())
    return out.strip("-") or "unknown"


def _split_s3_uri(uri: str) -> Tuple[str, str]:
    """Split ``s3://bucket/key/...`` into ``(bucket, key)``."""
    rest = uri[len("s3://") :] if uri.startswith("s3://") else uri
    bucket, _, key = rest.partition("/")
    return bucket, key


def sync_demo_metadata(demo: Dict, updates: Dict, client=None) -> None:
    """Apply *updates* to a demonstration's ``metadata.json`` in every location.

    Curation fields (``status``, ``converted``, ``teacher_name`` …) live in the
    DB *and* in each recording's ``metadata.json`` so the DB can be rebuilt from
    S3 (see :func:`import_new_s3_demonstrations`).  Whenever a DB field changes
    after the recording is written, call this so the metadata stays in step:

    * the local copy (``<raw_data_path>/metadata.json``) is patched in place;
    * the single S3 object (``<s3_data_path>/metadata.json``) is re-uploaded via
      ``put_object`` — a direct overwrite, so it is not subject to the
      same-size skip in :func:`upload_dir` (``"success"`` and ``"failure"`` are
      both 7 bytes and would otherwise be skipped on re-upload);
    * ``<s3_data_path>/manifest.json`` is rebuilt from the local recording and
      re-put after it, so the manifest's hash of ``metadata.json`` stays true
      and ingestion sees an event for the curation change.  Skipped when the
      local recording dir is not on this machine.

    *demo* is a DB row dict; *updates* maps metadata keys to new values.
    Best-effort: a missing local file or any S3 error is swallowed so a DB write
    is never blocked by metadata sync.
    """
    # Merge onto the current local metadata if present, else start from updates.
    merged = dict(updates)
    raw = demo.get("raw_data_path")
    local_meta_file = Path(raw) / "metadata.json" if raw else None
    if local_meta_file is not None and local_meta_file.exists():
        try:
            merged = {**json.loads(local_meta_file.read_text()), **updates}
        except Exception:
            pass
        try:
            local_meta_file.write_text(json.dumps(merged, indent=2))
        except Exception:
            pass

    s3_uri = demo.get("s3_data_path")
    if not s3_uri:
        return
    try:
        bucket, key = _split_s3_uri(s3_uri)
        meta_key = f"{key.rstrip('/')}/metadata.json"
        s3 = client or _s3_client()
        # If we had no local base, merge onto the S3 copy so we never drop
        # fields that only exist there.
        if local_meta_file is None or not local_meta_file.exists():
            try:
                body = s3.get_object(Bucket=bucket, Key=meta_key)["Body"].read()
                merged = {**json.loads(body), **updates}
            except Exception:
                pass
        s3.put_object(
            Bucket=bucket,
            Key=meta_key,
            Body=json.dumps(merged, indent=2).encode(),
        )
        if local_meta_file is not None and local_meta_file.exists():
            _put_episode_manifest(s3, bucket, key, local_meta_file.parent)
    except Exception:
        pass


def recording_s3_name(recording_dir: Path) -> str:
    """Globally-unique S3 folder name for a recording, from its metadata.json.

    Local recording dirs are per-machine sequential counters (``0000``,
    ``0001`` …), so two machines collecting the same task would collide on S3.
    We name the S3 folder ``<station>_<timestamp>`` (or just ``<timestamp>`` when
    no station is logged) using the recording's own metadata: the station
    (machine) name plus the recording time is unique across machines and stable
    across re-uploads.  Falls back to the local dir name if metadata is missing
    or has no timestamp.
    """
    recording_dir = Path(recording_dir)
    meta_file = recording_dir / "metadata.json"
    try:
        meta = json.loads(meta_file.read_text())
    except Exception:
        return recording_dir.name
    timestamp = meta.get("timestamp")
    if not timestamp:
        return recording_dir.name
    station = meta.get("station_name")
    stamp = _sanitize(timestamp)
    return f"{_sanitize(station)}_{stamp}" if station else stamp


def import_new_s3_demonstrations(bucket: str, prefix: str, db, client=None):
    """Sync the local DB with demonstration recordings on S3.

    For each recording under ``s3://bucket/prefix/``:

    * if it matches an existing local demonstration (same ``<task>/<timestamp>``
      tail) that lacks an ``s3_data_path``, tag that row with the S3 URI so it
      shows as living both locally and on S3;
    * otherwise, if it is not already in the DB, import it as a new S3-only row.

    Returns ``(imported, linked)``: counts of new rows added and existing rows
    tagged with their S3 location.
    """
    s3_demos = discover_s3_demonstrations(bucket, prefix, client=client)
    existing = db.get_demonstrations()
    known_s3 = {d.get("s3_data_path") for d in existing if d.get("s3_data_path")}
    # Map local raw-path tail → demo id, for demos not yet linked to S3.
    local_by_tail = {
        _path_tail(d.get("raw_data_path")): d["id"]
        for d in existing
        if d.get("raw_data_path") and not d.get("s3_data_path")
    }

    imported = 0
    linked = 0
    for demo in s3_demos:
        if demo.s3_path in known_s3:
            continue  # already linked
        local_id = local_by_tail.get(demo.rel_path)
        if local_id is not None:
            # Recording exists locally — tag it as also on S3.
            db.update_demonstration(local_id, s3_data_path=demo.s3_path)
            linked += 1
            continue
        # Truly new: import as an S3-only demonstration.
        task = db.get_task_by_name(demo.task_name)
        task_id = (
            task["id"] if task else db.add_task(demo.task_name, demo.task_instruction)
        )
        teacher_id = None
        if demo.teacher_name:
            teacher = db.get_teacher_by_name(demo.teacher_name)
            teacher_id = teacher["id"] if teacher else db.add_teacher(demo.teacher_name)
        db.import_s3_demonstration(
            s3_data_path=demo.s3_path,
            task_id=task_id,
            teacher_id=teacher_id,
            status=demo.status,
            converted=bool(demo.metadata.get("converted", False)),
            control=demo.control,
        )
        imported += 1
    return imported, linked


# ── upload ──────────────────────────────────────────────────────────────


def _parse_bucket_arg(
    bucket_arg: Optional[str],
    prefix_arg: Optional[str],
    default_bucket: Optional[str],
    default_prefix: str,
) -> Tuple[Optional[str], str]:
    """Resolve (bucket, prefix) from a CLI flag, falling back to config defaults.

    ``bucket_arg`` may be a bare bucket or an ``s3://bucket/prefix`` URI; an
    explicit ``prefix_arg`` always wins.
    """
    from raiden._config import _parse_s3_location

    if bucket_arg:
        bucket, embedded_prefix = _parse_s3_location(bucket_arg, default_prefix)
    else:
        bucket, embedded_prefix = default_bucket, default_prefix
    return bucket, (prefix_arg or embedded_prefix)


def _s3_existing_sizes(s3, bucket: str, prefix: str) -> Dict[str, int]:
    """Return ``{key: size}`` for all objects already under ``prefix``."""
    out: Dict[str, int] = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            out[obj["Key"]] = obj["Size"]
    return out


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest for a file without loading it all at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


MANIFEST_NAME = "manifest.json"


def _build_episode_manifest(local_dir: Path, episode_id: str) -> bytes:
    """Build a manifest for the local episode in memory.

    Lists every file under ``local_dir`` (except a stray local ``manifest.json``)
    with its size and SHA-256, and copies ``complete`` / ``status`` up from
    ``metadata.json`` so an ingestion job can decide from one object whether
    the episode is worth processing.  The bytes are deterministic apart from
    ``created_at``.
    """
    local_dir = Path(local_dir)
    files = []
    for file_path in sorted(local_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(local_dir).as_posix()
        if rel == MANIFEST_NAME:
            continue
        files.append(
            {
                "path": rel,
                "size": file_path.stat().st_size,
                "sha256": _sha256_file(file_path),
            }
        )
    meta: Dict = {}
    meta_file = local_dir / "metadata.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text())
        except Exception:
            meta = {}
    return json.dumps(
        {
            "manifest_schema_version": 1,
            "episode_id": episode_id,
            "created_at": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "complete": meta.get("complete"),
            "status": meta.get("status"),
            "files": files,
        },
        indent=2,
        sort_keys=True,
    ).encode()


def _put_episode_manifest(s3, bucket: str, dest_prefix: str, local_dir: Path) -> bool:
    """Publish ``<dest_prefix>/manifest.json`` describing the local episode.

    The manifest is the *last* object written for an episode and has a fixed
    key, so an S3 notification on ``*/manifest.json`` fires once per completed
    upload (and once more each time the episode is rewritten — see
    :func:`sync_demo_metadata`) rather than once per file.  A fixed key keeps
    re-runs of ``rd upload`` from re-announcing episodes that did not change;
    the caller decides whether anything changed (see :func:`upload_dir`).

    Seal guard: ``metadata.json`` is written by the recorder only when a
    recording stops, so a directory without one is still being written (or is
    not an episode at all) and gets no manifest.  Returns whether one was put.
    """
    local_dir = Path(local_dir)
    dest_prefix = dest_prefix.rstrip("/")
    if not (local_dir / "metadata.json").exists():
        print(
            f"  ⚠ {local_dir}: no metadata.json — recording looks unfinished, no manifest"
        )
        return False
    s3.put_object(
        Bucket=bucket,
        Key=f"{dest_prefix}/{MANIFEST_NAME}",
        Body=_build_episode_manifest(local_dir, dest_prefix),
        ContentType="application/json",
    )
    return True


def upload_dir(
    local_dir: Path,
    bucket: str,
    dest_prefix: str,
    rel_base: Optional[Path] = None,
    client=None,
    episode_manifest: bool = False,
) -> Tuple[int, int]:
    """Upload every file under ``local_dir`` to ``s3://bucket/<dest_prefix>/``.

    Each file's key is ``<dest_prefix>/<path relative to rel_base>`` (``rel_base``
    defaults to ``local_dir``).  Files already on S3 with the same size are
    skipped, so an interrupted upload resumes cheaply.  This is the single S3
    upload primitive shared by ``rd record`` and ``rd upload``.

    With ``episode_manifest=True`` (episode uploads only — not shards) a
    ``manifest.json`` is published under ``dest_prefix`` *after* the files, as
    the completion signal for ingestion.  It is written only when this call
    uploaded something or no manifest exists yet, so re-running ``rd upload``
    over a task after another session announces just the new episodes.  The
    manifest is not counted in the returned totals.

    Returns ``(uploaded, skipped)`` episode-file counts.
    """
    local_dir = Path(local_dir)
    rel_base = Path(rel_base) if rel_base is not None else local_dir
    dest_prefix = dest_prefix.rstrip("/")
    s3 = client or _s3_client()
    existing = _s3_existing_sizes(s3, bucket, dest_prefix + "/")

    uploaded = skipped = 0
    for file_path in sorted(local_dir.rglob("*")):
        if not file_path.is_file():
            continue
        key = f"{dest_prefix}/{file_path.relative_to(rel_base).as_posix()}"
        if existing.get(key) == file_path.stat().st_size:
            skipped += 1
            continue
        s3.upload_file(str(file_path), bucket, key)
        uploaded += 1

    if episode_manifest and (
        uploaded or f"{dest_prefix}/{MANIFEST_NAME}" not in existing
    ):
        _put_episode_manifest(s3, bucket, dest_prefix, local_dir)
    return uploaded, skipped


def upload_local_recordings(
    recording_dirs: List[Path], bucket: str, base: str, db=None, client=None
):
    """Upload local raw recordings to S3, mirroring the local data/ layout.

    Each recording is mirrored stage-first to ``s3://bucket/<base>/raw/<task>/
    <station>_<timestamp>/`` (preserving the ``raw`` stage so it sits beside
    ``processed`` and ``shards``).  The S3 folder is named from the recording's
    metadata rather than its local counter, so recordings of the same task from
    different machines never collide (see :func:`recording_s3_name`).
    Already-uploaded files are skipped.  A ``manifest.json`` is published per
    episode via :func:`upload_dir` as the ingestion signal.  When a *db* is
    given, the matching demonstration's ``s3_data_path`` is set so the console
    reflects that the recording now lives on S3.

    Returns a list of ``(recording_dir, s3_path, uploaded, skipped)`` per recording.
    """
    from raiden._config import S3_RAW_STAGE

    s3 = client or _s3_client()
    raw_base = f"{base.rstrip('/')}/{S3_RAW_STAGE}"
    results = []
    # Map local raw-path tail → demo id (to tag s3_data_path after upload).
    demo_by_tail = {}
    if db is not None:
        for d in db.get_demonstrations():
            tail = _path_tail(d.get("raw_data_path"))
            if tail:
                demo_by_tail[tail] = d["id"]

    for rec in recording_dirs:
        rec = Path(rec)
        # Layout: <base>/raw/<task>/<unique-name>/ — the local counter (rec.name)
        # is replaced by a collision-proof name derived from metadata.
        s3_name = recording_s3_name(rec)
        dest = f"{raw_base}/{rec.parent.name}/{s3_name}"
        uploaded, skipped = upload_dir(
            rec, bucket, dest, rel_base=rec, client=s3, episode_manifest=True
        )
        s3_path = f"s3://{bucket}/{dest}"
        if db is not None:
            tail = f"{rec.parent.name}/{rec.name}"
            demo_id = demo_by_tail.get(tail)
            if demo_id is not None:
                db.update_demonstration(demo_id, s3_data_path=s3_path)
        results.append((rec, s3_path, uploaded, skipped))
    return results
