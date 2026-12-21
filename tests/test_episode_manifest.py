"""Tests for the per-episode ``manifest.json`` published by :func:`upload_dir`.

The manifest is the completion signal for cloud ingestion, so what matters is
*when* it is written: once per upload that changed something, never for a
half-written recording, and again when curation rewrites ``metadata.json``.

Run with the project venv (plain unittest + an in-memory fake S3 client)::

    .venv/bin/python -m unittest tests.test_episode_manifest -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from raiden.s3_sync import MANIFEST_NAME, sync_demo_metadata, upload_dir

BUCKET = "b"
DEST = "yam/raw/task/station_ts"
MANIFEST_KEY = f"{DEST}/{MANIFEST_NAME}"


class FakeS3:
    """In-memory boto3 stand-in: put_object / upload_file / list_objects_v2."""

    def __init__(self):
        self.store: dict[tuple[str, str], bytes] = {}
        self.puts: list[str] = []

    def put_object(self, Bucket, Key, Body, **_):
        self.store[(Bucket, Key)] = Body
        self.puts.append(Key)

    def upload_file(self, filename, bucket, key):
        self.store[(bucket, key)] = Path(filename).read_bytes()

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.store:
            raise KeyError(f"NoSuchKey: {Key}")
        data = self.store[(Bucket, Key)]

        class _Body:
            def read(self):
                return data

        return {"Body": _Body()}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        store = self.store

        class _Paginator:
            def paginate(self, Bucket, Prefix=""):
                yield {
                    "Contents": [
                        {"Key": k, "Size": len(v)}
                        for (b, k), v in store.items()
                        if b == Bucket and k.startswith(Prefix)
                    ]
                }

        return _Paginator()

    def manifest(self):
        return json.loads(self.store[(BUCKET, MANIFEST_KEY)])


def _episode(root: Path, with_meta: bool = True, status: str = "pending") -> Path:
    rec = root / "task" / "0000"
    (rec / "cameras").mkdir(parents=True)
    (rec / "cameras" / "left.svo2").write_bytes(b"svo" * 100)
    (rec / "robot_data.npz").write_bytes(b"npz" * 40)
    if with_meta:
        (rec / "metadata.json").write_text(
            json.dumps({"task_name": "task", "complete": True, "status": status})
        )
    return rec


class TestUploadDirManifest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_fresh_upload_emits_manifest_last(self):
        rec = _episode(self.root)
        s3 = FakeS3()
        uploaded, skipped = upload_dir(
            rec, BUCKET, DEST, client=s3, episode_manifest=True
        )

        # Manifest is not counted among the episode files.
        self.assertEqual((uploaded, skipped), (3, 0))
        self.assertEqual(s3.puts, [MANIFEST_KEY])
        m = s3.manifest()
        self.assertEqual(m["manifest_schema_version"], 1)
        self.assertEqual(m["episode_id"], DEST)
        self.assertTrue(m["complete"])
        self.assertEqual(m["status"], "pending")
        self.assertEqual(
            [f["path"] for f in m["files"]],
            ["cameras/left.svo2", "metadata.json", "robot_data.npz"],
        )
        npz = next(f for f in m["files"] if f["path"] == "robot_data.npz")
        self.assertEqual(npz["size"], 120)
        self.assertEqual(npz["sha256"], hashlib.sha256(b"npz" * 40).hexdigest())

    def test_rerun_with_nothing_new_is_silent(self):
        rec = _episode(self.root)
        s3 = FakeS3()
        upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
        s3.puts.clear()

        uploaded, skipped = upload_dir(
            rec, BUCKET, DEST, client=s3, episode_manifest=True
        )
        self.assertEqual((uploaded, skipped), (0, 3))
        self.assertEqual(s3.puts, [], "unchanged episode must not re-announce itself")

    def test_rerun_with_missing_manifest_emits_it(self):
        rec = _episode(self.root)
        s3 = FakeS3()
        upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
        del s3.store[(BUCKET, MANIFEST_KEY)]
        s3.puts.clear()

        uploaded, skipped = upload_dir(
            rec, BUCKET, DEST, client=s3, episode_manifest=True
        )
        self.assertEqual((uploaded, skipped), (0, 3))
        self.assertEqual(s3.puts, [MANIFEST_KEY])

    def test_rerun_with_new_file_reemits(self):
        rec = _episode(self.root)
        s3 = FakeS3()
        upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
        s3.puts.clear()
        (rec / "cameras" / "right.svo2").write_bytes(b"svo" * 50)

        uploaded, skipped = upload_dir(
            rec, BUCKET, DEST, client=s3, episode_manifest=True
        )
        self.assertEqual((uploaded, skipped), (1, 3))
        self.assertEqual(s3.puts, [MANIFEST_KEY])
        self.assertIn("cameras/right.svo2", [f["path"] for f in s3.manifest()["files"]])

    def test_unfinished_recording_gets_no_manifest(self):
        rec = _episode(self.root, with_meta=False)
        s3 = FakeS3()
        uploaded, _ = upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
        self.assertEqual(uploaded, 2)
        self.assertNotIn((BUCKET, MANIFEST_KEY), s3.store)

    def test_flag_off_emits_nothing(self):
        rec = _episode(self.root)
        s3 = FakeS3()
        upload_dir(rec, BUCKET, DEST, client=s3)
        self.assertEqual(s3.puts, [])

    def test_local_manifest_copy_is_not_listed(self):
        rec = _episode(self.root)
        (rec / MANIFEST_NAME).write_text("{}")
        s3 = FakeS3()
        upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
        self.assertNotIn(MANIFEST_NAME, [f["path"] for f in s3.manifest()["files"]])


class TestCurationReemitsManifest(unittest.TestCase):
    def test_sync_demo_metadata_refreshes_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = _episode(Path(tmp), status="pending")
            s3 = FakeS3()
            upload_dir(rec, BUCKET, DEST, client=s3, episode_manifest=True)
            old_meta_hash = next(
                f["sha256"]
                for f in s3.manifest()["files"]
                if f["path"] == "metadata.json"
            )
            s3.puts.clear()

            demo = {"raw_data_path": str(rec), "s3_data_path": f"s3://{BUCKET}/{DEST}"}
            sync_demo_metadata(demo, {"status": "success"}, client=s3)

            self.assertEqual(s3.puts, [f"{DEST}/metadata.json", MANIFEST_KEY])
            m = s3.manifest()
            self.assertEqual(m["status"], "success")
            new_meta_hash = next(
                f["sha256"] for f in m["files"] if f["path"] == "metadata.json"
            )
            self.assertNotEqual(old_meta_hash, new_meta_hash)
            self.assertEqual(
                new_meta_hash,
                hashlib.sha256((rec / "metadata.json").read_bytes()).hexdigest(),
            )

    def test_no_local_dir_skips_manifest_but_patches_metadata(self):
        s3 = FakeS3()
        s3.put_object(
            BUCKET, f"{DEST}/metadata.json", json.dumps({"status": "pending"}).encode()
        )
        s3.puts.clear()
        demo = {
            "raw_data_path": "/nonexistent/task/0000",
            "s3_data_path": f"s3://{BUCKET}/{DEST}",
        }
        sync_demo_metadata(demo, {"status": "failure"}, client=s3)
        self.assertEqual(s3.puts, [f"{DEST}/metadata.json"])


if __name__ == "__main__":
    unittest.main()
