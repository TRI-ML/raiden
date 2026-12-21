"""Tests that metadata.json stays in sync with the DB so the DB is recoverable
from S3.

Run with the project venv (no pytest/moto needed — plain unittest + an in-memory
fake S3 client)::

    .venv/bin/python -m unittest tests.test_metadata_db_sync -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from raiden.s3_sync import (
    import_new_s3_demonstrations,
    sync_demo_metadata,
)


# ── in-memory fake S3 ────────────────────────────────────────────────────────
class _FakeBody:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3:
    """Minimal in-memory stand-in for a boto3 S3 client.

    Stores objects in a dict keyed by (bucket, key).  Supports the operations
    the sync/discovery code uses: put_object, get_object, and a paginator over
    list_objects_v2.
    """

    def __init__(self):
        self.store: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket, Key, Body):
        self.store[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.store:
            raise KeyError(f"NoSuchKey: {Key}")
        return {"Body": _FakeBody(self.store[(Bucket, Key)])}

    def upload_file(self, filename, bucket, key):
        self.store[(bucket, key)] = Path(filename).read_bytes()

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.store:
            raise KeyError("NoSuchKey")
        return {"ContentLength": len(self.store[(Bucket, Key)])}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        store = self.store

        class _Paginator:
            def paginate(self, Bucket, Prefix=""):
                contents = [
                    {"Key": k, "Size": len(v)}
                    for (b, k), v in store.items()
                    if b == Bucket and k.startswith(Prefix)
                ]
                yield {"Contents": contents}

        return _Paginator()


def _write_meta(path: Path, **fields):
    path.mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text(json.dumps(fields, indent=2))


def _read_meta(path: Path) -> dict:
    return json.loads((path / "metadata.json").read_text())


# ── sync_demo_metadata ───────────────────────────────────────────────────────
class TestSyncDemoMetadata(unittest.TestCase):
    def test_local_only_patch_preserves_other_fields(self):
        d = Path(tempfile.mkdtemp())
        _write_meta(
            d, task_name="t", status="pending", converted=False, teacher_name="sergey"
        )
        demo = {"raw_data_path": str(d), "s3_data_path": None}

        sync_demo_metadata(demo, {"status": "failure"})

        out = _read_meta(d)
        self.assertEqual(out["status"], "failure")
        self.assertEqual(out["teacher_name"], "sergey")  # untouched
        self.assertFalse(out["converted"])

    def test_pushes_to_s3_via_put_object(self):
        d = Path(tempfile.mkdtemp())
        _write_meta(d, status="success", converted=False, x=1)
        s3 = FakeS3()
        demo = {
            "raw_data_path": str(d),
            "s3_data_path": "s3://mybucket/demos/raw/task/station_ts",
        }

        sync_demo_metadata(demo, {"status": "failure"}, client=s3)

        key = ("mybucket", "demos/raw/task/station_ts/metadata.json")
        self.assertIn(key, s3.store)
        body = json.loads(s3.store[key].decode())
        self.assertEqual(body["status"], "failure")
        self.assertEqual(body["x"], 1)  # merged, not clobbered

    def test_same_length_status_still_pushed(self):
        """`success`->`failure` are both 7 bytes; must not be size-skipped."""
        d = Path(tempfile.mkdtemp())
        _write_meta(d, status="success")
        s3 = FakeS3()
        # Seed S3 with the pre-override copy.
        s3.put_object(
            Bucket="b",
            Key="p/rec/metadata.json",
            Body=json.dumps({"status": "success"}).encode(),
        )
        demo = {"raw_data_path": str(d), "s3_data_path": "s3://b/p/rec"}

        sync_demo_metadata(demo, {"status": "failure"}, client=s3)

        body = json.loads(s3.store[("b", "p/rec/metadata.json")].decode())
        self.assertEqual(body["status"], "failure")

    def test_no_s3_path_is_local_only_noop_on_s3(self):
        d = Path(tempfile.mkdtemp())
        _write_meta(d, status="pending")
        s3 = FakeS3()
        demo = {"raw_data_path": str(d), "s3_data_path": None}

        sync_demo_metadata(demo, {"status": "success"}, client=s3)

        self.assertEqual(len(s3.store), 0)
        self.assertEqual(_read_meta(d)["status"], "success")

    def test_errors_are_swallowed(self):
        """A missing local file / broken S3 must not raise (never block a DB write)."""

        class BrokenS3:
            def put_object(self, **kw):
                raise RuntimeError("boom")

            def get_object(self, **kw):
                raise RuntimeError("boom")

        demo = {"raw_data_path": "/nonexistent/xyz", "s3_data_path": "s3://b/k"}
        # Should not raise.
        sync_demo_metadata(demo, {"status": "failure"}, client=BrokenS3())


# ── recorder: metadata status mirrors the verdict, not `complete` ────────────
class TestRecorderMetadataStatus(unittest.TestCase):
    def _make_recorder(self, rec_dir: Path):
        from raiden.recorder import DemonstrationRecorder

        class _StubInterface:
            name = "leader"

        rec = DemonstrationRecorder.__new__(DemonstrationRecorder)
        rec.recording_dir = rec_dir
        rec.task_name = "cube_in_carton"
        rec.task_instruction = "place cube in carton"
        rec.cameras = []
        rec.interface = _StubInterface()
        rec.teacher_name = "sergey"
        rec.camera_config = None
        rec._robot_frames = [{} for _ in range(10)]
        rec._camera_start_times_ns = {}
        rec._tactile_meta = None  # no tactile sensors
        return rec

    def test_failure_verdict_written_even_when_complete(self):
        d = Path(tempfile.mkdtemp())
        rec = self._make_recorder(d)

        # Clean stop (complete=True) but the operator marked it a failure.
        rec._save_metadata(duration=5.0, complete=True, status="failure")

        out = _read_meta(d)
        self.assertEqual(out["status"], "failure")
        self.assertTrue(out["complete"])  # finished cleanly...
        self.assertEqual(out["status"], "failure")  # ...but still a failure

    def test_default_status_pending(self):
        d = Path(tempfile.mkdtemp())
        rec = self._make_recorder(d)
        rec._save_metadata(duration=5.0, complete=True)
        self.assertEqual(_read_meta(d)["status"], "pending")

    def test_the_gripper_is_recorded(self):
        from unittest import mock

        for gripper in ("finray", "linear_4310"):
            d = Path(tempfile.mkdtemp())
            with mock.patch.dict("os.environ", {"RAIDEN_GRIPPER": gripper}):
                self._make_recorder(d)._save_metadata(duration=5.0)
            self.assertEqual(_read_meta(d)["gripper"], gripper)


# ── round trip: record locally, upload, wipe DB, recover from S3 ─────────────
class _MiniDB:
    """A tiny stand-in for RaidenDB covering only what import needs."""

    def __init__(self):
        self.demos = []
        self.tasks = []
        self.teachers = []
        self._id = 0

    def _next(self):
        self._id += 1
        return self._id

    def get_demonstrations(self):
        return list(self.demos)

    def get_task_by_name(self, name):
        return next((t for t in self.tasks if t["name"] == name), None)

    def add_task(self, name, instruction):
        i = self._next()
        self.tasks.append({"id": i, "name": name, "instruction": instruction})
        return i

    def get_teacher_by_name(self, name):
        return next((t for t in self.teachers if t["name"] == name), None)

    def add_teacher(self, name):
        i = self._next()
        self.teachers.append({"id": i, "name": name})
        return i

    def update_demonstration(self, demo_id, **kw):
        for d in self.demos:
            if d["id"] == demo_id:
                d.update(kw)

    def import_s3_demonstration(self, **kw):
        i = self._next()
        self.demos.append({"id": i, "raw_data_path": None, **kw})
        return i


class TestDBRecoveryFromS3(unittest.TestCase):
    def test_status_recovered_from_metadata(self):
        s3 = FakeS3()
        # Two recordings on S3 with different verdicts baked into metadata.json.
        for name, status, conv in [
            ("station_a", "success", True),
            ("station_b", "failure", False),
        ]:
            key = f"demos/raw/cube/{name}/metadata.json"
            s3.put_object(
                Bucket="b",
                Key=key,
                Body=json.dumps(
                    {
                        "task_name": "cube",
                        "task_instruction": "place cube",
                        "timestamp": f"2026-05-27T11:{name}",
                        "teacher_name": "sergey",
                        "status": status,
                        "converted": conv,
                        "control": "leader",
                    }
                ).encode(),
            )

        db = _MiniDB()  # empty DB — simulating full loss
        imported, linked = import_new_s3_demonstrations("b", "demos/raw", db, client=s3)

        self.assertEqual(imported, 2)
        self.assertEqual(linked, 0)
        by_status = {d["status"]: d for d in db.get_demonstrations()}
        self.assertIn("success", by_status)
        self.assertIn("failure", by_status)
        self.assertTrue(by_status["success"]["converted"])
        self.assertFalse(by_status["failure"]["converted"])


if __name__ == "__main__":
    unittest.main()
