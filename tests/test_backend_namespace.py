"""``raiden.hardware.activate()`` refuses a backend whose data namespace ``raiden._config`` missed.

``raiden._config`` computes its S3 stages from ``RAIDEN_DATA_NAMESPACE`` once, at import. A
backend with a namespace (raiden-sim: ``sim``) activated after something imported it would
upload its recordings under the physical stations' ``raw/``, so activation fails instead.
Each case runs in a fresh interpreter, since the point is what was imported first.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PRELUDE = """
import json, os, sys
from pathlib import Path
from raiden.hardware import HardwareBackend, activate, registry

class Fake(HardwareBackend):
    name = "fake"
    def __init__(self, config_dir=None, namespace="fake"):
        self._config_dir, self.data_namespace = config_dir, namespace
    def config_dir(self):
        return self._config_dir

def activation_error(backend):
    try:
        activate(backend)
    except RuntimeError as error:
        return str(error)

def stages():
    from raiden import _config
    return [_config.S3_RAW_STAGE, _config.S3_PROCESSED_STAGE, _config.S3_SHARDS_STAGE]
"""


def _python(code: str, home: Path, **env) -> subprocess.CompletedProcess:
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("RAIDEN_CONFIG_DIR", "RAIDEN_DATA_NAMESPACE")
    }
    return subprocess.run(
        [sys.executable, "-c", _PRELUDE + code],
        cwd=ROOT,
        env={**clean, "HOME": str(home), **env},
        capture_output=True,
        text=True,
    )


def _run(code: str, home: Path, **env):
    """Run ``code`` and return the JSON it prints on its last line."""
    done = _python(code, home, **env)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_config_imported_first_is_refused_and_nothing_changes(tmp_path):
    result = _run(
        """
import raiden._config
error = activation_error(Fake())
print(json.dumps({"error": error, "active": registry._active is not None,
                  "env": os.environ.get("RAIDEN_DATA_NAMESPACE"), "stages": stages()}))
""",
        tmp_path,
    )
    assert "before importing raiden modules" in result.pop("error")
    assert result == {
        "active": False,
        "env": None,
        "stages": ["raw", "processed", "shards"],
    }


def test_config_dir_exported_but_namespace_missed_is_refused(tmp_path):
    # raiden-sim before raiden-sim#59: SimBackend() exported its config dir, then
    # imported raiden.db, which loaded raiden._config without the sim namespace.
    config_dir = tmp_path / "sim"
    result = _run(
        f"""
import raiden._config
print(json.dumps({{"error": activation_error(Fake(Path({str(config_dir)!r})))}}))
""",
        tmp_path,
        RAIDEN_CONFIG_DIR=str(config_dir),
    )
    assert "S3 raw stage 'raw'" in result["error"]
    assert "'fake/raw'" in result["error"]
    assert "RAIDEN_DATA_NAMESPACE=fake" in result["error"]


def test_default_database_before_activation_is_refused(tmp_path):
    # get_db() opens the configuration tree's db/, which loads raiden._config.
    result = _run(
        """
from raiden.db import get_db
get_db()
print(json.dumps({"error": activation_error(Fake())}))
""",
        tmp_path,
    )
    assert "'fake/raw'" in result["error"]


def test_activated_first_stages_under_the_namespace(tmp_path):
    result = _run(
        """
assert activation_error(Fake()) is None
print(json.dumps(stages()))
""",
        tmp_path,
    )
    assert result == ["fake/raw", "fake/processed", "fake/shards"]


@pytest.mark.parametrize("namespace", ["fake", "fake/", "/fake"])
def test_namespace_exported_before_the_import_is_accepted(tmp_path, namespace):
    # What raiden-sim's SimBackend does since raiden-sim#59.
    result = _run(
        f"""
import raiden._config
print(json.dumps({{"error": activation_error(Fake(namespace={namespace!r})),
                   "stages": stages()}}))
""",
        tmp_path,
        RAIDEN_DATA_NAMESPACE="fake",
    )
    assert result == {
        "error": None,
        "stages": ["fake/raw", "fake/processed", "fake/shards"],
    }


def test_database_at_its_own_dir_leaves_config_unloaded(tmp_path):
    # A backend may open its own database while it is built, before activate().
    result = _run(
        f"""
from raiden.db.database import RaidenDB
RaidenDB(Path({str(tmp_path / "sim" / "db")!r}))
loaded = "raiden._config" in sys.modules
print(json.dumps({{"loaded": loaded, "error": activation_error(Fake()),
                   "stages": stages()}}))
""",
        tmp_path,
    )
    assert result == {
        "loaded": False,
        "error": None,
        "stages": ["fake/raw", "fake/processed", "fake/shards"],
    }


def test_backends_without_a_namespace_are_unaffected(tmp_path):
    result = _run(
        """
import raiden._config
from raiden.hardware import StationBackend
print(json.dumps([activation_error(StationBackend()), stages()]))
""",
        tmp_path,
    )
    assert result == [None, ["raw", "processed", "shards"]]


def test_rd_exits_with_the_reason_and_closes_the_backend(tmp_path):
    done = _python(
        """
import raiden._config
import raiden.hardware
class Built(Fake):
    def close(self):
        print("closed")
raiden.hardware.load_backend = lambda name, options: Built()
sys.argv = ["rd", "--sim", "record"]
from raiden.entry import main
main()
""",
        tmp_path,
    )
    assert done.returncode == 1
    assert done.stdout.strip() == "closed"
    assert done.stderr.startswith("rd: Activate the hardware backend")
