"""The metadata database follows the configuration directory a hardware backend sets."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _db_dir(env: dict) -> str:
    code = "from raiden.db import database; print(database._default_db_dir())"
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def test_database_follows_raiden_config_dir():
    with tempfile.TemporaryDirectory() as directory:
        env = {**os.environ, "RAIDEN_CONFIG_DIR": directory}
        assert _db_dir(env) == str(Path(directory) / "db")


def test_database_defaults_to_the_user_config_dir():
    with tempfile.TemporaryDirectory() as home:
        env = {**os.environ, "HOME": home}
        env.pop("RAIDEN_CONFIG_DIR", None)
        assert _db_dir(env) == str(Path(home) / ".config" / "raiden" / "db")


def test_a_new_database_is_created_without_a_repair_notice(capsys):
    from raiden.db.database import RaidenDB

    with tempfile.TemporaryDirectory() as directory:
        db = RaidenDB(Path(directory) / "db")
        assert db.get_teachers() == []
    assert "Reinitialized" not in capsys.readouterr().out


def test_a_corrupt_collection_is_backed_up_and_reinitialized(capsys):
    from raiden.db.database import RaidenDB

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "db"
        RaidenDB(root)
        (root / "tasks.json").write_text("{not json")
        RaidenDB(root)
        assert list(root.glob("tasks.bak*.json"))
    assert "Reinitialized tasks.json" in capsys.readouterr().out
