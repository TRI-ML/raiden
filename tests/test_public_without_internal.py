"""The public release has no raiden/internal/ (release/EXCLUDE): rd and every public module
must work without it. raiden.internal is hidden by a meta-path finder in a fresh interpreter."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_HIDE = """
import importlib.abc, sys
class _Hide(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "raiden.internal" or name.startswith("raiden.internal."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None
sys.meta_path.insert(0, _Hide())
"""


def _run(code: str, *argv: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "JAX_PLATFORMS": "cpu"}
    return subprocess.run(
        [sys.executable, "-c", _HIDE + code, *argv],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        cwd=str(ROOT),
    )


def test_cli_help_lists_no_internal_commands():
    r = _run("import sys; sys.argv = ['rd']\nfrom raiden.cli import main\nmain()")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "convert " in r.stdout and "visualize" in r.stdout
    for name in (
        "shardify",
        "convert-processed",
        "  infer ",  # the command column; "inference" appears in rd serve's help
        "visualize-processed",
        "convert-release",
        "Internal",
    ):
        assert name not in r.stdout, name
    r = _run(
        "import sys; sys.argv = ['rd', 'shardify']\nfrom raiden.cli import main\nmain()"
    )
    assert r.returncode == 1 and "shardify" not in r.stdout.split("Commands:")[-1]


def test_cli_convert_help_without_internal():
    r = _run(
        "import sys; sys.argv = ['rd', 'convert', '--help']\nfrom raiden.cli import main\nmain()"
    )
    assert r.returncode == 0, r.stderr[-2000:]
    for opt in (
        "--out",
        "--format",
        "--data-dir",
        "--task",
        "--episodes",
        "--cameras",
        "--include-failures",
        "--robot-logs",
        "--jobs",
    ):
        assert opt in r.stdout, opt


def test_public_modules_import_without_internal():
    r = _run(
        """
import importlib, pkgutil, raiden
bad = []
for m in pkgutil.walk_packages(raiden.__path__, "raiden."):
    if m.name.startswith("raiden.internal") or ".tests" in m.name:
        continue
    try:
        importlib.import_module(m.name)
    except ModuleNotFoundError as e:
        if (e.name or "").startswith("raiden.internal"):
            bad.append(f"{m.name}: {e}")
    except Exception:
        pass  # optional hardware / GPU dependencies are not what this test is about
print("BAD", bad)
assert not bad, bad
"""
    )
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])


def test_public_imports():
    # nothing public imports raiden.internal (raiden/cli.py: only inside its try / except)
    import re

    imp = re.compile(r"^\s*(from|import)\s+raiden\.internal", re.M)
    hits = []
    for p in list((ROOT / "raiden").rglob("*.py")) + list(
        (ROOT / "tests").rglob("*.py")
    ):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("raiden/internal/", "tests/internal/")):
            continue
        if imp.search(p.read_text()) and rel != "raiden/cli.py":
            hits.append(rel)
    assert not hits, hits
    cli = (ROOT / "raiden/cli.py").read_text()
    assert len(imp.findall(cli)) == 1
