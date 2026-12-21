#!/usr/bin/env python3
"""Copy raiden-sim's user docs into the Raiden docs site, or check the copy.

The Simulation section of the docs (``docs/sim/``) is written in the released
raiden-sim (``docs/guide/``) and copied here at a pinned commit, so the site builds
without access to the raiden-sim repository. ``docs/sim/SOURCE`` records the commit
and each file's SHA-256; never edit ``docs/sim/`` by hand.

    # update: copy docs/guide/ of a release raiden-sim checkout at a commit or tag
    python scripts/sync_sim_docs.py --source ../raiden-sim --ref origin/main
    # check: the copy is unchanged since the last sync (CI; needs no raiden-sim)
    python scripts/sync_sim_docs.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

# The released raiden-sim; copy from a checkout of it, never from the internal repo.
REPO = "TRI-ML/raiden-sim"
SOURCE_DIR = "docs/guide"
DEST = Path(__file__).resolve().parents[1] / "docs" / "sim"
MANIFEST = DEST / "SOURCE"


def _git(source: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(source), *args], check=True, capture_output=True
    ).stdout


def _banner(commit: str, rel: str) -> bytes:
    return (
        f"<!-- Copied from {REPO}@{commit[:12]} {SOURCE_DIR}/{rel} by "
        f"scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->\n"
    ).encode()


def _with_banner(page: bytes, banner: bytes) -> bytes:
    """The banner after the page's leading ``# Title`` (MkDocs takes the page
    title from it only when it comes first), else at the top."""
    first, sep, rest = page.partition(b"\n")
    if first.startswith(b"# "):
        return first + sep + banner + rest
    return banner + page


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sync(source: Path, ref: str) -> None:
    commit = _git(source, "rev-parse", f"{ref}^{{commit}}").decode().strip()
    names = (
        _git(source, "ls-tree", "-r", "--name-only", commit, f"{SOURCE_DIR}/")
        .decode()
        .split()
    )
    if not names:
        sys.exit(f"{source}: no {SOURCE_DIR}/ at {commit}")
    files = {}
    for name in names:
        rel = name[len(SOURCE_DIR) + 1 :]
        data = _git(source, "show", f"{commit}:{name}")
        if rel.endswith(".md"):
            data = _with_banner(data, _banner(commit, rel))
        files[rel] = data
    stale = [
        p
        for p in DEST.rglob("*")
        if p.is_file() and p != MANIFEST and str(p.relative_to(DEST)) not in files
    ]
    for path in stale:
        path.unlink()
    for rel, data in files.items():
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    manifest = {
        "repo": REPO,
        "commit": commit,
        "path": SOURCE_DIR,
        "files": {rel: _digest(data) for rel, data in sorted(files.items())},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"docs/sim/: {len(files)} files from {REPO}@{commit[:12]}")
    if stale:
        print(f"removed {len(stale)} stale file(s)")


def check() -> int:
    if not MANIFEST.exists():
        print("docs/sim/SOURCE is missing; run sync_sim_docs.py --source ...")
        return 1
    manifest = json.loads(MANIFEST.read_text())
    expected = manifest["files"]
    actual = {
        str(p.relative_to(DEST)): _digest(p.read_bytes())
        for p in DEST.rglob("*")
        if p.is_file() and p != MANIFEST
    }
    problems = [
        f"edited: {r}" for r in expected if actual.get(r, expected[r]) != expected[r]
    ]
    problems += [f"missing: {r}" for r in expected if r not in actual]
    problems += [f"not from raiden-sim: {r}" for r in actual if r not in expected]
    for line in problems:
        print(f"docs/sim/{line}")
    if problems:
        print("Edit these pages in raiden-sim's docs/guide/ and re-sync.")
        return 1
    print(f"docs/sim/ matches {manifest['repo']}@{manifest['commit'][:12]}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, help="raiden-sim checkout")
    parser.add_argument("--ref", default="HEAD", help="commit or tag (HEAD)")
    parser.add_argument("--check", action="store_true", help="verify the copy")
    args = parser.parse_args()
    if args.check:
        sys.exit(check())
    if args.source is None:
        parser.error("--source is required unless --check")
    sync(args.source.expanduser().resolve(), args.ref)


if __name__ == "__main__":
    main()
