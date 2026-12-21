# Contributing to Raiden

Thanks for helping. Raiden drives real robot arms, so changes are reviewed with
safety and data compatibility in mind. Coding agents: also read `AGENTS.md`.

## Set up

Follow the [installation guide](docs/guide/installation/index.md) for system
requirements (Linux x86_64, Git LFS, uv), then:

```bash
git clone --recurse-submodules https://github.com/TRI-ML/raiden.git
cd raiden
uv sync                      # locked dependencies + pytest, ruff, pyright
uv tool run pre-commit install   # optional: ruff on every commit
```

## Before you open a pull request

```bash
uv run pytest                                        # must pass; no hardware or GPU needed
uv run ruff format . && uv run ruff check .          # CI runs both with ruff 0.15.0
uv run pyright                                       # basic mode: don't add new errors
uv run --extra docs mkdocs build --strict            # if you changed docs/
```

CI runs the tests, ruff and the docs build on every pull request. Pyright
runs as a report and does not block a merge yet. The plan is to make it required once the
existing findings are fixed.

## Guidelines

- **Small, focused PRs.** One behaviour change per PR, with a test for it.
- **Tests use fakes.** Never require arms, cameras, a SpaceMouse, a headset or a
  GPU in tests; see `tests/test_vr.py` for the pattern.
- **Hardware goes through the backend.** Station code asks the active
  `HardwareBackend` for arms and cameras (`raiden/hardware/`), so the simulator
  keeps working.
- **Dataset format is an API.** A change to what `rd convert`
  writes needs a `CHANGELOG.md` entry and a note in the docs.
- **Dependencies:** edit `pyproject.toml`, run `uv lock`, commit both files.
- **Docs:** user docs live in `docs/guide/`. `docs/sim/` is copied from
  raiden-sim by `scripts/sync_sim_docs.py`, so don't edit it here.
- **Tested on a station?** Say so in the PR, with what you ran. If you could only
  test with `--sim` or unit tests, say that instead.

## Reporting bugs

Open a GitHub issue with the `rd` command you ran, its full output, your OS, and
your cameras and arms (or `--sim`).

## License

By contributing, you agree that your contribution is licensed under the
repository's [LICENSE](LICENSE).
