"""Smoke tests for the CLI module itself.

WHY THIS EXISTS: a command dataclass field with a default placed BEFORE a
required field (e.g. ckpt_path) is illegal, and importing raiden.cli then fails
with

    TypeError: non-default argument 'ckpt_path' follows default argument

so every `rd` command is broken. These cheap tests import the module and build
every command, so such a break fails in the test suite.
"""

import dataclasses

import pytest


def test_cli_module_imports():
    """Importing the module evaluates every @dataclass -- this alone catches
    field-ordering errors, bad type annotations, and import-time typos."""
    import raiden.cli  # noqa: F401


def test_command_dataclasses_are_constructible():
    """Every *Command dataclass must be instantiable from its required fields
    only. A defaulted field placed before a required one raises at class
    creation, so simply resolving the fields is the assertion."""
    import raiden.cli as cli

    found = 0
    for name in dir(cli):
        obj = getattr(cli, name)
        if not (isinstance(obj, type) and dataclasses.is_dataclass(obj)):
            continue
        if not name.endswith("Command"):
            continue
        found += 1
        fields = dataclasses.fields(obj)
        # a dataclass with a default before a non-default cannot be created at
        # all, so reaching here already proves ordering is legal; assert the
        # invariant explicitly so the intent is obvious to the next reader.
        seen_default = None
        for f in fields:
            has_default = (
                f.default is not dataclasses.MISSING
                or f.default_factory is not dataclasses.MISSING  # type: ignore[misc]
            )
            if has_default:
                seen_default = f.name
            elif seen_default is not None:
                pytest.fail(
                    f"{name}.{f.name} is required but follows defaulted "
                    f"{name}.{seen_default}"
                )
    assert found >= 5, f"expected several *Command dataclasses, found {found}"


def test_convert_command_has_the_flags_the_docs_use():
    """rd convert's public options (docs/guide/conversion.md)."""
    import raiden.cli as cli

    names = {f.name for f in dataclasses.fields(cli.ConvertCommand)}
    required = {
        "out",
        "format",
        "data_dir",
        "task",
        "episodes",
        "cameras",
        "stereo",
        "include_failures",
        "robot_logs",
        "jobs",
    }
    assert names == required, sorted(names ^ required)
    cmd = cli.ConvertCommand(out="x")
    assert cmd.format == "v3" and cmd.stereo and not cmd.include_failures
