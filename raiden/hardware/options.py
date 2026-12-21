"""Split ``--sim`` and ``--sim-*`` options out of an ``rd`` command line."""

from __future__ import annotations

from collections.abc import Sequence

#: Command-line switch -> backend name. ``--sim-<key> [value]`` options are
#: passed to that backend; ``--sim-<key>`` alone means ``"true"``.
SWITCHES = {"--sim": "sim"}


def split_backend_args(
    argv: Sequence[str],
) -> tuple[str | None, dict[str, str], list[str]]:
    """Return ``(backend name or None, backend options, remaining argv)``.

    Options are accepted anywhere on the line, as ``--sim-key value``,
    ``--sim-key=value`` or a bare ``--sim-key`` flag. Keys use underscores.
    """
    selected: str | None = None
    options: dict[str, str] = {}
    rest: list[str] = []
    args = list(argv)
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--":
            rest.extend(args[index - 1 :])
            break
        if arg in SWITCHES:
            if selected not in (None, SWITCHES[arg]):
                raise ValueError(f"Conflicting hardware switches: {arg}")
            selected = SWITCHES[arg]
            continue
        prefix = next((s for s in SWITCHES if arg.startswith(s + "-")), None)
        if prefix is None:
            rest.append(arg)
            continue
        key, sep, value = arg[len(prefix) + 1 :].partition("=")
        if not key:
            raise ValueError(f"Malformed option: {arg}")
        if not sep:
            if index < len(args) and not args[index].startswith("-"):
                value = args[index]
                index += 1
            else:
                value = "true"
        name = SWITCHES[prefix]
        if selected not in (None, name):
            raise ValueError(f"{arg} conflicts with the selected backend")
        options[key.replace("-", "_")] = value
    if options and selected is None:
        raise ValueError(
            "Options " + ", ".join(f"--sim-{k}" for k in options) + " require --sim"
        )
    return selected, options, rest
