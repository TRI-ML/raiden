"""``rd`` entry point: select the hardware backend, then run the CLI.

``--sim`` (anywhere on the line) selects the simulator from the separately
installed ``raiden-sim`` package; ``--sim-<option> [value]`` configures it.
The backend is activated before any station module is imported, so its
configuration directory, calibration and recording database apply to every
command exactly as a physical station's would.
"""

import sys

_HELP = {None, "-h", "--help", "help"}


def main() -> None:
    from raiden.hardware.options import split_backend_args

    try:
        name, options, argv = split_backend_args(sys.argv[1:])
    except ValueError as error:
        sys.exit(f"rd: {error}")
    if name is not None:
        from raiden.hardware import BackendUnavailable, activate, load_backend

        command = argv[0] if argv else None
        try:
            backend = load_backend(name, options)
        except BackendUnavailable as error:
            sys.exit(f"rd: {error}")
        supported = backend.supported_commands
        if supported is not None and command not in supported | _HELP:
            backend.close()
            sys.exit(
                f"rd {command} is not available with --{name}. "
                f"Supported: {', '.join(sorted(supported))}"
            )
        try:
            activate(backend)
        except RuntimeError as error:
            # The backend is built (a simulator's threads are running) but not
            # registered for closing at exit yet.
            backend.close()
            sys.exit(f"rd: {error}")
    sys.argv = [sys.argv[0], *argv]
    from raiden.cli import main as cli_main

    cli_main()


if __name__ == "__main__":
    main()
