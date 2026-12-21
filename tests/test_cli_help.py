"""``rd --help`` is a request for help, not a usage error."""

import subprocess
import sys
import unittest


def _rd(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "raiden.entry", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


class HelpExitCodeTest(unittest.TestCase):
    def test_help_flags_exit_zero(self):
        for flag in ("--help", "-h", "help"):
            with self.subTest(flag=flag):
                result = _rd(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Usage: rd <command>", result.stdout)

    def test_unknown_command_still_fails(self):
        result = _rd("not-a-command")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Usage: rd <command>", result.stdout)


if __name__ == "__main__":
    unittest.main()
