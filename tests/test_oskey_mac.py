from __future__ import annotations

import base64
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import oskey


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["/usr/bin/security"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class OskeyMacTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._base = Path(self._tmp.name)
        oskey.forget_cached()

    def tearDown(self) -> None:
        oskey.forget_cached()
        self._tmp.cleanup()

    def test_existing_settings_key_file_takes_precedence_over_keychain(self) -> None:
        app_id = oskey._ids()[0]
        key_path = self._base / app_id / "settings.key"
        key_path.parent.mkdir(parents=True, mode=0o700)
        expected = b"\xab" * 32
        key_path.write_text(expected.hex(), encoding="ascii")
        os.chmod(key_path, 0o600)

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run") as mock_run,
        ):
            got = oskey.key()

        self.assertEqual(got, expected)
        self.assertEqual(oskey.source, "file")
        mock_run.assert_not_called()

    def test_darwin_reads_existing_keychain_entry(self) -> None:
        expected = os.urandom(32)
        b64 = base64.b64encode(expected).decode("ascii")
        app_id = oskey._ids()[0]

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", return_value=_completed(0, stdout=f"{b64}\n")) as mock_run,
        ):
            got = oskey.key()

        self.assertEqual(got, expected)
        self.assertEqual(len(got), 32)
        self.assertEqual(oskey.source, "keychain")
        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        self.assertEqual(
            cmd,
            ["/usr/bin/security", "find-generic-password", "-s", app_id, "-a", "settings-key", "-w"],
        )
        self.assertFalse(mock_run.call_args.kwargs.get("shell", False))
        self.assertFalse((self._base / app_id / "settings.key").exists())

    def test_darwin_creates_keychain_entry_when_missing(self) -> None:
        app_id = oskey._ids()[0]
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            self.assertFalse(kwargs.get("shell", False))
            calls.append(list(cmd))
            if cmd[1] == "find-generic-password":
                return _completed(44, stderr="security: SecKeychainSearchCopyNext: The specified item could not be found in the keychain.")
            if cmd[1] == "add-generic-password":
                return _completed(0)
            raise AssertionError(f"Unexpected security subcommand: {cmd}")

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", side_effect=fake_run),
        ):
            got = oskey.key()

        self.assertIsNotNone(got)
        self.assertEqual(len(got), 32)
        self.assertEqual(oskey.source, "keychain")
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[0],
            ["/usr/bin/security", "find-generic-password", "-s", app_id, "-a", "settings-key", "-w"],
        )
        add_cmd = calls[1]
        self.assertEqual(add_cmd[:2], ["/usr/bin/security", "add-generic-password"])
        self.assertEqual(add_cmd[add_cmd.index("-s") + 1], app_id)
        self.assertEqual(add_cmd[add_cmd.index("-a") + 1], "settings-key")
        stored_b64 = add_cmd[add_cmd.index("-w") + 1]
        self.assertEqual(base64.b64decode(stored_b64, validate=True), got)
        self.assertFalse((self._base / app_id / "settings.key").exists())

    def test_darwin_falls_back_to_file_if_keychain_unavailable(self) -> None:
        app_id = oskey._ids()[0]

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", return_value=_completed(36, stderr="User interaction is not allowed.")) as mock_run,
        ):
            got = oskey.key()

        mock_run.assert_called_once()
        self.assertIsNotNone(got)
        self.assertEqual(len(got), 32)
        self.assertEqual(oskey.source, "file")
        key_path = self._base / app_id / "settings.key"
        self.assertTrue(key_path.exists())
        self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
        self.assertEqual(bytes.fromhex(key_path.read_text(encoding="ascii").strip()), got)

    def test_non_darwin_preserves_secret_service_path(self) -> None:
        expected = b"\xcd" * 32

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "linux"),
            patch.object(oskey, "_from_service", return_value=expected) as mock_service,
            patch("subprocess.run") as mock_run,
        ):
            got = oskey.key()

        self.assertEqual(got, expected)
        self.assertEqual(oskey.source, "secret-service")
        mock_service.assert_called_once()
        mock_run.assert_not_called()

    def test_darwin_falls_back_to_file_on_subprocess_timeout(self) -> None:
        app_id = oskey._ids()[0]

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="/usr/bin/security", timeout=15)),
        ):
            got = oskey.key()

        self.assertIsNotNone(got)
        self.assertEqual(len(got), 32)
        self.assertEqual(oskey.source, "file")
        self.assertTrue((self._base / app_id / "settings.key").exists())

    def test_run_security_timeout_does_not_chain_secret_cause(self) -> None:
        app_id = oskey._ids()[0]
        secret_b64 = base64.b64encode(b"\x42" * 32).decode("ascii")
        timeout_exc = subprocess.TimeoutExpired(
            cmd=["/usr/bin/security", "add-generic-password", "-s", app_id, "-a", "settings-key", "-w", secret_b64],
            timeout=15,
        )

        with patch("subprocess.run", side_effect=timeout_exc):
            with self.assertRaises(oskey._NoService) as ctx:
                oskey._run_security(
                    "add-generic-password", "-s", app_id, "-a", "settings-key", "-w", secret_b64
                )

        self.assertIsNone(ctx.exception.__cause__)
        self.assertTrue(ctx.exception.__suppress_context__)
        self.assertNotIn(secret_b64, str(ctx.exception))

    def test_darwin_corrupt_non_utf8_keychain_output_falls_back_to_file(self) -> None:
        app_id = oskey._ids()[0]
        calls: list[dict] = []

        def fake_run(cmd, **kwargs):
            calls.append({"cmd": list(cmd), "errors": kwargs.get("errors")})
            if cmd[1] == "find-generic-password":
                return _completed(0, stdout="\ufffd\ufffdcorrupt\n")
            if cmd[1] == "add-generic-password":
                return _completed(45, stderr="The specified item already exists in the keychain.")
            raise AssertionError(f"Unexpected security subcommand: {cmd}")

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", side_effect=fake_run),
        ):
            got = oskey.key()

        self.assertTrue(calls)
        self.assertTrue(all(call["errors"] == "replace" for call in calls))
        self.assertIsNotNone(got)
        self.assertEqual(len(got), 32)
        self.assertEqual(oskey.source, "file")
        key_path = self._base / app_id / "settings.key"
        self.assertTrue(key_path.exists())
        self.assertEqual(bytes.fromhex(key_path.read_text(encoding="ascii").strip()), got)

    def test_darwin_handles_duplicate_race_on_add(self) -> None:
        expected = os.urandom(32)
        b64 = base64.b64encode(expected).decode("ascii")
        responses = [
            _completed(44),
            _completed(45),
            _completed(0, stdout=f"{b64}\n"),
        ]

        with (
            patch.object(oskey, "_config_base", return_value=self._base),
            patch.object(oskey.sys, "platform", "darwin"),
            patch("subprocess.run", side_effect=responses) as mock_run,
        ):
            got = oskey.key()

        self.assertEqual(got, expected)
        self.assertEqual(oskey.source, "keychain")
        self.assertEqual(mock_run.call_count, 3)


if __name__ == "__main__":
    unittest.main()
