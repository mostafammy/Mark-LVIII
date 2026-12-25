"""Unit tests for Apple Reminders integration and launchd bugfix in actions/reminder.py."""

from __future__ import annotations

import os
import plistlib
import runpy
import signal
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from actions import reminder as reminder_mod


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class ReminderMacTests(unittest.TestCase):
    def _future_dt(self) -> datetime:
        return (datetime.now() + timedelta(days=2)).replace(
            hour=14, minute=30, second=0, microsecond=0
        )

    def test_mac_reminder_creates_apple_reminder_via_jxa_argv(self) -> None:
        target_dt = self._future_dt()
        raw_message = 'Call "Mom" & buy \'milk\'\nnow'
        player = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            with (
                patch.object(reminder_mod.Path, "home", return_value=fake_home),
                patch("actions.reminder._get_os", return_value="mac"),
                patch("actions.reminder._mirror_to_cloud", return_value=""),
                patch("actions.reminder._add_spoken_routine", return_value=""),
                patch(
                    "actions.reminder.subprocess.run",
                    return_value=_proc(0, "x-apple-reminder://123\n"),
                ) as mock_run,
            ):
                result = reminder_mod.reminder(
                    {
                        "date": target_dt.strftime("%Y-%m-%d"),
                        "time": target_dt.strftime("%H:%M"),
                        "message": raw_message,
                    },
                    player=player,
                )

            self.assertIn("Apple Reminders", result)
            self.assertIn("sync", result.lower())
            self.assertEqual(mock_run.call_count, 1)

            cmd = mock_run.call_args[0][0]
            kwargs = mock_run.call_args[1]
            self.assertFalse(kwargs.get("shell", False))
            self.assertEqual(cmd[:3], ["osascript", "-l", "JavaScript"])
            self.assertEqual(cmd[3], "-e")
            script_src = cmd[4]
            self.assertEqual(cmd[5], "--")
            self.assertEqual(cmd[6], raw_message)
            self.assertEqual(cmd[7], target_dt.isoformat())

            # Ensure untrusted values are passed via argv, never interpolated into script source.
            self.assertIn("function run(argv)", script_src)
            self.assertIn('Application("Reminders")', script_src)
            self.assertIn('try {\n        return item.id() || "ok";\n    } catch (e) {\n        return "ok";\n    }', script_src)
            self.assertNotIn("Call", script_src)
            self.assertNotIn(target_dt.isoformat(), script_src)

            # Should not leave any LaunchAgent plist or notify script behind.
            self.assertFalse((fake_home / "Library" / "LaunchAgents").exists())
            self.assertFalse((fake_home / ".jarvis" / "reminders").exists())
            player.write_log.assert_called_once()

    def test_mac_reminder_falls_back_to_launchd_when_reminders_denied(self) -> None:
        target_dt = self._future_dt()
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if cmd[0] == "osascript":
                return _proc(
                    1,
                    stderr="execution error: Not authorized to send Apple events to Reminders. (-1743)",
                )
            if cmd[0] == "launchctl":
                return _proc(0)
            raise AssertionError(f"Unexpected command: {cmd}")

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            with (
                patch.object(reminder_mod.Path, "home", return_value=fake_home),
                patch("actions.reminder._get_os", return_value="mac"),
                patch("actions.reminder._mirror_to_cloud", return_value=""),
                patch("actions.reminder._add_spoken_routine", return_value=""),
                patch("actions.reminder.subprocess.run", side_effect=fake_run),
            ):
                result = reminder_mod.reminder(
                    {
                        "date": target_dt.strftime("%Y-%m-%d"),
                        "time": target_dt.strftime("%H:%M"),
                        "message": "Take medication",
                    }
                )

            self.assertIn("Reminder set for", result)
            self.assertNotIn("Apple Reminders", result)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][0], "osascript")
            self.assertEqual(calls[1][0], "launchctl")
            self.assertEqual(calls[1][1], "load")

            plists = list((fake_home / "Library" / "LaunchAgents").glob("*.plist"))
            self.assertEqual(len(plists), 1)

    def test_schedule_mac_plist_has_no_year_key_and_unloads_self(self) -> None:
        target_dt = self._future_dt()
        task_name = f"JARVISReminder_{target_dt.strftime('%Y%m%d_%H%M%S')}"
        message = 'Check "build" & deploy'

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            with (
                patch.object(reminder_mod.Path, "home", return_value=fake_home),
                patch("actions.reminder.subprocess.run", return_value=_proc(0)) as mock_load,
            ):
                script_path = reminder_mod._write_notify_script(task_name, message, "mac")
                label = reminder_mod._schedule_mac(target_dt, task_name, script_path)

            self.assertEqual(label, f"com.jarvis.reminder.{task_name}")
            mock_load.assert_called_once()
            plist_path = fake_home / "Library" / "LaunchAgents" / f"{label}.plist"
            self.assertTrue(plist_path.exists())

            plist_text = plist_path.read_text(encoding="utf-8")
            self.assertNotIn("<key>Year</key>", plist_text)
            plist_data = plistlib.loads(plist_text.encode("utf-8"))
            cal = plist_data["StartCalendarInterval"]
            self.assertNotIn("Year", cal)
            self.assertEqual(cal["Month"], target_dt.month)
            self.assertEqual(cal["Day"], target_dt.day)
            self.assertEqual(cal["Hour"], target_dt.hour)
            self.assertEqual(cal["Minute"], target_dt.minute)
            self.assertEqual(plist_data["ProgramArguments"], [sys.executable, str(script_path)])

            # Execute the generated notify script with mocked subprocess & disabled plyer.
            exec_calls: list[tuple[list[str], dict, bool]] = []
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            self.addCleanup(signal.signal, signal.SIGTERM, prev_sigterm)

            def fake_script_run(cmd, **kwargs):
                exec_calls.append((list(cmd), dict(kwargs), plist_path.exists()))
                if cmd and cmd[0] == "launchctl":
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 5))
                return _proc(0)

            with (
                patch.dict(sys.modules, {"plyer": None}),
                patch("subprocess.run", side_effect=fake_script_run),
            ):
                runpy.run_path(str(script_path), run_name="__main__")

            # Should notify via osascript JXA argv, unlink plist first, then bootout with timeout.
            osascript_calls = [c for c in exec_calls if c[0] and c[0][0] == "osascript"]
            self.assertEqual(len(osascript_calls), 1)
            self.assertIn("--", osascript_calls[0][0])
            self.assertIn(message, osascript_calls[0][0][osascript_calls[0][0].index("--") + 1 :])

            bootout_calls = [
                c for c in exec_calls if c[0] and c[0][0] == "launchctl" and c[0][1] == "bootout"
            ]
            self.assertEqual(len(bootout_calls), 1)
            bootout_cmd, bootout_kwargs, plist_existed_before_bootout = bootout_calls[0]
            self.assertEqual(bootout_cmd, ["launchctl", "bootout", f"gui/{os.getuid()}/{label}"])
            self.assertEqual(bootout_kwargs.get("timeout"), 5)
            self.assertFalse(plist_existed_before_bootout)
            self.assertFalse(plist_path.exists())
            self.assertFalse(script_path.exists())

    def test_schedule_apple_reminders_handles_timeout_and_oserror(self) -> None:
        target_dt = self._future_dt()
        with patch(
            "actions.reminder.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="osascript", timeout=10),
        ):
            self.assertFalse(reminder_mod._schedule_apple_reminders(target_dt, "Test"))

        with patch("actions.reminder.subprocess.run", side_effect=OSError("no osascript")):
            self.assertFalse(reminder_mod._schedule_apple_reminders(target_dt, "Test"))

    def test_non_mac_platforms_skip_apple_reminders(self) -> None:
        target_dt = self._future_dt()
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            with (
                patch.object(reminder_mod.Path, "home", return_value=fake_home),
                patch("actions.reminder._get_os", return_value="linux"),
                patch("actions.reminder._mirror_to_cloud", return_value=""),
                patch("actions.reminder._add_spoken_routine", return_value=""),
                patch("actions.reminder._schedule_apple_reminders") as mock_apple,
                patch("actions.reminder._schedule_linux", return_value="task-1") as mock_linux,
            ):
                result = reminder_mod.reminder(
                    {
                        "date": target_dt.strftime("%Y-%m-%d"),
                        "time": target_dt.strftime("%H:%M"),
                        "message": "Ping server",
                    }
                )
            mock_apple.assert_not_called()
            mock_linux.assert_called_once()
            self.assertIn("Reminder set for", result)


if __name__ == "__main__":
    unittest.main()
