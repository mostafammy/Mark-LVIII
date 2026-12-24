"""Tests for cross-platform OS idle detection helpers."""

from __future__ import annotations

import subprocess
import unittest
from unittest.mock import MagicMock, patch

from core.security import idle


class IdleDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        idle._cg_fn_loaded = False
        idle._cg_fn = None
        idle._xprintidle_checked = False
        idle._xprintidle_path = None

    def test_darwin_idle_seconds(self) -> None:
        fake_lib = MagicMock()
        fake_lib.CGEventSourceSecondsSinceLastEventType.return_value = 42.5
        with (
            patch.object(idle.sys, "platform", "darwin"),
            patch.object(idle.ctypes, "CDLL", return_value=fake_lib),
        ):
            self.assertEqual(idle.system_idle_seconds(), 42.5)
            fake_lib.CGEventSourceSecondsSinceLastEventType.assert_called_once_with(
                0, 0xFFFFFFFF
            )

    def test_darwin_idle_failure_returns_none(self) -> None:
        with (
            patch.object(idle.sys, "platform", "darwin"),
            patch.object(idle.ctypes, "CDLL", side_effect=OSError("missing framework")),
        ):
            self.assertIsNone(idle.system_idle_seconds())

    def test_win32_idle_seconds(self) -> None:
        fake_windll = MagicMock()

        def fake_get_last_input(byref_arg) -> int:
            byref_arg._obj.dwTime = 5000
            return 1

        fake_windll.user32.GetLastInputInfo.side_effect = fake_get_last_input
        fake_windll.kernel32.GetTickCount.return_value = 17500
        with (
            patch.object(idle.sys, "platform", "win32"),
            patch.object(idle.ctypes, "windll", fake_windll, create=True),
        ):
            self.assertEqual(idle.system_idle_seconds(), 12.5)

    def test_linux_idle_seconds_with_xprintidle(self) -> None:
        fake_proc = subprocess.CompletedProcess(
            args=["/usr/bin/xprintidle"], returncode=0, stdout="15300\n", stderr=""
        )
        with (
            patch.object(idle.sys, "platform", "linux"),
            patch.object(idle.shutil, "which", return_value="/usr/bin/xprintidle"),
            patch.object(idle.subprocess, "run", return_value=fake_proc),
        ):
            self.assertEqual(idle.system_idle_seconds(), 15.3)

    def test_linux_idle_seconds_missing_xprintidle_returns_none(self) -> None:
        with (
            patch.object(idle.sys, "platform", "linux"),
            patch.object(idle.shutil, "which", return_value=None),
        ):
            self.assertIsNone(idle.system_idle_seconds())

    def test_unknown_platform_returns_none(self) -> None:
        with patch.object(idle.sys, "platform", "freebsd14"):
            self.assertIsNone(idle.system_idle_seconds())

    def test_combined_idle_seconds_picks_minimum_valid(self) -> None:
        self.assertEqual(
            idle.combined_idle_seconds(os_idle_fn=lambda: 80.0, speech_idle_fn=lambda: 12.0),
            12.0,
        )
        self.assertEqual(
            idle.combined_idle_seconds(os_idle_fn=lambda: 5.0, speech_idle_fn=lambda: 30.0),
            5.0,
        )
        self.assertEqual(
            idle.combined_idle_seconds(os_idle_fn=lambda: None, speech_idle_fn=lambda: 9.0),
            9.0,
        )
        self.assertEqual(
            idle.combined_idle_seconds(os_idle_fn=lambda: 14.0, speech_idle_fn=lambda: -1.0),
            14.0,
        )
        self.assertIsNone(
            idle.combined_idle_seconds(
                os_idle_fn=lambda: float("nan"),
                speech_idle_fn=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            )
        )


if __name__ == "__main__":
    unittest.main()
