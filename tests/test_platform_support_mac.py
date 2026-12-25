from __future__ import annotations

import builtins
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from core import platform_support


class PlatformSupportMacTests(unittest.TestCase):
    def test_darwin_all_permissions_granted_sets_fully_capable_true(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Darwin"),
            patch.object(platform_support, "_mac_permissions", return_value=(True, True)),
        ):
            support = platform_support.detect()

        self.assertEqual(support.os_name, "macOS")
        self.assertTrue(support.can_control_input)
        self.assertTrue(support.can_focus_windows)
        self.assertTrue(support.can_capture_screen)
        self.assertTrue(support.fully_capable)
        self.assertEqual(support.notes, [])

    def test_darwin_missing_accessibility_disables_input_and_adds_deeplink(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Darwin"),
            patch.object(platform_support, "_mac_permissions", return_value=(False, True)),
        ):
            support = platform_support.detect()

        self.assertFalse(support.can_control_input)
        self.assertFalse(support.can_focus_windows)
        self.assertTrue(support.can_capture_screen)
        self.assertFalse(support.fully_capable)
        self.assertEqual(len(support.notes), 1)
        self.assertIn("Privacy_Accessibility", support.notes[0])
        self.assertNotIn("Privacy_ScreenCapture", support.notes[0])

    def test_darwin_missing_screen_recording_disables_capture_and_adds_deeplink(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Darwin"),
            patch.object(platform_support, "_mac_permissions", return_value=(True, False)),
        ):
            support = platform_support.detect()

        self.assertTrue(support.can_control_input)
        self.assertTrue(support.can_focus_windows)
        self.assertFalse(support.can_capture_screen)
        self.assertFalse(support.fully_capable)
        self.assertEqual(len(support.notes), 1)
        self.assertIn("Privacy_ScreenCapture", support.notes[0])
        self.assertNotIn("Privacy_Accessibility", support.notes[0])

    def test_darwin_both_missing_disables_all_and_adds_both_deeplinks(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Darwin"),
            patch.object(platform_support, "_mac_permissions", return_value=(False, False)),
        ):
            support = platform_support.detect()

        self.assertFalse(support.can_control_input)
        self.assertFalse(support.can_focus_windows)
        self.assertFalse(support.can_capture_screen)
        self.assertFalse(support.fully_capable)
        joined = "\n".join(support.notes)
        self.assertIn("Privacy_Accessibility", joined)
        self.assertIn("Privacy_ScreenCapture", joined)

    def test_darwin_probe_failure_falls_back_to_static_warning(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Darwin"),
            patch.object(platform_support, "_mac_permissions", return_value=(None, None)),
        ):
            support = platform_support.detect()

        self.assertTrue(support.can_control_input)
        self.assertTrue(support.can_focus_windows)
        self.assertTrue(support.can_capture_screen)
        self.assertEqual(len(support.notes), 1)
        self.assertIn("System Settings > Privacy & Security", support.notes[0])

    def test_mac_permissions_probes_ctypes_and_quartz(self) -> None:
        fake_lib = MagicMock()
        fake_lib.AXIsProcessTrusted.return_value = 1
        fake_quartz = types.SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: False)

        with (
            patch("ctypes.CDLL", return_value=fake_lib) as mock_cdll,
            patch.dict(sys.modules, {"Quartz": fake_quartz}),
        ):
            ax, sc = platform_support._mac_permissions()

        mock_cdll.assert_called_once_with(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        self.assertIs(ax, True)
        self.assertIs(sc, False)

    def test_mac_permissions_returns_none_when_probes_raise(self) -> None:
        real_import = builtins.__import__

        def fail_quartz(name, *args, **kwargs):
            if name == "Quartz":
                raise ImportError("no Quartz")
            return real_import(name, *args, **kwargs)

        with (
            patch("ctypes.CDLL", side_effect=OSError("no framework")),
            patch.dict(sys.modules),
            patch("builtins.__import__", side_effect=fail_quartz),
        ):
            sys.modules.pop("Quartz", None)
            ax, sc = platform_support._mac_permissions()

        self.assertIsNone(ax)
        self.assertIsNone(sc)

    def test_windows_and_linux_behavior_preserved(self) -> None:
        with (
            patch.object(platform_support.platform, "system", return_value="Windows"),
            patch.object(platform_support, "_mac_permissions") as mock_mac,
        ):
            win = platform_support.detect()
        self.assertEqual(win.os_name, "Windows")
        self.assertTrue(win.fully_capable)
        self.assertEqual(win.notes, [])
        mock_mac.assert_not_called()

        with (
            patch.object(platform_support.platform, "system", return_value="Linux"),
            patch.dict(platform_support.os.environ, {"XDG_SESSION_TYPE": "wayland"}, clear=True),
            patch.object(platform_support, "_mac_permissions") as mock_mac,
        ):
            lin = platform_support.detect()
        self.assertEqual(lin.os_name, "Linux")
        self.assertFalse(lin.fully_capable)
        mock_mac.assert_not_called()


if __name__ == "__main__":
    unittest.main()
