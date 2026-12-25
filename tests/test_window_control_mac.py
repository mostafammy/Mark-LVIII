from __future__ import annotations

import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from actions import window_control as wc


def _make_ns_rect(x: float, y: float, w: float, h: float):
    return types.SimpleNamespace(
        origin=types.SimpleNamespace(x=x, y=y),
        size=types.SimpleNamespace(width=w, height=h),
    )


def _make_ns_screen(frame: tuple[float, float, float, float],
                    visible: tuple[float, float, float, float]):
    f_rect = _make_ns_rect(*frame)
    v_rect = _make_ns_rect(*visible)
    return types.SimpleNamespace(
        frame=lambda: f_rect,
        visibleFrame=lambda: v_rect,
    )


def _make_fake_appkit(screens: list):
    return types.SimpleNamespace(
        NSScreen=types.SimpleNamespace(screens=lambda: screens),
    )


def _cp(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(
        args=["osascript"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _parse_set_rect_args(cmd: list[str]) -> tuple[str, int, int, int, int]:
    sep = cmd.index("--")
    args = cmd[sep + 1:]
    return args[0], int(args[1]), int(args[2]), int(args[3]), int(args[4])


class WindowControlMacTests(unittest.TestCase):
    def setUp(self) -> None:
        # Primary: 1440x900 with 30px menu bar (top) and 65px Dock (bottom).
        # AX visibleFrame -> (0, 30, 1440, 835)
        self.primary = _make_ns_screen(
            frame=(0.0, 0.0, 1440.0, 900.0),
            visible=(0.0, 65.0, 1440.0, 805.0),
        )
        # Secondary to the right: 1920x1080 bottom-aligned in Cocoa, 25px menu bar.
        # Cocoa top of visibleFrame = 1055; AX top = 900 - 1055 = -155, bottom = 900.
        # AX visibleFrame -> (1440, -155, 3360, 900)
        self.secondary = _make_ns_screen(
            frame=(1440.0, 0.0, 1920.0, 1080.0),
            visible=(1440.0, 0.0, 1920.0, 1055.0),
        )
        # Display to the left: 1280x800 top-aligned with primary, 25px menu bar, 50px Dock.
        # Cocoa top of frame = 900 -> origin.y = 100; visible y=150, h=725 -> top=875 -> AX top = 25, bottom = 750.
        # AX visibleFrame -> (-1280, 25, 0, 750)
        self.left_screen = _make_ns_screen(
            frame=(-1280.0, 100.0, 1280.0, 800.0),
            visible=(-1280.0, 150.0, 1280.0, 725.0),
        )

    def test_mac_visible_frames_converts_cocoa_bottom_left_to_top_left(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary, self.secondary, self.left_screen])
        with patch.dict(sys.modules, {"AppKit": fake_appkit}):
            frames = wc._mac_visible_frames()

        self.assertEqual(
            frames,
            [
                (-1280, 25, 0, 750),
                (0, 30, 1440, 835),
                (1440, -155, 3360, 900),
            ],
        )

    def test_mac_visible_frames_returns_empty_when_appkit_missing(self) -> None:
        with patch.dict(sys.modules, {"AppKit": None}):
            self.assertEqual(wc._mac_visible_frames(), [])

    def test_mac_snap_left_and_right_use_active_screen_visible_frame(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary, self.secondary])
        calls: list[list[str]] = []
        # Current window sits on the secondary display (center at 2100, 300).
        cur_rect = "1600,-100,1000,800"

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout=cur_rect)
            _app, x, y, w, h = _parse_set_rect_args(cmd)
            return _cp(stdout=f"{x},{y},{w},{h}")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            left_res = wc.window_control({"action": "snap_left", "app": "Safari"})
            right_res = wc.window_control({"action": "snap_right", "app": "Safari"})
            max_res = wc.window_control({"action": "maximize", "app": "Safari"})

        self.assertIn("status=done", left_res)
        self.assertIn("status=done", right_res)
        self.assertIn("status=done", max_res)

        set_calls = [c for c in calls if len(c[c.index("--") + 1:]) == 5]
        self.assertEqual(len(set_calls), 3)
        self.assertEqual(_parse_set_rect_args(set_calls[0]), ("Safari", 1440, -155, 960, 1055))
        self.assertEqual(_parse_set_rect_args(set_calls[1]), ("Safari", 2400, -155, 960, 1055))
        self.assertEqual(_parse_set_rect_args(set_calls[2]), ("Safari", 1440, -155, 1920, 1055))

        for cmd in calls:
            self.assertIn("on run argv", cmd[2])
            self.assertNotIn("Safari", cmd[2])

    def test_mac_move_to_monitor_moves_window_to_target_screen(self) -> None:
        # Secondary is larger (1920x1055) than primary (1440x805).
        # Window starts on secondary with size 1800x1000, larger than primary.
        # Moving "next" wraps from monitor 2 (index 1) to primary (index 0):
        # origin -> (0, 30), size clamped -> (1440, 805).
        fake_appkit = _make_fake_appkit([self.primary, self.secondary])
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="1500,-100,1800,1000")
            _app, x, y, w, h = _parse_set_rect_args(cmd)
            return _cp(stdout=f"{x},{y},{w},{h}")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            res = wc.window_control({"action": "move_to_monitor", "app": "Safari", "monitor": "next"})

        self.assertIn("status=done", res)
        self.assertIn('now="on monitor 1"', res)
        set_calls = [c for c in calls if len(c[c.index("--") + 1:]) == 5]
        self.assertEqual(len(set_calls), 1)
        self.assertEqual(_parse_set_rect_args(set_calls[0]), ("Safari", 0, 30, 1440, 805))

    def test_mac_move_to_monitor_previous_and_index_and_errors(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary, self.secondary])

        def fake_run(cmd, **_kw):
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="100,100,800,600")
            _app, x, y, w, h = _parse_set_rect_args(cmd)
            return _cp(stdout=f"{x},{y},{w},{h}")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            prev_res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": "previous"})
            idx_res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": "2"})
            same_res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": "1"})
            bad_res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": "9"})

        self.assertIn("status=done", prev_res)
        self.assertIn('now="on monitor 2"', prev_res)
        self.assertIn("status=done", idx_res)
        self.assertIn('now="on monitor 2"', idx_res)
        self.assertIn("status=done", same_res)
        self.assertIn("already on monitor 1", same_res)
        self.assertIn("status=failed", bad_res)

        single_appkit = _make_fake_appkit([self.primary])
        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": single_appkit}),
        ):
            single_res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": "next"})
        self.assertIn("status=failed", single_res)
        self.assertIn("only one monitor", single_res)

    def test_mac_move_to_monitor_zero_integer_returns_failed(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary, self.secondary])
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="100,100,800,600")
            raise AssertionError("set rect must not be called for invalid monitor=0")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            res = wc.window_control({"action": "move_to_monitor", "app": "Notes", "monitor": 0})

        self.assertIn("status=failed", res)
        self.assertIn("no monitor '0'", res)
        self.assertEqual(len(calls), 1)

    def test_mac_empty_app_resolves_frontmost_non_jarvis_app(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary])
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="100,100,900,600")
            _app, x, y, w, h = _parse_set_rect_args(cmd)
            return _cp(stdout=f"{x},{y},{w},{h}")

        fake_windows = [
            (999, "Python", "JARVIS"),
            (1234, "Visual Studio Code", "window_control.py"),
        ]

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch("core.appidentity.own_pids", return_value={999}),
            patch("core.screenview.front_windows", return_value=fake_windows),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            res = wc.window_control({"action": "snap_left", "app": ""})

        self.assertIn("status=done", res)
        self.assertIn('app="Visual Studio Code"', res)
        self.assertNotIn("say which application", res)
        set_calls = [c for c in calls if len(c[c.index("--") + 1:]) == 5]
        self.assertEqual(len(set_calls), 1)
        self.assertEqual(_parse_set_rect_args(set_calls[0]), ("Visual Studio Code", 0, 30, 720, 805))

    def test_mac_app_name_with_quotes_passed_via_argv_without_interpolation(self) -> None:
        evil_app = 'Safari" & (do shell script "id") & "'
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return _cp(stdout="true")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.object(wc.subprocess, "run", side_effect=fake_run),
        ):
            res = wc.window_control({"action": "minimize", "app": evil_app})

        self.assertIn("status=done", res)
        self.assertEqual(len(calls), 1)
        cmd = calls[0]
        self.assertEqual(cmd[:2], ["osascript", "-e"])
        self.assertIn("on run argv", cmd[2])
        self.assertNotIn(evil_app, cmd[2])
        self.assertNotIn("do shell script", cmd[2])
        self.assertEqual(cmd[-2:], ["--", evil_app])

    def test_mac_unverified_and_failed_readback_are_honest(self) -> None:
        fake_appkit = _make_fake_appkit([self.primary, self.secondary])

        def fake_empty_set(cmd, **_kw):
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="100,100,800,600")
            return _cp(stdout="")

        def fake_stuck_set(cmd, **_kw):
            if len(cmd[cmd.index("--") + 1:]) == 1:
                return _cp(stdout="100,100,800,600")
            return _cp(stdout="100,100,800,600")

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_empty_set),
        ):
            unv = wc.window_control({"action": "snap_left", "app": "Safari"})
        self.assertIn("status=unverified", unv)

        with (
            patch.object(wc, "_OS", "Darwin"),
            patch.dict(sys.modules, {"AppKit": fake_appkit}),
            patch.object(wc.subprocess, "run", side_effect=fake_stuck_set),
        ):
            fail = wc.window_control({"action": "move_to_monitor", "app": "Safari", "monitor": "next"})
        self.assertIn("status=failed", fail)


if __name__ == "__main__":
    unittest.main()
