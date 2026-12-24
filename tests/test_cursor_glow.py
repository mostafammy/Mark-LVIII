"""Tests for the click-through cursor glow overlay, look toggle, and screenview exclusion."""
from __future__ import annotations

import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication, QPushButton

from core import screenview
from gui.cursor_glow import OVERLAY_TITLE, CursorGlowOverlay
from gui.look import LOOK, AppearanceOverlay
from gui.theme import C
from memory import config_manager


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class CursorGlowConfigTests(unittest.TestCase):
    def test_cursor_glow_default_and_roundtrip(self) -> None:
        self.assertTrue(config_manager.UI_LOOK_DEFAULTS["cursor_glow"])
        saved: dict = {}

        with patch.object(config_manager, "load_api_keys", return_value={"ui_look": {"cursor_glow": False}}):
            parsed = config_manager.get_ui_look()
        self.assertFalse(parsed["cursor_glow"])

        with patch.object(config_manager, "load_api_keys", return_value={}):
            defaults = config_manager.get_ui_look()
        self.assertTrue(defaults["cursor_glow"])

        with patch.object(config_manager, "_save_flag", side_effect=lambda k, v: saved.update({k: v})):
            config_manager.save_ui_look(parsed)
        self.assertIn("ui_look", saved)
        self.assertFalse(saved["ui_look"]["cursor_glow"])


class ScreenviewOverlayExclusionTests(unittest.TestCase):
    def setUp(self) -> None:
        screenview.unregister_overlay_window(wid=999001, title=OVERLAY_TITLE)

    def tearDown(self) -> None:
        screenview.unregister_overlay_window(wid=999001, title=OVERLAY_TITLE)

    def test_register_and_unregister_overlay_window(self) -> None:
        self.assertFalse(screenview.is_overlay_window(wid=999001, title=OVERLAY_TITLE))
        screenview.register_overlay_window(wid=999001, title=OVERLAY_TITLE)
        self.assertTrue(screenview.is_overlay_window(wid=999001))
        self.assertTrue(screenview.is_overlay_window(title=OVERLAY_TITLE))

        screenview.unregister_overlay_window(wid=999001, title=OVERLAY_TITLE)
        self.assertFalse(screenview.is_overlay_window(wid=999001, title=OVERLAY_TITLE))

    def test_quartz_windows_excludes_registered_overlay(self) -> None:
        me = os.getpid()
        other_pid = me + 12345
        fake_entries = [
            {
                "kCGWindowNumber": 999001,
                "kCGWindowName": OVERLAY_TITLE,
                "kCGWindowLayer": 25,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": me,
                "kCGWindowBounds": {"X": 100, "Y": 100, "Width": 128, "Height": 128},
            },
            {
                "kCGWindowNumber": 999002,
                "kCGWindowName": "JARVIS",
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": me,
                "kCGWindowBounds": {"X": 400, "Y": 400, "Width": 300, "Height": 300},
            },
            {
                "kCGWindowNumber": 999003,
                "kCGWindowName": "Target App",
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerPID": other_pid,
                "kCGWindowBounds": {"X": 80, "Y": 80, "Width": 500, "Height": 500},
            },
        ]
        fake_quartz = types.SimpleNamespace(
            kCGWindowListOptionOnScreenOnly=1,
            kCGWindowListExcludeDesktopElements=2,
            kCGNullWindowID=0,
            CGWindowListCopyWindowInfo=lambda _opts, _wid: fake_entries,
        )

        screenview.register_overlay_window(wid=999001, title=OVERLAY_TITLE)
        with patch.dict(sys.modules, {"Quartz": fake_quartz}), patch.object(screenview, "_OS", "mac"):
            wins = screenview._quartz_windows(False)
            self.assertEqual(len(wins), 2)
            self.assertEqual(screenview.window_pid_at(150, 150), other_pid)
            self.assertEqual(screenview.own_window_rects(), [(400, 400, 300, 300)])


class CursorGlowOverlayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _ensure_qapp()
        self._orig_cursor_glow = LOOK.get("cursor_glow", True)
        self._orig_glow = LOOK.get("glow", 70)
        self._orig_motion = LOOK.get("motion", "full")
        LOOK["cursor_glow"] = True
        LOOK["glow"] = 70
        LOOK["motion"] = "full"
        self.overlay = CursorGlowOverlay()

    def tearDown(self) -> None:
        self.overlay.shutdown()
        self.overlay.deleteLater()
        LOOK["cursor_glow"] = self._orig_cursor_glow
        LOOK["glow"] = self._orig_glow
        LOOK["motion"] = self._orig_motion

    def test_state_machine_and_refcounted_screen_activity(self) -> None:
        for inactive in ("OFFLINE", "MUTED", "SLEEPING", "LOCKED", "ERROR", ""):
            self.overlay.set_app_state(inactive)
            self.assertEqual(self.overlay.effective_mode(), "off")

        for active in ("LISTENING", "SPEAKING", "THINKING"):
            self.overlay.set_app_state(active)
            self.assertEqual(self.overlay.effective_mode(), "active")

        self.overlay.set_screen_activity(True, 0.0)
        self.overlay.set_screen_activity(True, 0.0)
        self.assertEqual(self.overlay.effective_mode(), "screen")

        self.overlay.set_screen_activity(False, 0.0)
        self.assertEqual(self.overlay.effective_mode(), "screen")

        self.overlay.set_screen_activity(False, 0.5)
        now = time.monotonic()
        self.assertEqual(self.overlay.effective_mode(now), "screen")
        self.assertEqual(self.overlay.effective_mode(now + 1.0), "active")

        LOOK["cursor_glow"] = False
        self.assertEqual(self.overlay.effective_mode(now), "off")
        LOOK["cursor_glow"] = True

        LOOK["glow"] = 0
        self.assertEqual(self.overlay.effective_mode(now), "off")

    def test_paint_active_and_screen_modes_to_pixmap(self) -> None:
        self.overlay.set_app_state("LISTENING")
        self.overlay._alpha = 1.0
        self.overlay._screen_mix = 0.0

        pm_active = QPixmap(self.overlay.size())
        pm_active.fill(Qt.GlobalColor.transparent)
        self.overlay.render(pm_active)
        img_active = pm_active.toImage()
        center_px = img_active.pixelColor(self.overlay.width() // 2, self.overlay.height() // 2)
        self.assertGreater(center_px.alpha(), 0)

        self.overlay.set_screen_activity(True, 0.0)
        self.overlay._alpha = 1.0
        self.overlay._screen_mix = 1.0
        pm_screen = QPixmap(self.overlay.size())
        pm_screen.fill(Qt.GlobalColor.transparent)
        self.overlay.render(pm_screen)
        img_screen = pm_screen.toImage()
        center_screen_px = img_screen.pixelColor(
            self.overlay.width() // 2, self.overlay.height() // 2
        )
        self.assertGreater(center_screen_px.alpha(), center_px.alpha())
        self.assertTrue(C.PRI)

    def test_shutdown_stops_timer_and_unregisters(self) -> None:
        self.overlay.set_app_state("LISTENING")
        self.assertTrue(self.overlay._timer.isActive())
        screenview.register_overlay_window(wid=888777, title=OVERLAY_TITLE)
        self.overlay._registered_wid = 888777

        self.overlay.shutdown()
        self.assertFalse(self.overlay._timer.isActive())
        self.assertFalse(self.overlay.isVisible())
        self.assertFalse(screenview.is_overlay_window(wid=888777, title=OVERLAY_TITLE))


class AppearanceAndWindowWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _ensure_qapp()

    def test_appearance_overlay_has_cursor_glow_toggle(self) -> None:
        ov = AppearanceOverlay("deck", C.PRI)
        try:
            labels = [b.text() for b in ov.findChildren(QPushButton)]
            self.assertIn("CURSOR GLOW", labels)
        finally:
            ov.hide()
            ov.deleteLater()

    def test_main_window_and_jarvis_ui_wire_cursor_glow(self) -> None:
        from ui import JarvisUI
        from gui.window import MainWindow

        with patch.object(MainWindow, "_check_config", return_value=True), \
             patch.object(MainWindow, "_start_boot", return_value=None):
            ui_obj = JarvisUI("core/face_model.obj")
            try:
                win = ui_obj._win
                self.assertIsInstance(win._cursor_glow, CursorGlowOverlay)

                win._apply_state("MUTED")
                self.assertEqual(win._cursor_glow.effective_mode(), "off")

                win._apply_state("LISTENING")
                self.assertEqual(win._cursor_glow.effective_mode(), "active")

                ui_obj.set_screen_activity(True, 0.0)
                self.app.processEvents()
                self.assertEqual(win._cursor_glow.effective_mode(), "screen")

                ui_obj.set_screen_activity(False, 0.0)
                self.app.processEvents()
                self.assertEqual(win._cursor_glow.effective_mode(), "active")

                LOOK["cursor_glow"] = False
                win._on_look_changed("cursor_glow")
                self.assertEqual(win._cursor_glow.effective_mode(), "off")
            finally:
                LOOK["cursor_glow"] = True
                ui_obj._win.close()
                ui_obj._win.deleteLater()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
