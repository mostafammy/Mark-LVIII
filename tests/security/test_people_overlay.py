"""Offscreen Qt tests for pin_dialog, VoiceLockOverlay enrollment-only mode, and PeopleOverlay."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_AUTOSTART", "1")

from PyQt6.QtWidgets import QApplication, QPushButton

from core import inputlock
from core.security.identity import IdentityContext, IdentityMatch
from core.security.person_store import PersonStore, Role
from tests.security.test_voice_lock_overlay import FakeVoiceLockService


class PeopleAndPinUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = PersonStore(
            self.root / "security_profiles.json",
            face_model_id="sface_test",
            face_dim=4,
            voice_model_id="wespeaker_test",
            voice_dim=8,
        )
        self.ctx = IdentityContext()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pin_gate_blocks_when_non_owner_present(self) -> None:
        from gui.pin_dialog import needs_owner_pin

        with patch.object(inputlock, "has_pin", return_value=True):
            self.assertFalse(needs_owner_pin(self.store, self.ctx, False))
            self.store.upsert_person("Alex", Role.GUEST)
            self.assertTrue(needs_owner_pin(self.store, self.ctx, False))

        with patch.object(inputlock, "has_pin", return_value=False):
            self.assertFalse(needs_owner_pin(self.store, self.ctx, True))

        with patch.object(inputlock, "has_pin", return_value=True):
            empty_store = PersonStore(
                self.root / "empty.json",
                face_model_id="sface_test",
                face_dim=4,
                voice_model_id="wespeaker_test",
                voice_dim=8,
            )
            self.ctx.set_speaker(IdentityMatch("alex", "Alex", Role.GUEST, 0.9))
            self.assertTrue(needs_owner_pin(empty_store, self.ctx, True))

    def test_enrollment_only_mode_hides_global_controls(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=True)
        logs: list[str] = []
        ov = VoiceLockOverlay(
            svc,
            target_person={"person_id": "alex", "name": "Alex", "role": "guest"},
            on_log=logs.append,
        )
        try:
            self.assertTrue(ov._toggle_btn.isHidden())
            self.assertTrue(ov._sens_combo.isHidden())
            self.assertTrue(ov._clear_btn.isHidden())
            self.assertTrue(ov._install_btn.isHidden())
            ov._do_close()
            self.assertTrue(any("cannot speak" in m for m in logs))
        finally:
            ov.deleteLater()

    def test_voice_lock_overlay_requires_pin_before_turning_off_when_guarded(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=True)
        ov = VoiceLockOverlay(svc, pin_check=lambda: False)
        try:
            ov._toggle_btn.click()
            self._app.processEvents()
            self.assertEqual(svc.enabled_calls, [])
            self.assertTrue(svc.status()["active"])
            self.assertIn("PIN", ov._feedback_lbl.text())
        finally:
            ov.deleteLater()

    def test_people_overlay_lists_people_and_protects_owner_from_removal(self) -> None:
        import numpy as np
        from gui.people_overlay import PeopleOverlay

        self.store.set_face("owner", [np.array([1, 0, 0, 0], dtype=np.float32)])
        ov = PeopleOverlay(self.store)
        try:
            rm_owner = ov.findChild(QPushButton, "remove_btn_owner")
            role_owner = ov.findChild(QPushButton, "role_btn_owner")
            self.assertIsNotNone(rm_owner)
            self.assertFalse(rm_owner.isEnabled())
            self.assertFalse(role_owner.isEnabled())
        finally:
            ov.deleteLater()

    def test_people_overlay_toggle_role_and_two_click_remove(self) -> None:
        from gui.people_overlay import PeopleOverlay

        alex = self.store.upsert_person("Alex", Role.GUEST, notes="Coworker")
        ov = PeopleOverlay(self.store)
        try:
            role_btn = ov.findChild(QPushButton, f"role_btn_{alex.person_id}")
            role_btn.click()
            self._app.processEvents()
            self.assertEqual(self.store.get(alex.person_id).role, Role.TRUSTED)

            rm_btn = ov.findChild(QPushButton, f"remove_btn_{alex.person_id}")
            rm_btn.click()
            self._app.processEvents()
            self.assertIsNotNone(self.store.get(alex.person_id))

            rm_btn2 = ov.findChild(QPushButton, f"remove_btn_{alex.person_id}")
            self.assertEqual(rm_btn2.text(), "CONFIRM REMOVE")
            rm_btn2.click()
            self._app.processEvents()
            self.assertIsNone(self.store.get(alex.person_id))
        finally:
            ov.deleteLater()

    def test_people_overlay_durations_and_guest_tool_editor(self) -> None:
        from PyQt6.QtWidgets import QCheckBox
        from gui.people_overlay import PeopleOverlay

        alex = self.store.upsert_person("Alex", Role.GUEST)
        ov = PeopleOverlay(self.store)
        try:
            durs = [ov._dur_combo.itemText(i) for i in range(ov._dur_combo.count())]
            self.assertIn("1h", durs)
            self.assertIn("4h", durs)

            tools_btn = ov.findChild(QPushButton, f"tools_btn_{alex.person_id}")
            self.assertIsNotNone(tools_btn)
            tools_btn.click()
            self._app.processEvents()

            media_chk = ov.findChild(QCheckBox, f"tool_chk_{alex.person_id}_media")
            self.assertIsNotNone(media_chk)
            media_chk.setChecked(True)
            save_btn = ov.findChild(QPushButton, f"save_tools_btn_{alex.person_id}")
            save_btn.click()
            self._app.processEvents()

            updated = self.store.get(alex.person_id)
            self.assertIsNotNone(updated.allowed_tools)
            self.assertIn("browser_control", updated.allowed_tools)
        finally:
            ov.deleteLater()

    def test_window_controls_drawer_has_people_button_and_voice_enroll_signal(self) -> None:
        from gui.window import MainWindow
        from ui import JarvisUI

        win = MainWindow("face.png")
        try:
            self.assertTrue(hasattr(win, "_people_btn"))
            self.assertTrue(hasattr(win, "_open_voice_enroll_sig"))
            self.assertTrue(hasattr(JarvisUI, "open_voice_enroll"))
            self.assertTrue(hasattr(JarvisUI, "prompt_owner_pin"))
            self.assertIsInstance(JarvisUI.person_store, property)
            self.assertIsInstance(JarvisUI.identity_ctx, property)
        finally:
            for tmr_name in ("_clock_tmr", "_metric_tmr", "_apps_tmr"):
                tmr = getattr(win, tmr_name, None)
                if tmr is not None:
                    tmr.stop()
            win.close()
            win.deleteLater()
            self._app.processEvents()


if __name__ == "__main__":
    unittest.main()
