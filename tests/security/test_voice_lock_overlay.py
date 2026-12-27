"""Offscreen Qt tests for VoiceLockOverlay, CONTROLS drawer button, and JarvisUI.voice_lock."""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_AUTOSTART", "1")

from PyQt6.QtWidgets import QApplication

from core.security.sensitivity import Sensitivity
from core.security.voice_enrollment import ENROLL_PROMPTS


class FakeEnrollmentSession:
    """In-memory EnrollmentSession test double."""

    prompts = ENROLL_PROMPTS

    def __init__(self, service: FakeVoiceLockService, *, level_value: float = 0.42) -> None:
        self._service = service
        self.step = 0
        self.level_value = level_value
        self.cancelled = False
        self.retried = 0
        self.flushed = 0
        self.call_order: list[str] = []
        self.finished = False
        self.capture_results: list[tuple[bool, str]] = []
        self.finish_result: tuple[bool, str] = (True, "Voice Lock enrolled and enabled.")

    def flush_input(self) -> None:
        self.flushed += 1
        self.call_order.append("flush_input")

    def level(self) -> float:
        if self.cancelled or self.finished:
            return 0.0
        return self.level_value

    def capture_step(self, timeout_s: float = 8.0) -> tuple[bool, str]:
        self.call_order.append("capture_step")
        if self.cancelled:
            return False, "Enrollment cancelled."
        if self.capture_results:
            ok, msg = self.capture_results.pop(0)
            if ok:
                self.step += 1
            return ok, msg
        self.step += 1
        return True, f"Sample {self.step}/{len(self.prompts)} captured."

    def retry_step(self) -> None:
        self.retried += 1
        if self.step > 0:
            self.step -= 1

    def finish(self) -> tuple[bool, str]:
        if self.cancelled:
            return False, "Enrollment cancelled."
        ok, msg = self.finish_result
        if ok:
            self.finished = True
            self._service._enrolled = True
            self._service._active = True
            self._service.enrolling = False
        return ok, msg

    def cancel(self) -> None:
        self.cancelled = True
        self._service.enrolling = False


class FakeVoiceLockService:
    """In-memory VoiceLockService test double."""

    def __init__(
        self,
        *,
        installed: bool = True,
        ready: bool = True,
        enrolled: bool = False,
        active: bool = False,
        needs_model_upgrade: bool = False,
        sensitivity: Sensitivity = Sensitivity.BALANCED,
    ) -> None:
        self._installed = installed
        self._ready = ready
        self._enrolled = enrolled
        self._active = active
        self._needs_model_upgrade = needs_model_upgrade
        self._sensitivity = sensitivity
        self.enrolling = False
        self.enabled_calls: list[bool] = []
        self.sensitivity_calls: list[Sensitivity] = []
        self.clear_calls: int = 0
        self.sessions: list[FakeEnrollmentSession] = []

    def status(self) -> dict:
        return {
            "installed": self._installed,
            "ready": self._ready,
            "enrolled": self._enrolled,
            "enabled": bool(self._active and self._ready and self._enrolled),
            "active": bool(self._active),
            "needs_model_upgrade": bool(self._needs_model_upgrade),
            "sensitivity": self._sensitivity.value,
        }

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._active = flag
        self.enabled_calls.append(flag)

    def set_sensitivity(self, sensitivity: Sensitivity | str) -> None:
        sens = sensitivity if isinstance(sensitivity, Sensitivity) else Sensitivity.parse(sensitivity)
        self._sensitivity = sens
        self.sensitivity_calls.append(sens)

    def clear_profile(self) -> bool:
        self.clear_calls += 1
        was = self._enrolled
        self._enrolled = False
        self._active = False
        return was

    def begin_enrollment(self) -> FakeEnrollmentSession:
        self.enrolling = True
        sess = FakeEnrollmentSession(self)
        self.sessions.append(sess)
        return sess


def _pump_until(app: QApplication, predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class VoiceLockOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_overlay_builds_offscreen(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=False, ready=False, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            self.assertIn("NOT INSTALLED", ov._status_lbl.text())
            self.assertTrue(ov._install_btn.isVisible())
            self.assertFalse(ov._toggle_btn.isEnabled())
            self.assertFalse(ov._record_btn.isEnabled())
            self.assertFalse(ov._clear_btn.isEnabled())
        finally:
            ov.hide()
            ov.deleteLater()

    def test_toggle_enabled_when_enrolled(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=False)
        ov = VoiceLockOverlay(svc)
        try:
            self.assertIn("OFF", ov._status_lbl.text())
            self.assertTrue(ov._toggle_btn.isEnabled())
            self.assertFalse(ov._install_btn.isVisibleTo(ov))
            ov._toggle_btn.click()
            self._app.processEvents()
            self.assertEqual(svc.enabled_calls, [True])
            self.assertIn("ON", ov._toggle_btn.text())
            self.assertIn("ON", ov._status_lbl.text())
        finally:
            ov.deleteLater()

    def test_sensitivity_change_calls_service(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=True)
        ov = VoiceLockOverlay(svc)
        try:
            self.assertEqual(ov._sens_combo.currentText(), "Balanced")
            ov._sens_combo.setCurrentText("Strict")
            self._app.processEvents()
            self.assertIn(Sensitivity.STRICT, svc.sensitivity_calls)
        finally:
            ov.deleteLater()

    def test_clear_requires_two_clicks(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=True)
        ov = VoiceLockOverlay(svc)
        try:
            self.assertTrue(ov._clear_btn.isEnabled())
            self.assertEqual(ov._clear_btn.text(), "CLEAR VOICEPRINT")
            ov._clear_btn.click()
            self._app.processEvents()
            self.assertEqual(svc.clear_calls, 0)
            self.assertEqual(ov._clear_btn.text(), "CONFIRM CLEAR")

            ov._clear_btn.click()
            self._app.processEvents()
            self.assertEqual(svc.clear_calls, 1)
            self.assertEqual(ov._clear_btn.text(), "CLEAR VOICEPRINT")
            self.assertFalse(ov._clear_btn.isEnabled())
            self.assertFalse(ov._toggle_btn.isEnabled())
            self.assertIn("NOT ENROLLED", ov._status_lbl.text())
        finally:
            ov.deleteLater()

    def test_prompts_match_spec_copy(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        self.assertEqual(len(ENROLL_PROMPTS), 5)
        self.assertEqual(tuple(VoiceLockOverlay.PROMPTS), ENROLL_PROMPTS)

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        try:
            self.assertIn(ENROLL_PROMPTS[0], ov._prompt_lbl.text())
        finally:
            ov.deleteLater()

    def test_close_cancels_active_enrollment_and_emits_closed(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        closed_events: list[bool] = []
        ov.closed.connect(lambda: closed_events.append(True))
        ov.show()
        self._app.processEvents()
        try:
            # Start an enrollment session and block capture_step on an event
            gate = threading.Event()
            sess = svc.begin_enrollment()

            def blocking_capture(timeout_s: float = 8.0):
                gate.wait(timeout=1.0)
                return False, "Enrollment cancelled."

            sess.capture_step = blocking_capture  # type: ignore[method-assign]
            ov._session = sess
            ov._meter_timer.start(100)
            self.assertTrue(svc.enrolling)

            ov._close_btn.click()
            self._app.processEvents()
            gate.set()

            self.assertTrue(sess.cancelled)
            self.assertFalse(svc.enrolling)
            self.assertEqual(len(closed_events), 1)
        finally:
            ov.deleteLater()

    def test_enrollment_flow_updates_meter_and_finishes(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            total = len(VoiceLockOverlay.PROMPTS)
            for step_idx in range(total):
                self.assertIn(VoiceLockOverlay.PROMPTS[step_idx], ov._prompt_lbl.text())
                ov._record_btn.click()
                done = _pump_until(
                    self._app,
                    lambda idx=step_idx: (
                        not ov._busy and (ov._session is None or ov._session.step == idx + 1)
                    ),
                )
                self.assertTrue(done, f"Step {step_idx + 1} did not complete")

            self.assertIsNone(ov._session)
            self.assertTrue(svc.status()["enrolled"])
            self.assertTrue(svc.status()["enabled"])
            self.assertIn("ON", ov._status_lbl.text())
            self.assertTrue(ov._toggle_btn.isEnabled())
            self.assertEqual(ov._meter.value(), 0)
        finally:
            ov.hide()
            ov.deleteLater()

    def test_meter_polls_session_level(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        try:
            sess = svc.begin_enrollment()
            sess.level_value = 0.73
            ov._session = sess
            ov._poll_meter()
            self.assertEqual(ov._meter.value(), 73)
        finally:
            ov._cancel_enrollment()
            ov.deleteLater()

    def test_install_button_runs_worker_and_refreshes_on_done(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=False, ready=False, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()

        def fake_install(logger=print, notify=None):
            if notify:
                notify("Voice Lock: downloading speaker model (~25 MB)...")
            svc._installed = True
            svc._ready = True
            return True, "Voice Lock installed and ready."

        try:
            with patch("core.security.speaker_engine.install_and_download", side_effect=fake_install):
                ov._install_btn.click()
                done = _pump_until(self._app, lambda: svc._ready and ov._install_btn.isHidden())
                self.assertTrue(done)
            self.assertIn("NOT ENROLLED", ov._status_lbl.text())
            self.assertTrue(ov._record_btn.isEnabled())
        finally:
            ov.hide()
            ov.deleteLater()

    def test_window_drawer_and_ui_property_wiring(self) -> None:
        from gui.window import MainWindow
        from ui import JarvisUI

        win = MainWindow("face.png")
        try:
            # 1. Drawer button must build fast without importing sherpa_onnx
            self.assertNotIn("sherpa_onnx", sys.modules)
            self.assertIsNone(win.voice_lock)
            self.assertEqual(win._voice_lock_btn.text(), "🔐  VOICE LOCK: SET UP")

            # 2. Clicking open before voice_lock is attached logs a friendly SYS message
            win._open_voice_lock()
            self._app.processEvents()

            # 3. Attaching service via property-style setter refreshes drawer button
            svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=False)
            win.voice_lock = svc
            win._voice_lock_btn_sig.emit()
            self._app.processEvents()
            self.assertEqual(win._voice_lock_btn.text(), "🔐  VOICE LOCK: OFF")

            # 4. Opening overlay shows VoiceLockOverlay and closing updates drawer button
            win._open_voice_lock()
            self._app.processEvents()
            ov = win._voice_lock_overlay
            self.assertIsNotNone(ov)
            self.assertFalse(ov.isHidden())

            ov._toggle_btn.click()
            self._app.processEvents()
            ov._do_close()
            self._app.processEvents()
            self.assertTrue(ov.isHidden())
            self.assertEqual(win._voice_lock_btn.text(), "🔐  VOICE LOCK: ON")

            # 5. JarvisUI defines voice_lock property
            self.assertTrue(hasattr(JarvisUI, "voice_lock"))
            self.assertIsInstance(JarvisUI.voice_lock, property)
        finally:
            for tmr_name in ("_clock_tmr", "_metric_tmr", "_apps_tmr"):
                tmr = getattr(win, tmr_name, None)
                if tmr is not None:
                    tmr.stop()
            win.close()
            win.deleteLater()
            self._app.processEvents()

    def test_active_true_allows_disarm_even_when_unready_or_unenrolled(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        for ready, enrolled in ((False, False), (True, False), (False, True)):
            svc = FakeVoiceLockService(installed=ready, ready=ready, enrolled=enrolled, active=True)
            ov = VoiceLockOverlay(svc)
            try:
                self.assertTrue(ov._toggle_btn.isEnabled())
                self.assertEqual(ov._toggle_btn.text(), "VOICE LOCK: ON")
                ov._toggle_btn.click()
                self._app.processEvents()
                self.assertEqual(svc.enabled_calls, [False])
                self.assertFalse(ov._toggle_btn.isEnabled())
                self.assertEqual(ov._toggle_btn.text(), "VOICE LOCK: OFF")
            finally:
                ov.deleteLater()

    def test_stale_step_done_from_cancelled_session_ignored(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        try:
            sess1 = svc.begin_enrollment()
            sess2 = svc.begin_enrollment()
            ov._session = sess2
            ov._busy = True
            ov._on_step_done(sess1, False, "Enrollment cancelled.")
            self.assertTrue(ov._busy)
            self.assertIs(ov._session, sess2)
        finally:
            ov._cancel_enrollment()
            ov.deleteLater()

    def test_worker_exceptions_still_fire_completion_signals(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=False, ready=False, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            with patch(
                "core.security.speaker_engine.install_and_download",
                side_effect=RuntimeError("network boom"),
            ):
                ov._install_btn.click()
                done = _pump_until(self._app, lambda: not ov._installing)
                self.assertTrue(done)
            self.assertIn("network boom", ov._feedback_lbl.text())

            svc._installed = True
            svc._ready = True
            ov._refresh_ui()
            sess = svc.begin_enrollment()
            sess.capture_step = lambda timeout_s=8.0: (_ for _ in ()).throw(RuntimeError("capture boom"))  # type: ignore[method-assign]
            ov._session = sess
            ov._on_record()
            done = _pump_until(self._app, lambda: not ov._busy)
            self.assertTrue(done)
            self.assertIn("capture boom", ov._feedback_lbl.text())
        finally:
            ov.hide()
            ov.deleteLater()

    def test_clear_armed_resets_on_actions_and_hide(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=True, active=True)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            # _toggle_enabled
            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov._toggle_btn.click()
            self.assertFalse(ov._clear_armed)
            self.assertEqual(ov._clear_btn.text(), "CLEAR VOICEPRINT")

            # _on_sensitivity_changed
            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov._sens_combo.setCurrentText("Strict")
            self.assertFalse(ov._clear_armed)
            self.assertEqual(ov._clear_btn.text(), "CLEAR VOICEPRINT")

            # _on_record + _on_retry + _on_cancel
            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov._on_record()
            self.assertFalse(ov._clear_armed)
            done = _pump_until(self._app, lambda: not ov._busy)
            self.assertTrue(done)

            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov._on_retry()
            self.assertFalse(ov._clear_armed)

            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov._on_cancel()
            self.assertFalse(ov._clear_armed)

            # hideEvent
            ov._clear_btn.click()
            self.assertTrue(ov._clear_armed)
            ov.hide()
            self._app.processEvents()
            self.assertFalse(ov._clear_armed)
            self.assertEqual(ov._clear_btn.text(), "CLEAR VOICEPRINT")
        finally:
            ov.deleteLater()

    def test_on_record_flushes_session_input_before_capture(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            ov._on_record()
            done = _pump_until(self._app, lambda: not ov._busy)
            self.assertTrue(done)
            sess = svc.sessions[-1]
            self.assertEqual(sess.flushed, 1)
            self.assertEqual(sess.call_order[:2], ["flush_input", "capture_step"])
        finally:
            ov.hide()
            ov.deleteLater()

    def test_legacy_model_upgrade_status_and_overlay_banner(self) -> None:
        from gui.theme import C
        from gui.voice_lock_overlay import VoiceLockOverlay

        # Not-ready + needs_model_upgrade -> upgrade banner + button
        svc = FakeVoiceLockService(
            installed=True,
            ready=False,
            enrolled=False,
            active=False,
            needs_model_upgrade=True,
        )
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            self.assertIn("UPGRADE AVAILABLE", ov._status_lbl.text())
            self.assertIn(C.AMB, ov._status_lbl.styleSheet())
            self.assertTrue(ov._install_btn.isVisible())
            self.assertTrue(ov._install_btn.isEnabled())
            self.assertEqual(ov._install_btn.text(), "UPGRADE & RE-ENROLL (~28 MB)")
        finally:
            ov.hide()
            ov.deleteLater()

        # Ready + needs_model_upgrade (legacy file still present) -> still shows upgrade banner
        svc_ready_legacy = FakeVoiceLockService(
            installed=True,
            ready=True,
            enrolled=True,
            active=False,
            needs_model_upgrade=True,
        )
        ov_legacy = VoiceLockOverlay(svc_ready_legacy)
        ov_legacy.show()
        self._app.processEvents()
        try:
            self.assertIn("UPGRADE AVAILABLE", ov_legacy._status_lbl.text())
            self.assertIn(C.AMB, ov_legacy._status_lbl.styleSheet())
            self.assertTrue(ov_legacy._install_btn.isVisible())
            self.assertEqual(ov_legacy._install_btn.text(), "UPGRADE & RE-ENROLL (~28 MB)")
        finally:
            ov_legacy.hide()
            ov_legacy.deleteLater()

        # Standard not-installed (needs_model_upgrade=False) keeps NOT INSTALLED
        svc_new = FakeVoiceLockService(
            installed=False,
            ready=False,
            enrolled=False,
            active=False,
            needs_model_upgrade=False,
        )
        ov_new = VoiceLockOverlay(svc_new)
        ov_new.show()
        self._app.processEvents()
        try:
            self.assertIn("NOT INSTALLED", ov_new._status_lbl.text())
            self.assertTrue(ov_new._install_btn.isVisible())
            self.assertEqual(ov_new._install_btn.text(), "INSTALL & DOWNLOAD (~28 MB)")
        finally:
            ov_new.hide()
            ov_new.deleteLater()

        # Non-owner enrollment-only mode hides upgrade banner/install button
        ov_guest = VoiceLockOverlay(
            svc,
            target_person={"person_id": "alex", "name": "Alex", "role": "guest"},
        )
        ov_guest.show()
        self._app.processEvents()
        try:
            self.assertNotIn("UPGRADE AVAILABLE", ov_guest._status_lbl.text())
            self.assertTrue(ov_guest._install_btn.isHidden())
        finally:
            ov_guest.hide()
            ov_guest.deleteLater()

    def test_overlay_renders_dynamic_five_step_enrollment(self) -> None:
        from gui.voice_lock_overlay import VoiceLockOverlay

        svc = FakeVoiceLockService(installed=True, ready=True, enrolled=False, active=False)
        ov = VoiceLockOverlay(svc)
        ov.show()
        self._app.processEvents()
        try:
            finish_calls = 0
            orig_begin = svc.begin_enrollment

            def tracked_begin():
                sess = orig_begin()
                orig_finish = sess.finish

                def tracked_finish():
                    nonlocal finish_calls
                    finish_calls += 1
                    return orig_finish()

                sess.finish = tracked_finish  # type: ignore[method-assign]
                return sess

            svc.begin_enrollment = tracked_begin  # type: ignore[method-assign]

            self.assertEqual(ov._step_lbl.text(), "STEP 1/5")
            for idx in range(5):
                self.assertEqual(ov._step_lbl.text(), f"STEP {idx + 1}/5")
                self.assertIn(ENROLL_PROMPTS[idx], ov._prompt_lbl.text())
                ov._record_btn.click()
                done = _pump_until(
                    self._app,
                    lambda i=idx: not ov._busy and (ov._session is None or ov._session.step == i + 1),
                )
                self.assertTrue(done, f"Step {idx + 1}/5 did not complete")
                if idx < 4:
                    self.assertEqual(finish_calls, 0)

            self.assertEqual(finish_calls, 1)
            self.assertIsNone(ov._session)
            self.assertTrue(svc.status()["enrolled"])
        finally:
            ov.hide()
            ov.deleteLater()


if __name__ == "__main__":
    unittest.main()
