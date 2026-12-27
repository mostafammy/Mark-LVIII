"""gui/voice_lock_overlay.py — Voice Lock setup, enrollment, and control overlay."""

from __future__ import annotations

import threading

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from core.security.sensitivity import Sensitivity
from core.security.voice_enrollment import ENROLL_PROMPTS
from gui.overlays import _HudOverlay, _framed
from gui.style import btn_css, hud_font, make_selectable
from gui.theme import C


class VoiceLockOverlay(_HudOverlay):
    """Floating modal for installing, enrolling, and configuring Voice Lock."""

    _OW = 460
    PROMPTS: tuple[str, ...] = ENROLL_PROMPTS

    _progress = pyqtSignal(str)
    _step_done = pyqtSignal(object, bool, str)
    _install_done = pyqtSignal(bool, str)
    closed = pyqtSignal()

    def __init__(
        self,
        service,
        parent=None,
        *,
        target_person: dict | None = None,
        pin_check=None,
        on_log=None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._target_person = (
            dict(target_person)
            if isinstance(target_person, dict) and target_person.get("person_id") not in (None, "", "owner")
            else None
        )
        self._pin_check = pin_check
        self._on_log = on_log
        self._session = None
        self._busy = False
        self._installing = False
        self._clear_armed = False
        self._enrolled_done = False

        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            VoiceLockOverlay {{
                background: {C.BG};
                border: 1px solid {C.BORDER_B};
                border-radius: 0px;
            }}
        """)
        self.setFixedWidth(self._OW)

        self._progress.connect(self._on_progress)
        self._step_done.connect(self._on_step_done)
        self._install_done.connect(self._on_install_done)

        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(100)
        self._meter_timer.timeout.connect(self._poll_meter)

        self._build_ui()
        self._refresh_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(8)

        title_text = (
            f"🔐  ENROLLING VOICE FOR {str(self._target_person.get('name') or 'PERSON').upper()}"
            if self._target_person is not None
            else "🔐  VOICE LOCK"
        )
        hdr = QLabel(title_text)
        hdr.setFont(hud_font(12, QFont.Weight.Bold))
        hdr.setStyleSheet(f"color: {C.PRI}; background: transparent;")
        lay.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {C.BORDER}; margin: 2px 0;")
        lay.addWidget(sep)

        # ── Status & Install ─────────────────────────────────────────────────
        self._status_lbl = make_selectable(QLabel(""))
        self._status_lbl.setFont(hud_font(9, QFont.Weight.Bold))
        self._status_lbl.setStyleSheet(f"color: {C.TEXT}; background: transparent;")
        lay.addWidget(self._status_lbl)

        self._install_btn = QPushButton("INSTALL & DOWNLOAD (~28 MB)")
        self._install_btn.setFixedHeight(32)
        self._install_btn.setFont(hud_font(9, QFont.Weight.Bold))
        self._install_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._install_btn.setStyleSheet(btn_css("primary", align="center"))
        self._install_btn.clicked.connect(self._start_install)
        lay.addWidget(self._install_btn)

        # ── Toggle & Sensitivity ─────────────────────────────────────────────
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        self._toggle_btn = QPushButton("VOICE LOCK: OFF")
        self._toggle_btn.setFixedHeight(32)
        self._toggle_btn.setFont(hud_font(9, QFont.Weight.Bold))
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.clicked.connect(self._toggle_enabled)
        ctrl_row.addWidget(self._toggle_btn, 1)

        sens_cap = QLabel("SENSITIVITY")
        sens_cap.setFont(hud_font(8))
        sens_cap.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        ctrl_row.addWidget(sens_cap)
        self._sens_cap = sens_cap

        self._sens_combo = QComboBox()
        self._sens_combo.addItems(["Standard", "Balanced", "Strict"])
        self._sens_combo.setFixedHeight(32)
        self._sens_combo.setFont(hud_font(9))
        self._sens_combo.setStyleSheet(
            f"QComboBox {{ background: {C.DARK}; color: {C.TEXT}; "
            f"border: 1px solid {C.BORDER}; border-radius: 0px; padding: 4px 10px; }}"
            f"QComboBox:hover {{ border-color: {C.BORDER_B}; }}"
            f"QComboBox QAbstractItemView {{ background: {C.DARK}; color: {C.TEXT}; "
            f"selection-background-color: {C.PRI_GHO}; border: 1px solid {C.BORDER}; }}"
        )
        self._sens_combo.currentTextChanged.connect(self._on_sensitivity_changed)
        ctrl_row.addWidget(self._sens_combo)
        lay.addLayout(ctrl_row)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet(f"color: {C.BORDER}; margin: 2px 0;")
        lay.addWidget(sep2)

        # ── Enrollment panel ─────────────────────────────────────────────────
        enroll_box = QFrame()
        enroll_box.setStyleSheet(
            f"QFrame {{ background: {C.PANEL}; border: 1px solid {C.BORDER}; }}"
        )
        elay = QVBoxLayout(enroll_box)
        elay.setContentsMargins(12, 10, 12, 10)
        elay.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)
        enroll_title = QLabel("VOICE ENROLLMENT")
        enroll_title.setFont(hud_font(8, QFont.Weight.Bold))
        enroll_title.setStyleSheet(f"color: {C.PRI}; border: none; background: transparent;")
        hdr_row.addWidget(enroll_title)
        hdr_row.addStretch()

        self._step_lbl = QLabel(f"STEP 1/{len(self.PROMPTS)}")
        self._step_lbl.setFont(hud_font(8, QFont.Weight.Bold))
        self._step_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; border: none; background: transparent;")
        hdr_row.addWidget(self._step_lbl)
        elay.addLayout(hdr_row)

        self._prompt_lbl = make_selectable(QLabel(f'"{self.PROMPTS[0]}"'))
        self._prompt_lbl.setWordWrap(True)
        self._prompt_lbl.setFont(hud_font(10))
        self._prompt_lbl.setStyleSheet(
            f"color: {C.WHITE}; border: none; background: transparent; padding: 4px 0;"
        )
        elay.addWidget(self._prompt_lbl)

        self._meter = QProgressBar()
        self._meter.setRange(0, 100)
        self._meter.setValue(0)
        self._meter.setTextVisible(False)
        self._meter.setFixedHeight(8)
        self._meter.setStyleSheet(
            f"QProgressBar {{ background: {C.DARK}; border: 1px solid {C.BORDER}; border-radius: 0px; }}"
            f"QProgressBar::chunk {{ background: {C.PRI}; }}"
        )
        elay.addWidget(self._meter)

        ebtns = QHBoxLayout()
        ebtns.setSpacing(6)

        self._record_btn = QPushButton("RECORD")
        self._record_btn.setFixedHeight(30)
        self._record_btn.setFont(hud_font(8, QFont.Weight.Bold))
        self._record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._record_btn.setStyleSheet(btn_css("primary", align="center"))
        self._record_btn.clicked.connect(self._on_record)
        ebtns.addWidget(self._record_btn, 1)

        self._retry_btn = QPushButton("RETRY")
        self._retry_btn.setFixedHeight(30)
        self._retry_btn.setFont(hud_font(8, QFont.Weight.Bold))
        self._retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._retry_btn.setStyleSheet(btn_css("dim", align="center"))
        self._retry_btn.clicked.connect(self._on_retry)
        ebtns.addWidget(self._retry_btn)

        self._cancel_btn = QPushButton("CANCEL")
        self._cancel_btn.setFixedHeight(30)
        self._cancel_btn.setFont(hud_font(8, QFont.Weight.Bold))
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.setStyleSheet(btn_css("dim", align="center"))
        self._cancel_btn.clicked.connect(self._on_cancel)
        ebtns.addWidget(self._cancel_btn)

        elay.addLayout(ebtns)
        lay.addWidget(enroll_box)

        # ── Feedback ─────────────────────────────────────────────────────────
        self._feedback_lbl = make_selectable(QLabel(""))
        self._feedback_lbl.setWordWrap(True)
        self._feedback_lbl.setFont(hud_font(8))
        self._feedback_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        lay.addWidget(self._feedback_lbl)

        lay.addStretch(1)

        # ── Bottom row: Clear + Close ────────────────────────────────────────
        bottom = QHBoxLayout()
        bottom.setSpacing(8)

        self._clear_btn = QPushButton("CLEAR VOICEPRINT")
        self._clear_btn.setFixedHeight(34)
        self._clear_btn.setFont(hud_font(9, QFont.Weight.Bold))
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.clicked.connect(self._on_clear_clicked)
        bottom.addWidget(self._clear_btn, 1)

        self._close_btn = QPushButton("CLOSE")
        self._close_btn.setFixedHeight(34)
        self._close_btn.setFont(hud_font(9))
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setStyleSheet(btn_css("dim", align="center"))
        self._close_btn.clicked.connect(self._do_close)
        bottom.addWidget(self._close_btn)

        lay.addLayout(bottom)

    def _prompts(self) -> tuple[str, ...]:
        if self._session is not None and getattr(self._session, "prompts", None):
            return tuple(self._session.prompts)
        return self.PROMPTS

    def _set_feedback(self, text: str, color: str | None = None) -> None:
        self._feedback_lbl.setText(text)
        self._feedback_lbl.setStyleSheet(
            f"color: {color or C.TEXT_DIM}; background: transparent;"
        )

    def _refresh_ui(self) -> None:
        st = self._service.status()
        ready = bool(st.get("ready"))
        enrolled = bool(st.get("enrolled"))
        active = bool(st.get("active"))
        enabled = bool(st.get("enabled"))
        is_owner = self._target_person is None
        needs_upgrade = bool(st.get("needs_model_upgrade")) and is_owner
        sens = str(st.get("sensitivity") or "balanced").lower()

        if needs_upgrade:
            self._status_lbl.setText("STATUS: UPGRADE AVAILABLE")
            self._status_lbl.setStyleSheet(f"color: {C.AMB}; background: transparent;")
        elif not ready:
            self._status_lbl.setText("STATUS: NOT INSTALLED")
            self._status_lbl.setStyleSheet(f"color: {C.ACC}; background: transparent;")
        elif not enrolled:
            self._status_lbl.setText("STATUS: NOT ENROLLED")
            self._status_lbl.setStyleSheet(f"color: {C.AMB}; background: transparent;")
        elif enabled:
            self._status_lbl.setText("STATUS: ON")
            self._status_lbl.setStyleSheet(f"color: {C.GREEN}; background: transparent;")
        else:
            self._status_lbl.setText("STATUS: OFF")
            self._status_lbl.setStyleSheet(f"color: {C.TEXT_MED}; background: transparent;")

        show_install = is_owner and ((not ready) or needs_upgrade)
        self._install_btn.setText(
            "UPGRADE & RE-ENROLL (~28 MB)" if needs_upgrade else "INSTALL & DOWNLOAD (~28 MB)"
        )
        self._install_btn.setVisible(show_install)
        self._install_btn.setEnabled(show_install and (not self._installing))

        is_enroll_only = not is_owner
        self._toggle_btn.setVisible(not is_enroll_only)
        self._sens_cap.setVisible(not is_enroll_only)
        self._sens_combo.setVisible(not is_enroll_only)
        self._clear_btn.setVisible(not is_enroll_only)

        self._toggle_btn.setEnabled((active or (ready and enrolled)) and (not self._busy))
        self._toggle_btn.setText("VOICE LOCK: ON" if active else "VOICE LOCK: OFF")
        self._toggle_btn.setStyleSheet(btn_css("on" if active else "off", align="center"))

        sens_map = {"standard": 0, "balanced": 1, "strict": 2}
        self._sens_combo.blockSignals(True)
        self._sens_combo.setCurrentIndex(sens_map.get(sens, 1))
        self._sens_combo.blockSignals(False)

        prompts = self._prompts()
        total = len(prompts)
        step = self._session.step if self._session is not None else 0
        prompt_idx = min(max(int(step), 0), max(total - 1, 0))
        self._step_lbl.setText(f"STEP {min(step + 1, total)}/{total}")
        self._prompt_lbl.setText(f'"{prompts[prompt_idx]}"' if prompts else "")

        self._record_btn.setEnabled(ready and (not self._busy) and (not self._installing))
        self._retry_btn.setEnabled(
            self._session is not None and (not self._busy) and self._session.step > 0
        )
        self._cancel_btn.setEnabled(self._session is not None)

        if not enrolled:
            self._clear_armed = False
        self._clear_btn.setEnabled(enrolled and (not self._busy) and (not self._installing))
        self._apply_clear_btn_style()

    def _apply_clear_btn_style(self) -> None:
        if self._clear_armed:
            self._clear_btn.setText("CONFIRM CLEAR")
            self._clear_btn.setStyleSheet(
                f"QPushButton {{ background: {C.PANEL2}; color: {C.RED}; "
                f"border: 1px solid {C.RED}; border-radius: 0px; padding: 0 6px; }}"
                f"QPushButton:hover {{ color: {C.WHITE}; border-color: {C.RED}; }}"
                f"QPushButton:disabled {{ color: {C.TEXT_DIM}; border-color: {C.BORDER}; }}"
            )
        else:
            self._clear_btn.setText("CLEAR VOICEPRINT")
            self._clear_btn.setStyleSheet(btn_css("dim", align="center"))

    def _disarm_clear(self) -> None:
        if self._clear_armed:
            self._clear_armed = False
            self._apply_clear_btn_style()

    # ── Install & download ───────────────────────────────────────────────────

    def _start_install(self) -> None:
        if self._installing:
            return
        self._installing = True
        self._install_btn.setEnabled(False)
        self._set_feedback("Installing sherpa-onnx & downloading speaker model (~28 MB)...", C.PRI)

        def work() -> None:
            try:
                from core.security import speaker_engine

                ok, msg = speaker_engine.install_and_download(
                    logger=lambda m: self._progress.emit(str(m)),
                    notify=lambda m: self._progress.emit(str(m)),
                )
            except Exception as exc:
                ok, msg = False, f"Install failed: {exc}"
            self._install_done.emit(bool(ok), str(msg))

        threading.Thread(target=work, daemon=True, name="voice-lock-install").start()

    def _on_progress(self, msg: str) -> None:
        self._set_feedback(msg, C.PRI)

    def _on_install_done(self, ok: bool, msg: str) -> None:
        self._installing = False
        self._set_feedback(msg, C.GREEN if ok else C.RED)
        self._refresh_ui()

    # ── Toggle & sensitivity ─────────────────────────────────────────────────

    def _require_pin(self) -> bool:
        if self._target_person is not None or not callable(self._pin_check):
            return True
        if self._pin_check():
            return True
        self._set_feedback("Owner PIN required.", C.RED)
        return False

    def _toggle_enabled(self) -> None:
        self._disarm_clear()
        st = self._service.status()
        if st.get("active"):
            if not self._require_pin():
                return
            self._service.set_enabled(False)
        elif st.get("ready") and st.get("enrolled"):
            self._service.set_enabled(True)
        else:
            return
        self._refresh_ui()

    def _on_sensitivity_changed(self, label: str) -> None:
        self._disarm_clear()
        if not self._require_pin():
            self._refresh_ui()
            return
        sens = Sensitivity.parse(label)
        self._service.set_sensitivity(sens)
        self._set_feedback(f"Sensitivity set to {label}.", C.TEXT_MED)

    # ── Enrollment ───────────────────────────────────────────────────────────

    def _on_record(self) -> None:
        if self._busy or self._installing:
            return
        self._disarm_clear()
        if self._session is None:
            try:
                if self._target_person is not None:
                    self._session = self._service.begin_enrollment(
                        person_id=self._target_person["person_id"],
                        name=self._target_person.get("name", "Guest"),
                        role=self._target_person.get("role", "guest"),
                        expires_at=self._target_person.get("expires_at"),
                        session_only=bool(self._target_person.get("session_only", False)),
                        notes=self._target_person.get("notes"),
                    )
                else:
                    self._session = self._service.begin_enrollment()
            except Exception as exc:
                self._set_feedback(str(exc), C.RED)
                return
            self._meter_timer.start()

        session = self._session
        if hasattr(session, "flush_input"):
            session.flush_input()
        self._busy = True
        self._refresh_ui()
        total = len(self._prompts())
        step_num = min(session.step + 1, total)
        self._set_feedback(f"Listening for phrase {step_num}/{total} — speak clearly...", C.PRI)

        def work() -> None:
            try:
                ok, msg = session.capture_step()
                if ok and session.step >= total:
                    self._progress.emit("Finalizing voiceprint...")
                    ok, msg = session.finish()
            except Exception as exc:
                ok, msg = False, f"Enrollment failed: {exc}"
            self._step_done.emit(session, bool(ok), str(msg))

        threading.Thread(target=work, daemon=True, name="voice-lock-enroll").start()

    def _on_step_done(self, session: object, ok: bool, msg: str) -> None:
        if session is not self._session:
            return
        self._busy = False
        if self._session is None:
            self._meter_timer.stop()
            self._meter.setValue(0)
            self._refresh_ui()
            return

        if ok and self._session.step >= len(self._prompts()):
            self._meter_timer.stop()
            self._meter.setValue(0)
            self._session = None
            self._enrolled_done = True
            self._set_feedback(msg, C.GREEN)
        elif ok:
            self._set_feedback(f"{msg} Read the next phrase and click RECORD.", C.GREEN)
        else:
            self._set_feedback(msg, C.RED)
        self._refresh_ui()

    def _on_retry(self) -> None:
        if self._session is None or self._busy:
            return
        self._disarm_clear()
        self._session.retry_step()
        self._set_feedback("Ready to re-record this phrase.", C.TEXT_MED)
        self._refresh_ui()

    def _on_cancel(self) -> None:
        self._disarm_clear()
        self._cancel_enrollment()
        self._set_feedback("Enrollment cancelled.", C.TEXT_DIM)
        self._refresh_ui()

    def _poll_meter(self) -> None:
        if self._session is None:
            self._meter_timer.stop()
            self._meter.setValue(0)
            return
        try:
            lvl = float(self._session.level())
        except Exception:
            lvl = 0.0
        pct = int(round(max(0.0, min(1.0, lvl)) * 100))
        self._meter.setValue(pct)

    def _cancel_enrollment(self) -> None:
        self._meter_timer.stop()
        self._meter.setValue(0)
        self._busy = False
        session = self._session
        self._session = None
        if session is not None:
            try:
                session.cancel()
            except Exception:
                pass

    # ── Clear voiceprint ─────────────────────────────────────────────────────

    def _on_clear_clicked(self) -> None:
        if not self._clear_armed:
            self._clear_armed = True
            self._apply_clear_btn_style()
            self._set_feedback("Click CONFIRM CLEAR again to remove your voiceprint.", C.AMB)
            return
        if not self._require_pin():
            self._clear_armed = False
            self._apply_clear_btn_style()
            return
        self._clear_armed = False
        self._service.clear_profile()
        self._set_feedback("Voiceprint cleared.", C.TEXT_MED)
        self._refresh_ui()

    # ── Close / hide teardown ────────────────────────────────────────────────

    def _warn_incomplete_non_owner(self) -> None:
        if self._target_person is None or self._enrolled_done:
            return
        try:
            active = bool(self._service.status().get("active"))
        except Exception:
            active = False
        if active and callable(self._on_log):
            tname = self._target_person.get("name", "Guest")
            self._on_log(
                f"SYS: {tname}'s face may be saved, but Voice Lock is ON so "
                f"{tname} cannot speak until voice is enrolled."
            )

    def _do_close(self) -> None:
        self._warn_incomplete_non_owner()
        self._cancel_enrollment()
        was_visible = self.isVisible()
        self.hide()
        if not was_visible:
            self.closed.emit()

    def hideEvent(self, e) -> None:
        self._warn_incomplete_non_owner()
        self._disarm_clear()
        self._cancel_enrollment()
        super().hideEvent(e)
        self.closed.emit()

    def closeEvent(self, e) -> None:
        self._cancel_enrollment()
        super().closeEvent(e)


_framed(VoiceLockOverlay)
