"""gui/people_overlay.py — Manage recognized people (Owner, Trusted, Guest)."""

from __future__ import annotations

import time
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.security.access_policy import GUEST_TOOL_PRESETS, resolve_guest_tools
from core.security.person_store import OWNER_ID, PersonRecord, PersonStore, Role
from gui.overlays import _HudOverlay, _framed
from gui.style import btn_css, hud_font, make_selectable
from gui.theme import C

_HOUR_SECONDS = 3_600.0
_DAY_SECONDS = 86_400.0
_UI_PRESETS: tuple[tuple[str, str], ...] = (
    ("basic", "Basic"),
    ("media", "Media"),
    ("productivity", "Productivity"),
    ("vision", "Vision"),
)


def _tools_summary(rec: PersonRecord) -> str:
    if rec.allowed_tools is None:
        return "Default (basic)"
    if not rec.allowed_tools:
        return "None"
    active_presets = [
        label
        for key, label in _UI_PRESETS
        if GUEST_TOOL_PRESETS[key].issubset(rec.allowed_tools)
    ]
    if active_presets:
        return ", ".join(active_presets) + f" ({len(rec.allowed_tools)})"
    return f"{len(rec.allowed_tools)} custom tools"


def _expiry_label(rec: PersonRecord) -> str:
    if rec.person_id == OWNER_ID:
        return "Permanent"
    if rec.session_only:
        return "This session"
    if rec.expires_at is None:
        return "Permanent"
    rem = max(0, int(rec.expires_at - time.time()))
    if rem == 0:
        return "Expired"
    hours = rem // 3600
    mins = (rem % 3600) // 60
    if hours > 0:
        return f"{hours}h {mins}m left"
    return f"{max(1, mins)}m left"


class PeopleOverlay(_HudOverlay):
    """Floating modal to list, add, update roles, re-enroll, and remove people."""

    _OW = 540
    closed = pyqtSignal()

    def __init__(
        self,
        person_store: PersonStore,
        face_enroll_cb: Callable[[PersonRecord], None] | None = None,
        voice_enroll_cb: Callable[[PersonRecord], None] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._store = person_store
        self._face_cb = face_enroll_cb
        self._voice_cb = voice_enroll_cb
        self._remove_armed: str | None = None
        self._tools_open_id: str | None = None

        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"""
            PeopleOverlay {{
                background: {C.BG};
                border: 1px solid {C.BORDER_B};
                border-radius: 0px;
            }}
        """)
        self.setFixedWidth(self._OW)

        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(8)

        hdr = QLabel("👥  RECOGNIZED PEOPLE")
        hdr.setFont(hud_font(12, QFont.Weight.Bold))
        hdr.setStyleSheet(f"color: {C.PRI}; background: transparent;")
        lay.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color: {C.BORDER}; margin: 2px 0;")
        lay.addWidget(sep)

        # ── People list ──────────────────────────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFixedHeight(220)
        self._scroll.setStyleSheet(
            f"QScrollArea {{ background: {C.PANEL}; border: 1px solid {C.BORDER}; }}"
        )
        self._list_host = QWidget()
        self._list_host.setStyleSheet("background: transparent;")
        self._list_lay = QVBoxLayout(self._list_host)
        self._list_lay.setContentsMargins(8, 8, 8, 8)
        self._list_lay.setSpacing(6)
        self._scroll.setWidget(self._list_host)
        lay.addWidget(self._scroll)

        # ── Add person form ──────────────────────────────────────────────────
        add_box = QFrame()
        add_box.setStyleSheet(
            f"QFrame {{ background: {C.PANEL}; border: 1px solid {C.BORDER}; }}"
        )
        alay = QVBoxLayout(add_box)
        alay.setContentsMargins(10, 8, 10, 8)
        alay.setSpacing(6)

        add_title = QLabel("ADD PERSON")
        add_title.setFont(hud_font(8, QFont.Weight.Bold))
        add_title.setStyleSheet(f"color: {C.PRI}; border: none; background: transparent;")
        alay.addWidget(add_title)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self._name_in = QLineEdit()
        self._name_in.setPlaceholderText("Name (e.g. Alex)")
        self._name_in.setFixedHeight(30)
        self._name_in.setFont(hud_font(9))
        self._name_in.setStyleSheet(
            f"QLineEdit {{ background: {C.DARK}; color: {C.WHITE}; "
            f"border: 1px solid {C.BORDER}; padding: 2px 8px; }}"
        )
        row1.addWidget(self._name_in, 2)

        self._role_combo = QComboBox()
        self._role_combo.addItems(["Guest", "Trusted"])
        self._role_combo.setFixedHeight(30)
        self._role_combo.setFont(hud_font(9))
        self._role_combo.setStyleSheet(
            f"QComboBox {{ background: {C.DARK}; color: {C.TEXT}; "
            f"border: 1px solid {C.BORDER}; padding: 2px 8px; }}"
            f"QComboBox QAbstractItemView {{ background: {C.DARK}; color: {C.TEXT}; }}"
        )
        row1.addWidget(self._role_combo, 1)

        self._dur_combo = QComboBox()
        self._dur_combo.addItems(["Permanent", "1h", "4h", "24h", "Session"])
        self._dur_combo.setFixedHeight(30)
        self._dur_combo.setFont(hud_font(9))
        self._dur_combo.setStyleSheet(
            f"QComboBox {{ background: {C.DARK}; color: {C.TEXT}; "
            f"border: 1px solid {C.BORDER}; padding: 2px 8px; }}"
            f"QComboBox QAbstractItemView {{ background: {C.DARK}; color: {C.TEXT}; }}"
        )
        row1.addWidget(self._dur_combo, 1)
        alay.addLayout(row1)

        self._tools_row = QWidget()
        self._tools_row.setStyleSheet("background: transparent; border: none;")
        tlay = QHBoxLayout(self._tools_row)
        tlay.setContentsMargins(0, 0, 0, 0)
        tlay.setSpacing(8)
        t_lbl = QLabel("GUEST TOOLS:")
        t_lbl.setFont(hud_font(7, QFont.Weight.Bold))
        t_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; border: none; background: transparent;")
        tlay.addWidget(t_lbl)
        self._tool_checks: dict[str, QCheckBox] = {}
        for key, label in _UI_PRESETS:
            cb = QCheckBox(label)
            cb.setObjectName(f"add_tool_{key}")
            cb.setChecked(key == "basic")
            cb.setFont(hud_font(7))
            cb.setStyleSheet(f"QCheckBox {{ color: {C.TEXT}; background: transparent; border: none; }}")
            self._tool_checks[key] = cb
            tlay.addWidget(cb)
        tlay.addStretch(1)
        alay.addWidget(self._tools_row)
        self._role_combo.currentTextChanged.connect(
            lambda txt: self._tools_row.setVisible(txt.lower() != "trusted")
        )

        self._notes_in = QLineEdit()
        self._notes_in.setPlaceholderText("Optional context note (e.g. Backend engineer on Project X)")
        self._notes_in.setFixedHeight(28)
        self._notes_in.setFont(hud_font(8))
        self._notes_in.setStyleSheet(
            f"QLineEdit {{ background: {C.DARK}; color: {C.TEXT}; "
            f"border: 1px solid {C.BORDER}; padding: 2px 8px; }}"
        )
        alay.addWidget(self._notes_in)

        self._add_btn = QPushButton("ADD PERSON")
        self._add_btn.setFixedHeight(30)
        self._add_btn.setFont(hud_font(8, QFont.Weight.Bold))
        self._add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_btn.setStyleSheet(btn_css("primary", align="center"))
        self._add_btn.clicked.connect(self._on_add)
        alay.addWidget(self._add_btn)
        lay.addWidget(add_box)

        self._feedback_lbl = make_selectable(QLabel(""))
        self._feedback_lbl.setWordWrap(True)
        self._feedback_lbl.setFont(hud_font(8))
        self._feedback_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        lay.addWidget(self._feedback_lbl)

        bottom = QHBoxLayout()
        bottom.addStretch()
        self._close_btn = QPushButton("CLOSE")
        self._close_btn.setFixedHeight(32)
        self._close_btn.setFont(hud_font(9))
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setStyleSheet(btn_css("dim", align="center"))
        self._close_btn.clicked.connect(self._do_close)
        bottom.addWidget(self._close_btn)
        lay.addLayout(bottom)

    def _set_feedback(self, text: str, color: str | None = None) -> None:
        self._feedback_lbl.setText(text)
        self._feedback_lbl.setStyleSheet(
            f"color: {color or C.TEXT_DIM}; background: transparent;"
        )

    def refresh(self) -> None:
        while self._list_lay.count():
            item = self._list_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        people = self._store.active_people()
        if not people:
            empty = QLabel("No recognized people enrolled yet.")
            empty.setFont(hud_font(8))
            empty.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
            self._list_lay.addWidget(empty)
        else:
            for rec in people:
                self._list_lay.addWidget(self._build_row(rec))
        self._list_lay.addStretch(1)

    def _build_row(self, rec: PersonRecord) -> QFrame:
        card = QFrame()
        card.setObjectName(f"person_row_{rec.person_id}")
        card.setStyleSheet(
            f"QFrame {{ background: {C.DARK}; border: 1px solid {C.BORDER}; }}"
        )
        v = QVBoxLayout(card)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        face_mark = "✓" if rec.face is not None else "—"
        voice_mark = "✓" if rec.voice is not None else "—"
        info = make_selectable(QLabel(
            f"{rec.name}  [{rec.role.value.upper()}]  "
            f"Face {face_mark}  Voice {voice_mark}  ·  {_expiry_label(rec)}"
        ))
        info.setFont(hud_font(8, QFont.Weight.Bold))
        info.setStyleSheet(f"color: {C.TEXT}; border: none; background: transparent;")
        top.addWidget(info, 1)
        v.addLayout(top)

        if rec.notes:
            note_lbl = make_selectable(QLabel(rec.notes))
            note_lbl.setWordWrap(True)
            note_lbl.setFont(hud_font(7))
            note_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; border: none; background: transparent;")
            v.addWidget(note_lbl)

        is_owner = rec.person_id == OWNER_ID
        if not is_owner and rec.face is None and rec.voice is None:
            warn_lbl = QLabel("⚠ Enroll Face or Voice so JARVIS can recognize them")
            warn_lbl.setFont(hud_font(7))
            warn_lbl.setStyleSheet(f"color: {C.AMB}; border: none; background: transparent;")
            v.addWidget(warn_lbl)

        if not is_owner and rec.role == Role.GUEST:
            tools_lbl = QLabel(f"Tools: {_tools_summary(rec)}")
            tools_lbl.setObjectName(f"tools_lbl_{rec.person_id}")
            tools_lbl.setFont(hud_font(7))
            tools_lbl.setStyleSheet(f"color: {C.TEXT_DIM}; border: none; background: transparent;")
            v.addWidget(tools_lbl)

        btns = QHBoxLayout()
        btns.setSpacing(5)

        role_btn = QPushButton("TOGGLE ROLE" if not is_owner else "OWNER")
        role_btn.setObjectName(f"role_btn_{rec.person_id}")
        role_btn.setFixedHeight(24)
        role_btn.setFont(hud_font(7, QFont.Weight.Bold))
        role_btn.setEnabled(not is_owner)
        role_btn.setStyleSheet(btn_css("dim", align="center"))
        if not is_owner:
            role_btn.clicked.connect(lambda _=False, r=rec: self._on_toggle_role(r))
        btns.addWidget(role_btn)

        if not is_owner and rec.role == Role.GUEST:
            tools_btn = QPushButton("TOOLS")
            tools_btn.setObjectName(f"tools_btn_{rec.person_id}")
            tools_btn.setFixedHeight(24)
            tools_btn.setFont(hud_font(7, QFont.Weight.Bold))
            tools_btn.setStyleSheet(btn_css("dim", align="center"))
            tools_btn.clicked.connect(
                lambda _=False, pid=rec.person_id: self._on_toggle_tools_panel(pid)
            )
            btns.addWidget(tools_btn)

        face_btn = QPushButton("FACE")
        face_btn.setObjectName(f"face_btn_{rec.person_id}")
        face_btn.setFixedHeight(24)
        face_btn.setFont(hud_font(7, QFont.Weight.Bold))
        face_btn.setStyleSheet(btn_css("dim", align="center"))
        face_btn.clicked.connect(lambda _=False, r=rec: self._on_face_enroll(r))
        btns.addWidget(face_btn)

        voice_btn = QPushButton("VOICE")
        voice_btn.setObjectName(f"voice_btn_{rec.person_id}")
        voice_btn.setFixedHeight(24)
        voice_btn.setFont(hud_font(7, QFont.Weight.Bold))
        voice_btn.setStyleSheet(btn_css("dim", align="center"))
        voice_btn.clicked.connect(lambda _=False, r=rec: self._on_voice_enroll(r))
        btns.addWidget(voice_btn)

        btns.addStretch(1)

        armed = self._remove_armed == rec.person_id
        rm_btn = QPushButton("CONFIRM REMOVE" if armed else "REMOVE")
        rm_btn.setObjectName(f"remove_btn_{rec.person_id}")
        rm_btn.setFixedHeight(24)
        rm_btn.setFont(hud_font(7, QFont.Weight.Bold))
        rm_btn.setEnabled(not is_owner)
        rm_btn.setStyleSheet(
            f"QPushButton {{ background: {C.PANEL2}; color: {C.RED}; "
            f"border: 1px solid {C.RED}; padding: 0 6px; }}"
            if armed
            else btn_css("dim", align="center")
        )
        if not is_owner:
            rm_btn.clicked.connect(lambda _=False, pid=rec.person_id: self._on_remove(pid))
        btns.addWidget(rm_btn)

        v.addLayout(btns)

        if not is_owner and rec.role == Role.GUEST and self._tools_open_id == rec.person_id:
            editor = QWidget()
            editor.setStyleSheet("background: transparent; border: none;")
            elay = QHBoxLayout(editor)
            elay.setContentsMargins(0, 4, 0, 0)
            elay.setSpacing(6)
            current = (
                frozenset(rec.allowed_tools)
                if rec.allowed_tools is not None
                else GUEST_TOOL_PRESETS["basic"]
            )
            checks: dict[str, QCheckBox] = {}
            for key, label in _UI_PRESETS:
                cb = QCheckBox(label)
                cb.setObjectName(f"tool_chk_{rec.person_id}_{key}")
                cb.setChecked(GUEST_TOOL_PRESETS[key].issubset(current))
                cb.setFont(hud_font(7))
                cb.setStyleSheet(f"QCheckBox {{ color: {C.TEXT}; background: transparent; border: none; }}")
                checks[key] = cb
                elay.addWidget(cb)
            save_btn = QPushButton("SAVE")
            save_btn.setObjectName(f"save_tools_btn_{rec.person_id}")
            save_btn.setFixedHeight(22)
            save_btn.setFont(hud_font(7, QFont.Weight.Bold))
            save_btn.setStyleSheet(btn_css("primary", align="center"))
            save_btn.clicked.connect(
                lambda _=False, pid=rec.person_id, ch=checks: self._on_save_tools(pid, ch)
            )
            elay.addWidget(save_btn)
            elay.addStretch(1)
            v.addWidget(editor)

        return card

    def _on_toggle_tools_panel(self, person_id: str) -> None:
        self._remove_armed = None
        self._tools_open_id = None if self._tools_open_id == person_id else person_id
        self.refresh()

    def _on_save_tools(self, person_id: str, checks: dict[str, QCheckBox]) -> None:
        selected = [key for key, cb in checks.items() if cb.isChecked()]
        resolved = resolve_guest_tools(selected) if selected else ()
        self._store.set_allowed_tools(person_id, resolved)
        self._tools_open_id = None
        self._set_feedback("Guest tool permissions saved.", C.GREEN)
        self.refresh()

    def _on_add(self) -> None:
        self._remove_armed = None
        name = self._name_in.text().strip()
        if not name:
            self._set_feedback("Enter a name first.", C.AMB)
            return
        if name.lower() == OWNER_ID:
            self._set_feedback("Cannot add another owner.", C.RED)
            return
        role = Role.TRUSTED if self._role_combo.currentText().lower() == "trusted" else Role.GUEST
        dur = self._dur_combo.currentText().lower()
        if dur == "1h":
            expires_at = time.time() + _HOUR_SECONDS
        elif dur == "4h":
            expires_at = time.time() + 4.0 * _HOUR_SECONDS
        elif dur == "24h":
            expires_at = time.time() + _DAY_SECONDS
        else:
            expires_at = None
        session_only = dur == "session"
        allowed_tools = None
        if role == Role.GUEST:
            selected = [key for key, cb in self._tool_checks.items() if cb.isChecked()]
            if selected != ["basic"]:
                allowed_tools = resolve_guest_tools(selected) if selected else ()
        notes = self._notes_in.text().strip()
        rec = self._store.upsert_person(
            name,
            role,
            expires_at=expires_at,
            session_only=session_only,
            notes=notes,
            allowed_tools=allowed_tools,
        )
        self._name_in.clear()
        self._notes_in.clear()
        for key, cb in self._tool_checks.items():
            cb.setChecked(key == "basic")
        self._set_feedback(f"Added {rec.name} ({rec.role.value}). Enroll face/voice below.", C.GREEN)
        self.refresh()

    def _on_toggle_role(self, rec: PersonRecord) -> None:
        if rec.person_id == OWNER_ID:
            return
        self._remove_armed = None
        new_role = Role.TRUSTED if rec.role == Role.GUEST else Role.GUEST
        self._store.set_role(rec.person_id, new_role)
        self._set_feedback(f"Updated {rec.name} to {new_role.value}.", C.PRI)
        self.refresh()

    def _on_face_enroll(self, rec: PersonRecord) -> None:
        self._remove_armed = None
        if callable(self._face_cb):
            self._face_cb(rec)
            self._set_feedback(f"Started face enrollment for {rec.name}.", C.PRI)

    def _on_voice_enroll(self, rec: PersonRecord) -> None:
        self._remove_armed = None
        if callable(self._voice_cb):
            self._voice_cb(rec)
            self._set_feedback(f"Opening voice enrollment for {rec.name}.", C.PRI)

    def _on_remove(self, person_id: str) -> None:
        if person_id == OWNER_ID:
            return
        if self._remove_armed != person_id:
            self._remove_armed = person_id
            self._set_feedback("Click CONFIRM REMOVE again to delete this person.", C.AMB)
            self.refresh()
            return
        self._remove_armed = None
        self._store.remove_person(person_id)
        self._set_feedback("Person removed.", C.TEXT_MED)
        self.refresh()

    def _do_close(self) -> None:
        self._remove_armed = None
        was_visible = self.isVisible()
        self.hide()
        if not was_visible:
            self.closed.emit()

    def hideEvent(self, e) -> None:
        self._remove_armed = None
        super().hideEvent(e)
        self.closed.emit()


_framed(PeopleOverlay)
