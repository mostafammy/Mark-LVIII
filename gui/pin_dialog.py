"""gui/pin_dialog.py — Owner UNLOCK PIN gate helpers and Qt verification dialog."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from core import inputlock
from core.security.person_store import Role
from gui.style import btn_css, hud_font, make_selectable
from gui.theme import C


def needs_owner_pin(person_store, identity_ctx, voice_lock_active: bool) -> bool:
    """True when a PIN is set and non-owner profiles exist or a non-owner is active."""
    if not inputlock.has_pin():
        return False
    has_non_owner = False
    if person_store is not None:
        try:
            has_non_owner = bool(person_store.has_non_owner())
        except Exception:
            has_non_owner = False
    is_non_owner_active = False
    if identity_ctx is not None:
        try:
            eff = identity_ctx.effective_identity(bool(voice_lock_active))
            is_non_owner_active = eff.role != Role.OWNER
        except Exception:
            is_non_owner_active = False
    return has_non_owner or is_non_owner_active


class OwnerPinDialog(QDialog):
    """Modal Qt dialog verifying the owner's UNLOCK PIN without releasing locks."""

    def __init__(self, parent=None, title: str = "OWNER PIN REQUIRED") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setFixedWidth(340)
        self.setStyleSheet(
            f"QDialog {{ background: {C.BG}; border: 1px solid {C.BORDER_B}; }}"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        hdr = QLabel(title)
        hdr.setFont(hud_font(10, QFont.Weight.Bold))
        hdr.setStyleSheet(f"color: {C.PRI}; background: transparent;")
        lay.addWidget(hdr)

        desc = make_selectable(QLabel("Enter your UNLOCK PIN to change security settings or manage people."))
        desc.setWordWrap(True)
        desc.setFont(hud_font(8))
        desc.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        lay.addWidget(desc)

        self._input = QLineEdit()
        self._input.setEchoMode(QLineEdit.EchoMode.Password)
        self._input.setPlaceholderText("UNLOCK PIN")
        self._input.setFixedHeight(32)
        self._input.setFont(hud_font(10))
        self._input.setStyleSheet(
            f"QLineEdit {{ background: {C.DARK}; color: {C.WHITE}; "
            f"border: 1px solid {C.BORDER}; padding: 4px 8px; }}"
            f"QLineEdit:focus {{ border-color: {C.PRI}; }}"
        )
        self._input.returnPressed.connect(self._verify)
        lay.addWidget(self._input)

        self._err = make_selectable(QLabel(""))
        self._err.setWordWrap(True)
        self._err.setFont(hud_font(8))
        self._err.setStyleSheet(f"color: {C.RED}; background: transparent;")
        lay.addWidget(self._err)

        row = QHBoxLayout()
        row.setSpacing(8)
        ok_btn = QPushButton("VERIFY")
        ok_btn.setFixedHeight(32)
        ok_btn.setFont(hud_font(9, QFont.Weight.Bold))
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ok_btn.setStyleSheet(btn_css("primary", align="center"))
        ok_btn.clicked.connect(self._verify)
        row.addWidget(ok_btn, 1)

        cancel_btn = QPushButton("CANCEL")
        cancel_btn.setFixedHeight(32)
        cancel_btn.setFont(hud_font(9))
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet(btn_css("dim", align="center"))
        cancel_btn.clicked.connect(self.reject)
        row.addWidget(cancel_btn)
        lay.addLayout(row)

    def _verify(self) -> None:
        ok, wait = inputlock.verify_pin(self._input.text())
        if ok:
            self.accept()
            return
        if wait > 0:
            self._err.setText(f"Too many wrong tries — wait {wait}s and try again.")
        else:
            self._err.setText("Incorrect PIN.")
        self._input.selectAll()
        self._input.setFocus()


def prompt_owner_pin(parent=None) -> bool:
    """Prompt the user for the owner's UNLOCK PIN on the Qt main thread."""
    dlg = OwnerPinDialog(parent=parent)
    return dlg.exec() == QDialog.DialogCode.Accepted
