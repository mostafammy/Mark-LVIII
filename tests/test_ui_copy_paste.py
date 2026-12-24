"""Tests for copy-and-paste, selection preservation, menus, and header layout in the JARVIS UI."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtGui import QKeyEvent, QPalette, QTextCursor
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit, QWidget

from gui.look import LOOK
from gui.overlays import MemoryOverlay, RemoteKeyOverlay
from gui.style import make_selectable, menu_css
from gui.theme import (
    C,
    DEFAULT_UI_COLOR,
    apply_selection_palette,
    apply_ui_accent,
    current_palette,
    retheme_all_widgets,
)
from gui.widgets import (
    CommandInput,
    DataRow,
    HoloPanel,
    IconButton,
    LogWidget,
    RoutineRow,
    SelectableTextEdit,
    TaskRow,
)
from gui.window import MainWindow


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class CopyPasteWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _ensure_qapp()

    def setUp(self) -> None:
        self.app.clipboard().clear()
        apply_ui_accent(DEFAULT_UI_COLOR)
        apply_selection_palette(self.app)

    def test_selectable_text_edit_style_and_copy(self) -> None:
        w = SelectableTextEdit()
        ss = w.styleSheet()
        self.assertIn(f"selection-background-color: {C.PRI_DIM}", ss)
        self.assertIn(f"selection-color: {C.WHITE}", ss)

        w.setPlainText("Alpha\nBeta\nGamma")
        self.assertEqual(w.copy_selected_or_all(), "Alpha\nBeta\nGamma")
        self.assertEqual(self.app.clipboard().text(), "Alpha\nBeta\nGamma")

        cur = w.textCursor()
        cur.setPosition(0)
        cur.setPosition(10, QTextCursor.MoveMode.KeepAnchor)
        w.setTextCursor(cur)
        self.assertEqual(w.selected_plain_text(), "Alpha\nBeta")
        self.assertEqual(w.copy_selected_or_all(), "Alpha\nBeta")
        self.assertEqual(self.app.clipboard().text(), "Alpha\nBeta")

        sent: list[str] = []
        w.send_to_input.connect(sent.append)
        w.send_to_input.emit(w.selected_plain_text())
        self.assertEqual(sent, ["Alpha\nBeta"])

    def test_log_widget_preserves_selection_during_typing(self) -> None:
        log = LogWidget()
        log.append_log("You: Hello JARVIS world")
        while log._pos < len(log._text) or log._queue:
            if log._pos < len(log._text):
                log._step()
            else:
                log._next()
        log._tmr.stop()
        log._typing = False

        full = log.toPlainText()
        start = full.index("Hello JARVIS")
        end = start + len("Hello JARVIS")
        cur = log.textCursor()
        cur.setPosition(start)
        cur.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        log.setTextCursor(cur)

        # Now enqueue a new message and type several characters
        log._enqueue("JARVIS: Incoming reply while selecting")
        for _ in range(15):
            log._step()
        log._tmr.stop()

        self.assertEqual(log.textCursor().anchor(), start)
        self.assertEqual(log.textCursor().position(), end)
        self.assertEqual(log.selected_plain_text(), "Hello JARVIS")

        # Copy copies the selection, not the whole log
        copied = log.copy_selected_or_all()
        self.assertEqual(copied, "Hello JARVIS")
        self.assertEqual(self.app.clipboard().text(), "Hello JARVIS")

        # Clearing selection copies full log
        c2 = log.textCursor()
        c2.clearSelection()
        log.setTextCursor(c2)
        all_txt = log.copy_selected_or_all()
        self.assertIn("Hello JARVIS world", all_txt)
        self.assertIn("Incoming reply", all_txt)

    def test_command_input_multiline_paste_and_shortcut(self) -> None:
        inp = CommandInput()
        self.assertEqual(
            CommandInput.normalize_paste_text("first line\n  second line  \r\nthird"),
            "first line second line third",
        )
        self.assertEqual(CommandInput.normalize_paste_text("a  b"), "a  b")

        self.app.clipboard().setText("hello\nworld\nfrom clip")
        inp.paste()
        self.assertEqual(inp.text(), "hello world from clip")

        inp.clear()
        ev = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_V,
            Qt.KeyboardModifier.ControlModifier,
            "v",
        )
        QApplication.sendEvent(inp, ev)
        self.assertEqual(inp.text(), "hello world from clip")

    def test_make_selectable_flags_and_copy(self) -> None:
        lbl = make_selectable(QLabel("Copy this value"))
        flags = lbl.textInteractionFlags()
        self.assertTrue(bool(flags & Qt.TextInteractionFlag.TextSelectableByMouse))
        self.assertFalse(bool(flags & Qt.TextInteractionFlag.TextSelectableByKeyboard))

        lbl.setSelection(5, 4)
        ev = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_C,
            Qt.KeyboardModifier.ControlModifier,
            "c",
        )
        QApplication.sendEvent(lbl, ev)
        self.assertEqual(self.app.clipboard().text(), "this")

    def test_apply_selection_palette_and_retheme(self) -> None:
        old = current_palette()
        apply_ui_accent("#ff5500")
        new = current_palette()
        holder = QWidget()
        holder.setStyleSheet(
            f"QMenu {{ background: {old['DARK']}; color: {old['TEXT']}; }}"
        )
        retheme_all_widgets(old, new)

        pal = self.app.palette()
        self.assertEqual(
            pal.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight).name().lower(),
            C.PRI_DIM.lower(),
        )
        self.assertEqual(
            pal.color(QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText).name().lower(),
            C.WHITE.lower(),
        )
        self.assertIn(new["DARK"].lower(), holder.styleSheet().lower())

    def test_holo_panel_right_side_header_placement(self) -> None:
        panel = HoloPanel("COMMUNICATIONS", "LOG")
        panel.set_side("right", 6)
        panel.resize(340, 200)
        btn = IconButton("copy", 20)
        panel.add_header_widget(btn)

        old_mode = LOOK.get("panels", "hud")
        try:
            LOOK["panels"] = "hud"
            panel._place_header()
            self.assertLess(btn.x(), panel.width() / 2)

            LOOK["panels"] = "classic"
            panel._place_header()
            self.assertGreater(btn.x(), panel.width() / 2)
        finally:
            LOOK["panels"] = old_mode

    def test_painted_rows_expose_copy_helpers_safely(self) -> None:
        # Ensure contextMenuEvent exists and is wired with menu_css
        for cls in (DataRow, TaskRow, RoutineRow):
            self.assertIn("contextMenuEvent", cls.__dict__)
        self.assertIn(C.PRI_DIM, menu_css())

    def test_overlay_labels_are_selectable(self) -> None:
        rk = RemoteKeyOverlay("http://localhost:8000", "123456")
        self.assertTrue(
            bool(rk._key_lbl.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
        )
        self.assertTrue(
            bool(rk._url_lbl.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
        )
        self.assertFalse(
            bool(rk._qr_label.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
        )

        rows = [{"category": "prefs", "key": "favorite_color", "value": "cyan", "updated": "today"}]
        with patch("memory.memory_manager.all_entries_for_ui", return_value=rows):
            mem = MemoryOverlay()
        labels = [
            lb for lb in mem.findChildren(QLabel)
            if "favorite color" in lb.text() or "cyan" in lb.text()
        ]
        self.assertTrue(labels)
        for lb in labels:
            self.assertTrue(
                bool(lb.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
            )

    def test_mainwindow_copy_paste_and_code_job_selection(self) -> None:
        with (
            patch.object(MainWindow, "_check_config", return_value=True),
            patch.object(MainWindow, "_warm_wake_state", return_value=None),
            patch.object(MainWindow, "_start_boot", return_value=None),
            patch("gui.window.QApplication.clipboard", return_value=self.app.clipboard()),
        ):
            win = MainWindow("")
            try:
                self.assertTrue(
                    bool(win._quiz_q_lbl.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
                )
                self.assertTrue(
                    bool(win._quiz_note_lbl.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
                )
                self.assertTrue(
                    bool(win._file_hint.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
                )
                self.assertFalse(
                    bool(win._cam_live_lbl.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)
                )
                self.assertIn("QMenu", win.styleSheet())

                # Copy content via button slot
                win._show_content("BRIEFING", "Test briefing text")
                win._copy_content()
                self.assertEqual(self.app.clipboard().text(), "Test briefing text")

                # Copy log via button slot
                win._log.setPlainText("JARVIS: Test log output")
                win._copy_log()
                self.assertEqual(self.app.clipboard().text(), "JARVIS: Test log output")

                # Paste button & MainWindow keyPressEvent route Paste to _input
                self.app.clipboard().setText("line one\nline two")
                win._paste_btn.click()
                self.assertEqual(win._input.text(), "line one line two")

                win._input.clear()
                ev = QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_V,
                    Qt.KeyboardModifier.ControlModifier,
                    "v",
                )
                QApplication.sendEvent(win._log, ev)
                self.assertEqual(win._input.text(), "line one line two")

                # Paste directly to an editable QLineEdit must NOT go to win._input
                other = QLineEdit(win.centralWidget())
                win._input.clear()
                self.app.clipboard().setText("other field text")
                ev2 = QKeyEvent(
                    QEvent.Type.KeyPress,
                    Qt.Key.Key_V,
                    Qt.KeyboardModifier.ControlModifier,
                    "v",
                )
                QApplication.sendEvent(other, ev2)
                self.assertEqual(other.text(), "other field text")
                self.assertEqual(win._input.text(), "")

                # _show_code_job preserves selection across identical and updated renders
                job = {
                    "folder": "proj",
                    "model": "gemini",
                    "status": "writing",
                    "request": "Add copy paste",
                    "summary": "Updating widgets",
                    "files": {"gui/widgets.py": {"state": "writing", "action": "edit", "what": "helpers"}},
                    "steps": [(1.0, "Reading files")],
                }
                win._show_code_job(job)
                plain = win._content_display.toPlainText()
                idx = plain.index("Add copy paste")
                cur = win._content_display.textCursor()
                cur.setPosition(idx)
                cur.setPosition(idx + len("Add copy paste"), QTextCursor.MoveMode.KeepAnchor)
                win._content_display.setTextCursor(cur)

                # Identical payload keeps selection
                win._show_code_job(dict(job))
                self.assertEqual(win._content_display.selected_plain_text(), "Add copy paste")

                # Updated payload keeps selection clamped
                job2 = dict(job)
                job2["steps"] = [(1.0, "Reading files"), (2.0, "Editing widgets")]
                win._show_code_job(job2)
                self.assertEqual(win._content_display.selected_plain_text(), "Add copy paste")

                # Live retheme updates MainWindow QMenu stylesheet
                old = current_palette()
                apply_ui_accent("#22cc66")
                retheme_all_widgets(old, current_palette())
                self.assertIn(C.DARK.lower(), win.styleSheet().lower())
            finally:
                if hasattr(win, "_cursor_glow") and win._cursor_glow is not None:
                    win._cursor_glow.shutdown()
                win.close()


if __name__ == "__main__":
    unittest.main()
