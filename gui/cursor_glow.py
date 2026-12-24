"""gui/cursor_glow.py — Click-through cursor glow overlay for JARVIS.

Shows a subtle accent glow around the OS cursor whenever JARVIS is active
(awake and unmuted) and shifts to a stronger pulsing ring while JARVIS is
seeing or acting on the screen. Lives strictly on the Qt main thread.
"""
from __future__ import annotations

import math
import sys
import time

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QCursor, QPainter, QPen, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget

from gui.look import LOOK
from gui.style import blend
from gui.theme import C

OVERLAY_TITLE = "__jarvis_cursor_glow__"
_SIZE = 128
_INACTIVE_STATES = frozenset({"", "MUTED", "SLEEPING", "OFFLINE", "LOCKED", "ERROR"})


class CursorGlowOverlay(QWidget):
    """Frameless, non-activating, click-through halo centered on the OS cursor."""

    def __init__(self):
        super().__init__(None)
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if sys.platform != "darwin":
            # On macOS Qt.WindowType.Tool maps to an NSPanel that hides on app deactivate.
            flags |= Qt.WindowType.Tool
        self.setWindowFlags(flags)

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        self.setWindowTitle(OVERLAY_TITLE)
        self.setFixedSize(_SIZE, _SIZE)

        self._app_state: str = "OFFLINE"
        self._screen_active_count: int = 0
        self._screen_hold_until: float = 0.0
        self._alpha: float = 0.0
        self._screen_mix: float = 0.0
        self._phase: float = 0.0
        self._last_tick: float = time.monotonic()
        self._last_pos: tuple[int, int] | None = None
        self._registered_wid: int = 0
        self._native_configured: bool = False
        self._shutting_down: bool = False

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def effective_mode(self, now: float | None = None) -> str:
        """Return 'off', 'active', or 'screen' for the current state and look."""
        if (
            self._shutting_down
            or not bool(LOOK.get("cursor_glow", True))
            or LOOK.glow <= 0.01
        ):
            return "off"
        now = time.monotonic() if now is None else now
        if self._screen_active_count > 0 or now < self._screen_hold_until:
            return "screen"
        if self._app_state.upper() not in _INACTIVE_STATES:
            return "active"
        return "off"

    def set_app_state(self, state: str) -> None:
        """Update the current assistant state (must run on Qt main thread)."""
        self._app_state = str(state or "").upper()
        self._sync_running()

    def set_screen_activity(self, active: bool, hold_seconds: float = 0.0) -> None:
        """Mark screen seeing/acting start or end with an optional hold window."""
        if active:
            self._screen_active_count += 1
        else:
            self._screen_active_count = max(0, self._screen_active_count - 1)
        if hold_seconds > 0:
            self._screen_hold_until = max(
                self._screen_hold_until,
                time.monotonic() + float(hold_seconds),
            )
        self._sync_running()

    def refresh_look(self) -> None:
        """Apply updated appearance settings (toggle, glow level, accent, motion)."""
        self._sync_running()
        if self.isVisible():
            self.update()

    def shutdown(self) -> None:
        """Stop animation, hide overlay, and unregister from screenview."""
        self._shutting_down = True
        self._timer.stop()
        try:
            from core import screenview
            screenview.unregister_overlay_window(
                wid=self._registered_wid,
                title=OVERLAY_TITLE,
            )
        except Exception:
            pass
        self._registered_wid = 0
        self.hide()

    def _move_to_cursor(self) -> None:
        pt = QCursor.pos()
        x = int(pt.x()) - self.width() // 2
        y = int(pt.y()) - self.height() // 2
        if (x, y) != self._last_pos:
            self._last_pos = (x, y)
            self.move(x, y)

    def _sync_running(self) -> None:
        mode = self.effective_mode()
        if mode != "off":
            self._move_to_cursor()
            if not self.isVisible():
                self.show()
            if not self._native_configured:
                self._configure_native_window()
            if not self._timer.isActive():
                self._last_tick = time.monotonic()
                self._timer.start()
        else:
            if self.isVisible() and self._alpha > 0.01 and not self._shutting_down:
                if not self._timer.isActive():
                    self._last_tick = time.monotonic()
                    self._timer.start()
            else:
                self._alpha = 0.0
                self._timer.stop()
                self.hide()

    def _tick(self) -> None:
        now = time.monotonic()
        dt = min(0.1, max(0.0, now - self._last_tick))
        self._last_tick = now

        mode = self.effective_mode(now)
        target_alpha = 0.0 if mode == "off" else 1.0
        rate = 10.0 if target_alpha > self._alpha else 8.0
        step = min(1.0, dt * rate)
        self._alpha += (target_alpha - self._alpha) * step

        target_mix = 1.0 if mode == "screen" else 0.0
        self._screen_mix += (target_mix - self._screen_mix) * min(1.0, dt * 10.0)

        if mode == "off" and self._alpha <= 0.01:
            self._alpha = 0.0
            self._timer.stop()
            self.hide()
            return

        self._phase = (
            self._phase + dt * LOOK.motion * (4.2 if self._screen_mix > 0.25 else 1.8)
        ) % (2.0 * math.pi * 100.0)
        self._move_to_cursor()
        self.update()

    def _configure_native_window(self) -> None:
        """Apply OS-specific click-through/capture-exclusion flags and register ID."""
        self._native_configured = True
        try:
            from core import screenview
            screenview.register_overlay_window(title=OVERLAY_TITLE)
        except Exception:
            screenview = None  # type: ignore[assignment]

        app = QApplication.instance()
        platform_name = app.platformName().lower() if app else ""
        try:
            wid = int(self.winId())
        except Exception:
            wid = 0

        try:
            if sys.platform == "darwin" and platform_name == "cocoa":
                # Guard against dummy winIds; passing a small integer to objc_object segfaults.
                if wid > 0xFFFF:
                    import AppKit
                    import objc

                    ns_view = objc.objc_object(c_void_p=wid)
                    ns_win = ns_view.window() if ns_view is not None else None
                    if ns_win is not None:
                        ns_win.setIgnoresMouseEvents_(True)
                        ns_win.setHidesOnDeactivate_(False)
                        ns_win.setOpaque_(False)
                        ns_win.setHasShadow_(False)
                        ns_win.setLevel_(AppKit.NSStatusWindowLevel)
                        ns_win.setCollectionBehavior_(
                            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                            | AppKit.NSWindowCollectionBehaviorStationary
                        )
                        ns_win.setSharingType_(AppKit.NSWindowSharingNone)
                        cg_wid = int(ns_win.windowNumber())
                        if cg_wid > 0 and screenview is not None:
                            self._registered_wid = cg_wid
                            screenview.register_overlay_window(
                                wid=cg_wid,
                                title=OVERLAY_TITLE,
                            )
            elif sys.platform == "win32" and platform_name == "windows" and wid > 0:
                import ctypes

                user32 = ctypes.WinDLL("user32")
                GWL_EXSTYLE = -20
                WS_EX_LAYERED = 0x00080000
                WS_EX_TRANSPARENT = 0x00000020
                WS_EX_TOOLWINDOW = 0x00000080
                WS_EX_NOACTIVATE = 0x08000000
                ex_style = user32.GetWindowLongW(wid, GWL_EXSTYLE)
                user32.SetWindowLongW(
                    wid,
                    GWL_EXSTYLE,
                    ex_style
                    | WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE,
                )
                WDA_EXCLUDEFROMCAPTURE = 0x00000011
                user32.SetWindowDisplayAffinity(wid, WDA_EXCLUDEFROMCAPTURE)
                if screenview is not None:
                    self._registered_wid = wid
                    screenview.register_overlay_window(wid=wid, title=OVERLAY_TITLE)
            elif wid > 0 and platform_name in ("xcb", "wayland") and screenview is not None:
                self._registered_wid = wid
                screenview.register_overlay_window(wid=wid, title=OVERLAY_TITLE)
        except Exception:
            pass

    def paintEvent(self, event) -> None:
        if self._alpha <= 0.01:
            return
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        alpha = self._alpha * max(0.0, min(1.35, LOOK.glow))
        if alpha <= 0.01:
            p.end()
            return

        base_col = blend(C.AMB, self._screen_mix * 0.55, base=C.PRI)
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        center = QPointF(cx, cy)

        breath = math.sin(self._phase) * (1.0 if LOOK.motion > 0 else 0.0)
        outer_r = (34.0 + breath * 2.5) + self._screen_mix * (14.0 + breath * 2.5)
        core_alpha = min(255, int((58.0 + self._screen_mix * 52.0) * alpha))

        c0 = QColor(base_col)
        c0.setAlpha(core_alpha)
        c1 = QColor(base_col)
        c1.setAlpha(int(core_alpha * 0.48))
        c2 = QColor(base_col)
        c2.setAlpha(int(core_alpha * 0.14))
        c3 = QColor(base_col)
        c3.setAlpha(0)

        grad = QRadialGradient(center, outer_r)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(0.42, c1)
        grad.setColorAt(0.78, c2)
        grad.setColorAt(1.0, c3)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(center, outer_r, outer_r)

        if self._screen_mix > 0.02:
            ring_col = QColor(base_col)
            ring_col.setAlpha(min(255, int(165 * alpha * self._screen_mix)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring_col, 1.5))
            inner_r = 18.0 + breath * 1.5
            p.drawEllipse(center, inner_r, inner_r)

            pulse_t = (self._phase / (2.0 * math.pi)) % 1.0 if LOOK.motion > 0 else 0.45
            pulse_r = 18.0 + pulse_t * 26.0
            pulse_col = QColor(base_col)
            pulse_col.setAlpha(min(255, int(150 * (1.0 - pulse_t) * alpha * self._screen_mix)))
            p.setPen(QPen(pulse_col, 1.4))
            p.drawEllipse(center, pulse_r, pulse_r)

        p.end()
