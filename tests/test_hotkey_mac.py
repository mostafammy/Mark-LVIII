from __future__ import annotations

import sys
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

from core import hotkey


def _make_fake_quartz(key_state_fn):
    return types.SimpleNamespace(
        kCGEventSourceStateCombinedSessionState=0,
        CGEventSourceKeyState=key_state_fn,
    )


class HotkeyMacTests(unittest.TestCase):
    def test_darwin_global_ptt_reports_global_scope_when_trusted(self) -> None:
        pressed_keys: set[int] = set()
        seen_sources: list[int] = []
        events: list[bool] = []
        pressed_evt = threading.Event()
        released_evt = threading.Event()

        def fake_key_state(source: int, keycode: int) -> bool:
            seen_sources.append(source)
            return keycode in pressed_keys

        def on_change(held: bool) -> None:
            events.append(held)
            if held:
                pressed_evt.set()
            else:
                released_evt.set()

        fake_quartz = _make_fake_quartz(fake_key_state)
        ptt = hotkey.PushToTalk(on_change)

        with (
            patch.dict(sys.modules, {"Quartz": fake_quartz}),
            patch.object(hotkey, "_OS", "Darwin"),
            patch.object(hotkey, "_mac_ax_trusted", return_value=True),
        ):
            try:
                scope = ptt.start()
                self.assertEqual(scope, "global")
                self.assertEqual(ptt.scope, "global")

                # Hold right-ctrl (62) + space (49); debounce should trigger True.
                pressed_keys.update({62, 49})
                self.assertTrue(
                    pressed_evt.wait(timeout=1.5),
                    "expected on_change(True) after debounce while chord held",
                )
                self.assertTrue(ptt.held)

                # Release ctrl; should emit False.
                pressed_keys.discard(62)
                self.assertTrue(
                    released_evt.wait(timeout=1.5),
                    "expected on_change(False) when chord released",
                )
                self.assertFalse(ptt.held)
            finally:
                ptt.stop()

        self.assertEqual(events, [True, False])
        self.assertTrue(seen_sources)
        self.assertTrue(all(src == 0 for src in seen_sources))

    def test_darwin_falls_back_to_window_scope_when_ax_untrusted(self) -> None:
        events: list[bool] = []
        fake_key_state = MagicMock(return_value=False)
        fake_quartz = _make_fake_quartz(fake_key_state)
        ptt = hotkey.PushToTalk(events.append)

        with (
            patch.dict(sys.modules, {"Quartz": fake_quartz}),
            patch.object(hotkey, "_OS", "Darwin"),
            patch.object(hotkey, "_mac_ax_trusted", return_value=False),
        ):
            try:
                scope = ptt.start()
                self.assertEqual(scope, "window")
                self.assertEqual(ptt.scope, "window")
                self.assertIsNone(ptt._thread)
            finally:
                ptt.stop()

        fake_key_state.assert_not_called()
        self.assertEqual(events, [])

    def test_darwin_falls_back_to_window_scope_when_quartz_missing(self) -> None:
        ptt = hotkey.PushToTalk(lambda _held: None)

        with (
            patch.dict(sys.modules, {"Quartz": None}),
            patch.object(hotkey, "_OS", "Darwin"),
            patch.object(hotkey, "_mac_ax_trusted", return_value=True),
        ):
            try:
                scope = ptt.start()
                self.assertEqual(scope, "window")
                self.assertEqual(ptt.scope, "window")
            finally:
                ptt.stop()

    def test_darwin_unsupported_chord_falls_back_to_window_scope(self) -> None:
        fake_quartz = _make_fake_quartz(lambda _src, _kc: False)
        ptt = hotkey.PushToTalk(lambda _held: None, chord=("ctrl", "insert"))

        with (
            patch.dict(sys.modules, {"Quartz": fake_quartz}),
            patch.object(hotkey, "_OS", "Darwin"),
            patch.object(hotkey, "_mac_ax_trusted", return_value=True),
        ):
            try:
                scope = ptt.start()
                self.assertEqual(scope, "window")
                self.assertEqual(ptt.scope, "window")
            finally:
                ptt.stop()

    def test_darwin_quartz_error_in_poll_loop_degrades_to_window(self) -> None:
        released_evt = threading.Event()
        events: list[bool] = []
        call_count = 0

        def flaky_key_state(_src: int, _kc: int) -> bool:
            nonlocal call_count
            call_count += 1
            if call_count <= 8:
                return True
            raise RuntimeError("session disconnected")

        def on_change(held: bool) -> None:
            events.append(held)
            if not held:
                released_evt.set()

        fake_quartz = _make_fake_quartz(flaky_key_state)
        ptt = hotkey.PushToTalk(on_change, chord=("f8",))

        with (
            patch.dict(sys.modules, {"Quartz": fake_quartz}),
            patch.object(hotkey, "_OS", "Darwin"),
            patch.object(hotkey, "_mac_ax_trusted", return_value=True),
            patch.object(hotkey, "_POLL_HZ", 200.0),
            patch.object(hotkey, "_DEBOUNCE_S", 0.005),
        ):
            try:
                self.assertEqual(ptt.start(), "global")
                self.assertTrue(released_evt.wait(timeout=1.5))
                if ptt._thread is not None:
                    ptt._thread.join(timeout=1.0)
                self.assertEqual(ptt.scope, "window")
                self.assertFalse(ptt.held)
            finally:
                ptt.stop()

        self.assertEqual(events, [True, False])

    def test_linux_keeps_window_scope(self) -> None:
        ptt = hotkey.PushToTalk(lambda _held: None)
        with patch.object(hotkey, "_OS", "Linux"):
            try:
                self.assertEqual(ptt.start(), "window")
                self.assertEqual(ptt.scope, "window")
            finally:
                ptt.stop()

    def test_windows_global_ptt_preserved(self) -> None:
        pressed_vks: set[int] = set()
        events: list[bool] = []
        pressed_evt = threading.Event()
        released_evt = threading.Event()

        def fake_get_async_key_state(vk: int) -> int:
            return 0x8000 if vk in pressed_vks else 0

        def on_change(held: bool) -> None:
            events.append(held)
            if held:
                pressed_evt.set()
            else:
                released_evt.set()

        fake_user32 = MagicMock()
        fake_user32.GetAsyncKeyState.side_effect = fake_get_async_key_state
        fake_windll = types.SimpleNamespace(user32=fake_user32)
        ptt = hotkey.PushToTalk(on_change)

        with (
            patch.object(hotkey, "_OS", "Windows"),
            patch("ctypes.windll", fake_windll, create=True),
        ):
            try:
                self.assertEqual(ptt.start(), "global")
                pressed_vks.update({0x11, 0x20})
                self.assertTrue(pressed_evt.wait(timeout=1.5))
                pressed_vks.clear()
                self.assertTrue(released_evt.wait(timeout=1.5))
            finally:
                ptt.stop()

        self.assertEqual(events, [True, False])

    def test_mac_ax_trusted_queries_application_services(self) -> None:
        fake_ax = MagicMock()
        fake_ax.AXIsProcessTrusted.return_value = True
        with patch("ctypes.CDLL", return_value=fake_ax) as mock_cdll:
            self.assertTrue(hotkey._mac_ax_trusted())
        mock_cdll.assert_called_once_with(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        fake_ax.AXIsProcessTrusted.assert_called_once_with()

        fake_ax.AXIsProcessTrusted.return_value = False
        with patch("ctypes.CDLL", return_value=fake_ax):
            self.assertFalse(hotkey._mac_ax_trusted())


if __name__ == "__main__":
    unittest.main()
