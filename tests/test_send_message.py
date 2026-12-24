"""Unit tests for actions.send_message macOS routing, disambiguation, and confirm gate."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import send_message as sm
from core import confirm
from core.contacts import Contact, ResolveResult


class _FakePlayer:
    def __init__(self) -> None:
        self.logs: list[str] = []
        self.spoken: list[str] = []
        self.spoke = threading.Event()

    def write_log(self, text: str) -> None:
        self.logs.append(text)

    def request_say(self, text: str) -> None:
        self.spoken.append(text)
        self.spoke.set()


class SendMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_show = confirm._show_cb
        self._orig_hide = confirm._hide_cb
        self._orig_log = confirm._log_cb
        confirm.withdraw("send_message")
        confirm.bind(None, None, None)

    def tearDown(self) -> None:
        confirm.withdraw("send_message")
        confirm.bind(self._orig_show, self._orig_hide, self._orig_log)

    def test_get_os_uses_platform_system_not_windows_default(self) -> None:
        with patch("platform.system", return_value="Darwin"), \
             patch("pathlib.Path.read_text", side_effect=FileNotFoundError("missing")):
            self.assertEqual(sm._get_os(), "mac")
        with patch("platform.system", return_value="Linux"):
            self.assertEqual(sm._get_os(), "linux")
        with patch("platform.system", return_value="Windows"):
            self.assertEqual(sm._get_os(), "windows")

    def test_ambiguous_contact_returns_ask_without_confirm_or_send(self) -> None:
        c1 = Contact(name="Alice Smith", phones=("+14155550101",), emails=())
        c2 = Contact(name="Alice Jones", phones=("+14155550102",), emails=())
        amb = ResolveResult(status="ambiguous", candidates=(c1, c2), detail="Multiple matches")

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=amb), \
             patch("core.confirm.request") as confirm_mock, \
             patch("core.messaging_mac.send_imessage") as imsg_mock, \
             patch("core.messaging_mac.send_whatsapp_mac") as wa_mock, \
             patch("core.messaging_mac.send_telegram_mac") as tg_mock:
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Hi", "platform": "iMessage"},
                player=_FakePlayer(),
            )

        self.assertTrue(res.startswith("status=ask action=send_message "), res)
        self.assertIn("Alice Smith", res)
        self.assertIn("Alice Jones", res)
        confirm_mock.assert_not_called()
        imsg_mock.assert_not_called()
        wa_mock.assert_not_called()
        tg_mock.assert_not_called()

    def test_outbound_message_requires_confirm_gate_by_default(self) -> None:
        contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        exact = ResolveResult(status="exact", contact=contact, candidates=(contact,))
        captured: dict = {}

        def _fake_confirm(**kwargs):
            captured.update(kwargs)
            return "[CONFIRMATION_PENDING] awaiting user"

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=exact), \
             patch("memory.config_manager.get_plugin_config", return_value={}), \
             patch("core.confirm.request", side_effect=_fake_confirm) as confirm_mock, \
             patch("core.messaging_mac.send_imessage") as imsg_mock:
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Meet at 5?", "platform": "iMessage"},
                player=_FakePlayer(),
            )

        confirm_mock.assert_called_once()
        self.assertEqual(captured["key"], "send_message")
        self.assertIn("iMessage", captured["title"])
        self.assertIn("Alice Smith", captured["title"])
        self.assertIn("Alice Smith", captured["detail"])
        self.assertIn("+14155550199", captured["detail"])
        self.assertIn("iMessage", captured["detail"])
        self.assertIn("Meet at 5?", captured["detail"])
        self.assertIn("CONFIRMATION_PENDING", res)
        imsg_mock.assert_not_called()

    def test_headless_confirm_refusal_sends_nothing(self) -> None:
        contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        exact = ResolveResult(status="exact", contact=contact, candidates=(contact,))
        confirm.bind(None, None, None)

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=exact), \
             patch("memory.config_manager.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.send_imessage") as imsg_mock, \
             patch("core.messaging_mac.send_whatsapp_mac") as wa_mock, \
             patch("core.messaging_mac.send_telegram_mac") as tg_mock:
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Hello", "platform": "iMessage"},
                player=_FakePlayer(),
            )

        self.assertIn("cannot confirm", res.lower())
        self.assertIn("have not done it", res.lower())
        imsg_mock.assert_not_called()
        wa_mock.assert_not_called()
        tg_mock.assert_not_called()

    def test_trusted_contact_bypasses_confirm_when_explicitly_configured(self) -> None:
        contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        exact = ResolveResult(status="exact", contact=contact, candidates=(contact,))
        sent_event = threading.Event()
        calls: list[tuple[str, str]] = []

        def _fake_imessage(handle: str, message: str) -> str:
            calls.append((handle, message))
            sent_event.set()
            return f"status=done action=send_message platform=iMessage to={handle} verified=true"

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=exact), \
             patch(
                 "memory.config_manager.get_plugin_config",
                 return_value={"trusted_contacts": ["+14155550199"]},
             ), \
             patch("core.confirm.request") as confirm_mock, \
             patch("core.messaging_mac.send_imessage", side_effect=_fake_imessage):
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "On my way", "platform": "iMessage"},
                player=_FakePlayer(),
            )
            finished = sent_event.wait(timeout=2.0)

        self.assertTrue(finished, "trusted contact send thread did not run")
        self.assertTrue(res.startswith("status=started action=send_message "), res)
        confirm_mock.assert_not_called()
        self.assertEqual(calls, [("+14155550199", "On my way")])

    def test_imessage_platform_routes_to_mac_driver(self) -> None:
        contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        exact = ResolveResult(status="exact", contact=contact, candidates=(contact,))
        sent_event = threading.Event()
        shown: list[tuple[str, str]] = []
        calls: list[tuple[str, str]] = []

        def _fake_imessage(handle: str, message: str) -> str:
            calls.append((handle, message))
            sent_event.set()
            return f"status=done action=send_message platform=iMessage to={handle} verified=true"

        confirm.bind(lambda title, detail: shown.append((title, detail)), lambda: None)

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=exact) as resolve_mock, \
             patch("memory.config_manager.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.send_imessage", side_effect=_fake_imessage):
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Ping", "platform": "iMessage"},
                player=_FakePlayer(),
            )
            self.assertIn("CONFIRMATION_PENDING", res)
            self.assertEqual(len(shown), 1)
            self.assertEqual(calls, [])
            confirm.resolve(True)
            finished = sent_event.wait(timeout=2.0)

        resolve_mock.assert_called_once_with("Alice", channel="imessage")
        self.assertTrue(finished, "confirmed send did not invoke send_imessage")
        self.assertEqual(calls, [("+14155550199", "Ping")])

    def test_mac_whatsapp_does_not_require_pyautogui(self) -> None:
        wa_contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        tg_contact = Contact(
            name="Bob Lee", phones=("+14155550188",), emails=(), telegram="@bob_tg"
        )
        im_contact = Contact(name="Carol", phones=("+14155550177",), emails=())

        def _resolve(query: str, *, channel: str = "") -> ResolveResult:
            if channel == "whatsapp":
                return ResolveResult(status="exact", contact=wa_contact, candidates=(wa_contact,))
            if channel == "telegram":
                return ResolveResult(status="exact", contact=tg_contact, candidates=(tg_contact,))
            return ResolveResult(status="exact", contact=im_contact, candidates=(im_contact,))

        wa_done = threading.Event()
        tg_done = threading.Event()
        im_done = threading.Event()

        wa_mock = MagicMock(side_effect=lambda *a: (wa_done.set(), "status=done action=send_message platform=WhatsApp verified=true")[1])
        tg_mock = MagicMock(side_effect=lambda *a: (tg_done.set(), "status=done action=send_message platform=Telegram verified=true")[1])
        im_mock = MagicMock(side_effect=lambda *a: (im_done.set(), "status=done action=send_message platform=iMessage verified=true")[1])

        trusted = {"trusted_contacts": ["+14155550199", "@bob_tg", "+14155550177"]}
        with patch.object(sm, "_PYAUTOGUI", False), \
             patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", side_effect=_resolve), \
             patch("memory.config_manager.get_plugin_config", return_value=trusted), \
             patch("core.messaging_mac.send_whatsapp_mac", wa_mock), \
             patch("core.messaging_mac.send_telegram_mac", tg_mock), \
             patch("core.messaging_mac.send_imessage", im_mock):
            r_wa = sm.send_message(
                {"receiver": "Alice", "message_text": "Hi WA", "platform": "WhatsApp"},
                player=_FakePlayer(),
            )
            r_tg = sm.send_message(
                {"receiver": "Bob", "message_text": "Hi TG", "platform": "Telegram"},
                player=_FakePlayer(),
            )
            r_im = sm.send_message(
                {"receiver": "Carol", "message_text": "Hi IM", "platform": "iMessage"},
                player=_FakePlayer(),
            )
            self.assertTrue(wa_done.wait(timeout=2.0))
            self.assertTrue(tg_done.wait(timeout=2.0))
            self.assertTrue(im_done.wait(timeout=2.0))

        self.assertTrue(r_wa.startswith("status=started "), r_wa)
        self.assertTrue(r_tg.startswith("status=started "), r_tg)
        self.assertTrue(r_im.startswith("status=started "), r_im)
        wa_mock.assert_called_once_with("+14155550199", "Alice Smith", "Hi WA")
        tg_mock.assert_called_once_with("@bob_tg", "Hi TG")
        im_mock.assert_called_once_with("+14155550177", "Hi IM")

    def test_not_found_phone_channel_returns_ask_without_confirm(self) -> None:
        missing = ResolveResult(status="not_found", detail="No contacts matched")
        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=missing), \
             patch("core.confirm.request") as confirm_mock:
            res_im = sm.send_message(
                {"receiver": "Ghost", "message_text": "Yo", "platform": "iMessage"},
                player=_FakePlayer(),
            )
            res_wa = sm.send_message(
                {"receiver": "Ghost", "message_text": "Yo", "platform": "WhatsApp"},
                player=_FakePlayer(),
            )

        self.assertTrue(res_im.startswith("status=ask action=send_message "), res_im)
        self.assertTrue(res_wa.startswith("status=ask action=send_message "), res_wa)
        confirm_mock.assert_not_called()

    def test_trusted_contact_does_not_match_display_name_only(self) -> None:
        contact = Contact(name="Alice Smith", phones=("+14155550199",), emails=())
        exact = ResolveResult(status="exact", contact=contact, candidates=(contact,))

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=exact), \
             patch(
                 "memory.config_manager.get_plugin_config",
                 return_value={"trusted_contacts": ["Alice Smith"]},
             ), \
             patch("core.confirm.request", return_value="[CONFIRMATION_PENDING]") as confirm_mock:
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Hello", "platform": "iMessage"},
                player=_FakePlayer(),
            )

        self.assertIn("CONFIRMATION_PENDING", res)
        confirm_mock.assert_called_once()

    def test_signal_routes_to_signal_not_instagram(self) -> None:
        self.assertEqual(sm._normalize_platform("Signal"), "signal")
        self.assertIs(sm._resolve_platform("Signal"), sm._send_signal)

        shown: list[tuple[str, str]] = []
        sent_event = threading.Event()
        confirm.bind(lambda title, detail: shown.append((title, detail)), lambda: None)
        missing = ResolveResult(status="not_found", detail="No contacts matched")

        with patch.object(sm, "_get_os", return_value="mac"), \
             patch("core.contacts.resolve", return_value=missing) as resolve_mock, \
             patch("memory.config_manager.get_plugin_config", return_value={}), \
             patch.object(
                 sm,
                 "_desktop_send",
                 side_effect=lambda *a: (sent_event.set(), "status=unverified action=send_message platform=Signal")[1],
             ) as desktop_mock, \
             patch.object(sm, "_open_browser_url") as browser_mock:
            res = sm.send_message(
                {"receiver": "Alice", "message_text": "Hey", "platform": "Signal"},
                player=_FakePlayer(),
            )
            self.assertIn("CONFIRMATION_PENDING", res)
            self.assertEqual(shown[0][0], "Send Signal to Alice")
            confirm.resolve(True)
            self.assertTrue(sent_event.wait(timeout=2.0))

        resolve_mock.assert_called_once_with("Alice", channel="signal")
        desktop_mock.assert_called_once_with("Signal", "Alice", "Hey")
        browser_mock.assert_not_called()

    def test_composite_platform_names_route_to_specific_platform(self) -> None:
        cases = [
            ("WhatsApp text", "whatsapp", sm._send_whatsapp),
            ("Telegram text", "telegram", sm._send_telegram),
            ("Facebook Messages", "messenger", sm._send_messenger),
            ("Signal text", "signal", sm._send_signal),
            ("Instagram DM", "instagram", sm._send_instagram),
            ("IG", "instagram", sm._send_instagram),
            ("Discord", "discord", sm._send_discord),
            ("iMessage", "imessage", sm._send_imessage),
            ("Apple Messages", "imessage", sm._send_imessage),
            ("SMS", "sms", sm._send_imessage),
            ("text", "imessage", sm._send_imessage),
        ]
        for raw, want_canonical, want_handler in cases:
            with self.subTest(platform=raw):
                self.assertEqual(sm._normalize_platform(raw), want_canonical)
                self.assertIs(sm._resolve_platform(raw), want_handler)


if __name__ == "__main__":
    unittest.main()
