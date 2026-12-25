"""Unit tests for core.messaging_mac verified macOS messaging transports."""
from __future__ import annotations

import asyncio
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.messaging_mac import (
    send_imessage,
    send_telegram_mac,
    send_whatsapp_mac,
)
from core.screenact import Act
from core.screenview import ROLE_EDIT, ROLE_LISTITEM, ROLE_TEXT, Element, View


def _make_view(
    *,
    app: str = "WhatsApp",
    title: str = "",
    degraded: bool = False,
    elements: list[Element] | None = None,
    window_rect: tuple[int, int, int, int] = (0, 0, 1200, 800),
    reason: str = "",
) -> View:
    return View(
        os_name="mac",
        source="ax" if not degraded else "none",
        degraded=degraded,
        reason=reason,
        app=app,
        title=title or app,
        window_rect=window_rect,
        elements=list(elements or []),
        stable_digest=f"{app}:{title}:{degraded}",
    )


class ImessageTests(unittest.TestCase):
    def test_imessage_uses_applescript_argv_and_returns_done(self) -> None:
        handle = "+14155550199"
        message = 'Hello! \'"\n\\ end of "test"'
        proc = subprocess.CompletedProcess(
            args=["osascript"], returncode=0, stdout="", stderr=""
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=proc) as run_mock:
            result = send_imessage(handle, message)

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(len(cmd), 6)
        self.assertEqual(cmd[:2], ["osascript", "-e"])
        script = cmd[2]
        self.assertIn("on run argv", script)
        self.assertIn("iMessage", script)
        self.assertIn("SMS", script)
        self.assertIn("send msgText to targetBuddy", script)
        self.assertNotIn(message, script)
        self.assertNotIn('\'"\n\\', script)
        self.assertNotIn("Hello!", script)
        self.assertEqual(cmd[3:], ["--", handle, message])
        self.assertTrue(
            result.startswith("status=done action=send_message"),
            f"unexpected result: {result}",
        )

    def test_imessage_dash_prefixed_target_uses_double_dash_separator(self) -> None:
        handle = '-ereturn "EXEC"'
        message = "hi"
        proc = subprocess.CompletedProcess(
            args=["osascript"], returncode=0, stdout="", stderr=""
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=proc) as run_mock:
            result = send_imessage(handle, message)

        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[:2], ["osascript", "-e"])
        self.assertIn("on run argv", cmd[2])
        self.assertNotIn(handle, cmd[2])
        self.assertEqual(cmd[3:], ["--", handle, message])
        self.assertTrue(result.startswith("status=done action=send_message"))

    def test_imessage_returns_failed_on_osascript_error(self) -> None:
        proc = subprocess.CompletedProcess(
            args=["osascript"],
            returncode=1,
            stdout="",
            stderr='execution error: Messages got an error: Can\'t get buddy "+14155550199".\n(-1728)',
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=proc):
            result = send_imessage("+14155550199", "hi")

        self.assertTrue(result.startswith("status=failed action=send_message"))
        self.assertNotIn("\n", result)
        self.assertIn("Can't get buddy", result)

    def test_imessage_permission_denied_mentions_automation_settings(self) -> None:
        proc = subprocess.CompletedProcess(
            args=["osascript"],
            returncode=1,
            stdout="",
            stderr="execution error: Not authorized to send Apple events to Messages. (-1743)",
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=proc):
            result = send_imessage("+14155550199", "hi")

        self.assertTrue(result.startswith("status=failed action=send_message"))
        self.assertIn("Privacy & Security", result)
        self.assertIn("Automation", result)


class WhatsAppMacTests(unittest.TestCase):
    def test_whatsapp_mac_opens_deep_link_verifies_header_and_composer_cleared(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[
                Element(0, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26),
                Element(1, ROLE_EDIT, "Message", "See you at 5!", 420, 720, 600, 40, focused=True),
            ],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc) as run_mock, \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view) as wait_mock, \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["See you at 5!", ""]), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock, \
             patch("core.messaging_mac.time.sleep"):
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "See you at 5!")

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[0], "open")
        self.assertEqual(
            cmd[1],
            "whatsapp://send?phone=14155550199&text=See%20you%20at%205%21",
        )
        wait_mock.assert_called_once_with(timeout_s=5.0)
        press_mock.assert_called_once_with("return")
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_whatsapp_mac_uses_look_via_wait_stable_when_only_look_is_patched(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[Element(0, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26)],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.screenview.look", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["Hi", ""]), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock:
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "Hi")

        press_mock.assert_called_once_with("return")
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_whatsapp_mac_refuses_send_when_header_mismatch(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[
                Element(0, ROLE_TEXT, "Bob Wrongperson", "", 420, 48, 220, 26),
                # Contact name in sidebar, list item, and composer must NOT count as chat header.
                Element(1, ROLE_TEXT, "Jane Doe", "", 20, 420, 200, 32),
                Element(2, ROLE_LISTITEM, "Jane Doe", "", 20, 120, 200, 32),
                Element(3, ROLE_EDIT, "Message", "Message for Jane Doe", 420, 720, 600, 40, focused=True),
            ],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=failed action=send_message"))

    def test_whatsapp_mac_matches_phone_tail_in_header(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[
                Element(0, ROLE_TEXT, "+1 (415) 555-0199", "", 420, 48, 200, 26),
            ],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["Ping", ""]), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock, \
             patch("core.messaging_mac.time.sleep"):
            result = send_whatsapp_mac("+14155550199", "Unknown Alias", "Ping")

        press_mock.assert_called_once_with("return")
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_whatsapp_mac_refuses_send_when_composer_has_different_draft(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[Element(0, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26)],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", return_value="Unrelated draft"), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "See you at 5!")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=unverified action=send_message"))
        self.assertIn("did not match", result.lower())

    def test_whatsapp_mac_ignores_top_sidebar_decoy_and_matches_chat_pane_header(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        decoy_view = _make_view(
            app="WhatsApp",
            window_rect=(0, 0, 1200, 800),
            elements=[
                Element(0, ROLE_TEXT, "Bob Wrongperson", "", 420, 48, 220, 26),
                # Flattened ROLE_TEXT decoys inside the left sidebar strip (x < 336).
                Element(1, ROLE_TEXT, "Jane Doe", "", 20, 120, 200, 24),
                Element(2, ROLE_TEXT, "Jane Doe", "", 20, 60, 200, 24),
            ],
        )
        real_view = _make_view(
            app="WhatsApp",
            window_rect=(0, 0, 1200, 800),
            elements=[
                Element(0, ROLE_TEXT, "Bob Wrongperson", "", 20, 60, 200, 24),
                Element(1, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26),
            ],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=decoy_view), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            refused = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        press_mock.assert_not_called()
        self.assertTrue(refused.startswith("status=failed action=send_message"))

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=real_view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["Hello", ""]), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock, \
             patch("core.messaging_mac.time.sleep"):
            sent = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        press_mock.assert_called_once_with("return")
        self.assertTrue(sent.startswith("status=done action=send_message"))
        self.assertIn("verified=true", sent)

    def test_whatsapp_mac_returns_unverified_when_ax_degraded(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            degraded=True,
            reason="macOS has not granted Accessibility permission",
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=unverified action=send_message"))
        self.assertIn("draft", result.lower())
        self.assertIn("whatsapp", result.lower())

    def test_whatsapp_mac_returns_unverified_when_composer_unreadable(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[Element(0, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26)],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", return_value=None), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=unverified action=send_message"))

    def test_whatsapp_mac_returns_unverified_when_composer_does_not_clear(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="WhatsApp",
            elements=[Element(0, ROLE_TEXT, "Jane Doe", "", 420, 48, 180, 26)],
        )

        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", return_value="Hello"), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")), \
             patch("core.messaging_mac.time.sleep"):
            result = send_whatsapp_mac("+14155550199", "Jane Doe", "Hello")

        self.assertTrue(result.startswith("status=unverified action=send_message"))

    def test_whatsapp_mac_refuses_invalid_phone_or_empty_message(self) -> None:
        with patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            bad_phone = send_whatsapp_mac("123", "Jane Doe", "Hi")
            bad_msg = send_whatsapp_mac("+14155550199", "Jane Doe", "   ")

        run_mock.assert_not_called()
        self.assertTrue(bad_phone.startswith("status=failed action=send_message"))
        self.assertTrue(bad_msg.startswith("status=failed action=send_message"))


class TelegramMacTests(unittest.TestCase):
    def _fake_telethon_modules(self, client_instance):
        telethon_mod = types.ModuleType("telethon")
        client_cls = MagicMock(return_value=client_instance)
        telethon_mod.TelegramClient = client_cls

        sessions_mod = types.ModuleType("telethon.sessions")
        session_cls = MagicMock(side_effect=lambda s: f"STRING_SESSION:{s}")
        sessions_mod.StringSession = session_cls
        return telethon_mod, sessions_mod, client_cls, session_cls

    def test_telegram_mac_uses_telethon_when_configured_and_available(self) -> None:
        client = MagicMock()
        client.connect = AsyncMock()
        client.is_user_authorized = AsyncMock(return_value=True)
        client.send_message = AsyncMock(return_value=types.SimpleNamespace(id=42))
        client.disconnect = AsyncMock()
        telethon_mod, sessions_mod, client_cls, session_cls = self._fake_telethon_modules(client)

        cfg = {
            "api_id": "123456",
            "api_hash": "aead1:hashblob",
            "session_string": "aead1:sessionblob",
        }

        def fake_reveal(val: str, name: str) -> str:
            return {
                ("aead1:hashblob", "telegram.api_hash"): "real-api-hash",
                ("aead1:sessionblob", "telegram.session_string"): "real-session-str",
            }[(val, name)]

        with patch.dict(
            sys.modules,
            {"telethon": telethon_mod, "telethon.sessions": sessions_mod},
        ), patch("core.messaging_mac.get_plugin_config", return_value=cfg), \
             patch("core.messaging_mac.reveal", side_effect=fake_reveal), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            result = send_telegram_mac("@alice_tg", "Hello Alice")

        run_mock.assert_not_called()
        session_cls.assert_called_once_with("real-session-str")
        client_cls.assert_called_once_with("STRING_SESSION:real-session-str", 123456, "real-api-hash")
        client.connect.assert_awaited_once()
        client.is_user_authorized.assert_awaited_once()
        client.send_message.assert_awaited_once_with("@alice_tg", "Hello Alice")
        client.disconnect.assert_awaited_once()
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_telegram_mac_telethon_error_redacts_secrets_and_does_not_open_gui(self) -> None:
        client = MagicMock()
        client.connect = AsyncMock()
        client.is_user_authorized = AsyncMock(return_value=True)
        client.send_message = AsyncMock(
            side_effect=RuntimeError("boom with super-secret-hash and super-secret-session")
        )
        client.disconnect = AsyncMock()
        telethon_mod, sessions_mod, _client_cls, _session_cls = self._fake_telethon_modules(client)

        cfg = {
            "api_id": 123456,
            "api_hash": "super-secret-hash",
            "session_string": "super-secret-session",
        }

        with patch.dict(
            sys.modules,
            {"telethon": telethon_mod, "telethon.sessions": sessions_mod},
        ), patch("core.messaging_mac.get_plugin_config", return_value=cfg), \
             patch("core.messaging_mac.reveal", side_effect=lambda v, _n: v), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            result = send_telegram_mac("@alice_tg", "Hello Alice")

        run_mock.assert_not_called()
        client.disconnect.assert_awaited_once()
        self.assertTrue(result.startswith("status=failed action=send_message"))
        self.assertNotIn("super-secret-hash", result)
        self.assertNotIn("super-secret-session", result)

    def test_telegram_mac_telethon_timeout_returns_failed_without_gui(self) -> None:
        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(5.0)

        client = MagicMock()
        client.connect = AsyncMock()
        client.is_user_authorized = AsyncMock(return_value=True)
        client.send_message = AsyncMock(side_effect=_hang)
        client.disconnect = AsyncMock()
        telethon_mod, sessions_mod, _client_cls, _session_cls = self._fake_telethon_modules(client)

        cfg = {
            "api_id": 123456,
            "api_hash": "super-secret-hash",
            "session_string": "super-secret-session",
        }

        with patch.dict(
            sys.modules,
            {"telethon": telethon_mod, "telethon.sessions": sessions_mod},
        ), patch("core.messaging_mac._TELETHON_TIMEOUT_S", 0.05), \
             patch("core.messaging_mac.get_plugin_config", return_value=cfg), \
             patch("core.messaging_mac.reveal", side_effect=lambda v, _n: v), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            result = send_telegram_mac("@alice_tg", "Hello Alice")

        run_mock.assert_not_called()
        client.disconnect.assert_awaited_once()
        self.assertTrue(result.startswith("status=failed action=send_message"))
        self.assertIn("timed out", result.lower())

    def test_telegram_mac_fallback_refuses_send_when_typed_draft_mismatches(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="Telegram",
            elements=[Element(0, ROLE_TEXT, "alice_tg", "", 420, 48, 220, 26)],
        )

        with patch.dict(sys.modules, {"telethon": None, "telethon.sessions": None}), \
             patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["", "Wrong text"]), \
             patch("core.messaging_mac.screenact.type_text", return_value=Act(ok=True, action="type")), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_telegram_mac("@alice_tg", "Hello!")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=unverified action=send_message"))
        self.assertIn("did not match", result.lower())

    def test_telegram_mac_falls_back_to_deep_link_ax_when_telethon_missing(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="Telegram",
            elements=[Element(0, ROLE_TEXT, "Alice TG (@alice_tg)", "", 420, 48, 220, 26)],
        )
        cfg = {
            "api_id": 123456,
            "api_hash": "abc",
            "session_string": "xyz",
        }

        with patch.dict(sys.modules, {"telethon": None, "telethon.sessions": None}), \
             patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.get_plugin_config", return_value=cfg), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc) as run_mock, \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["Hello!", ""]), \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock, \
             patch("core.messaging_mac.time.sleep"):
            result = send_telegram_mac("@alice_tg", "Hello!")

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[0], "open")
        self.assertTrue(cmd[1].startswith("tg://resolve?domain=alice_tg"))
        # Never blind Cmd+F.
        for call in press_mock.call_args_list:
            self.assertNotIn("f", str(call.args[0]).lower())
        press_mock.assert_called_once_with("return")
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_telegram_mac_fallback_types_when_composer_empty(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="Telegram",
            elements=[Element(0, ROLE_TEXT, "alice_tg", "", 420, 48, 220, 26)],
        )

        with patch.dict(sys.modules, {"telethon": None, "telethon.sessions": None}), \
             patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenview.focused_field_value", side_effect=["", "Hello!", ""]), \
             patch("core.messaging_mac.screenact.type_text", return_value=Act(ok=True, action="type")) as type_mock, \
             patch("core.messaging_mac.screenact.press", return_value=Act(ok=True, action="press")) as press_mock, \
             patch("core.messaging_mac.time.sleep"):
            result = send_telegram_mac("@alice_tg", "Hello!")

        type_mock.assert_called_once_with("Hello!")
        press_mock.assert_called_once_with("return")
        self.assertTrue(result.startswith("status=done action=send_message"))
        self.assertIn("verified=true", result)

    def test_telegram_mac_fallback_refuses_send_on_header_mismatch(self) -> None:
        open_proc = subprocess.CompletedProcess(
            args=["open"], returncode=0, stdout="", stderr=""
        )
        view = _make_view(
            app="Telegram",
            elements=[Element(0, ROLE_TEXT, "Someone Else", "", 420, 48, 220, 26)],
        )

        with patch.dict(sys.modules, {"telethon": None, "telethon.sessions": None}), \
             patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.subprocess.run", return_value=open_proc), \
             patch("core.messaging_mac.screenview.wait_stable", return_value=view), \
             patch("core.messaging_mac.screenact.press") as press_mock:
            result = send_telegram_mac("@alice_tg", "Hello!")

        press_mock.assert_not_called()
        self.assertTrue(result.startswith("status=failed action=send_message"))

    def test_telegram_mac_fails_with_config_hint_for_display_name_without_telethon(self) -> None:
        with patch.dict(sys.modules, {"telethon": None, "telethon.sessions": None}), \
             patch("core.messaging_mac.sys.platform", "darwin"), \
             patch("core.messaging_mac.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            result = send_telegram_mac("Alice Smith", "Hello!")

        run_mock.assert_not_called()
        self.assertTrue(result.startswith("status=failed action=send_message"))
        self.assertIn("api_id", result)
        self.assertIn("@username", result)


class PlatformGuardTests(unittest.TestCase):
    def test_non_darwin_returns_failed_without_spawning_mac_commands(self) -> None:
        with patch("core.messaging_mac.sys.platform", "win32"), \
             patch("core.messaging_mac.get_plugin_config", return_value={}), \
             patch("core.messaging_mac.subprocess.run") as run_mock:
            im = send_imessage("+14155550199", "hi")
            wa = send_whatsapp_mac("+14155550199", "Jane", "hi")
            tg = send_telegram_mac("@alice_tg", "hi")

        run_mock.assert_not_called()
        for res in (im, wa, tg):
            self.assertTrue(res.startswith("status=failed action=send_message"))


if __name__ == "__main__":
    unittest.main()
