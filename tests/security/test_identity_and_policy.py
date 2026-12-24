"""Tests for IdentityContext, ToolAccessPolicy, and inputlock.verify_pin."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from core import inputlock
from core.security.access_policy import GUEST_ALLOWED_TOOLS, OWNER_ONLY_TOOLS, ToolAccessPolicy
from core.security.identity import (
    ANONYMOUS_GUEST,
    IdentityContext,
    IdentityMatch,
    InputSource,
    OWNER_DEFAULT,
)
from core.security.person_store import Role


ALEX_GUEST = IdentityMatch("alex", "Alex", Role.GUEST, 0.8)
SARA_TRUSTED = IdentityMatch("sara", "Sara", Role.TRUSTED, 0.85)


class IdentityAndPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = IdentityContext()
        self.policy = ToolAccessPolicy()

    def test_effective_identity_mic_with_voice_lock_active_defaults_guest(self) -> None:
        self.ctx.set_viewer(OWNER_DEFAULT)
        eff = self.ctx.effective_identity(voice_lock_active=True, source=InputSource.MIC)
        self.assertEqual(eff.role, Role.GUEST)
        self.assertEqual(eff, ANONYMOUS_GUEST)

        self.ctx.set_speaker(ALEX_GUEST)
        eff = self.ctx.effective_identity(voice_lock_active=True, source=InputSource.MIC)
        self.assertEqual(eff, ALEX_GUEST)

    def test_effective_identity_mic_with_voice_lock_off_uses_viewer_or_owner(self) -> None:
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=False, source=InputSource.MIC),
            OWNER_DEFAULT,
        )
        self.ctx.set_viewer(ALEX_GUEST)
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=False, source=InputSource.MIC),
            ALEX_GUEST,
        )

    def test_effective_identity_phone_and_routine_always_owner(self) -> None:
        self.ctx.set_viewer(ALEX_GUEST)
        self.ctx.set_speaker(ALEX_GUEST)
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=True, source=InputSource.PHONE),
            OWNER_DEFAULT,
        )
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=True, source=InputSource.ROUTINE),
            OWNER_DEFAULT,
        )

    def test_effective_identity_hud_text_uses_non_owner_viewer_first(self) -> None:
        self.ctx.set_viewer(ALEX_GUEST)
        self.ctx.set_speaker(OWNER_DEFAULT)
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=True, source=InputSource.HUD_TEXT),
            ALEX_GUEST,
        )
        self.ctx.set_viewer(OWNER_DEFAULT)
        self.ctx.clear_speaker()
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=True, source=InputSource.HUD_TEXT),
            ANONYMOUS_GUEST,
        )
        self.assertEqual(
            self.ctx.effective_identity(voice_lock_active=False, source=InputSource.HUD_TEXT),
            OWNER_DEFAULT,
        )

    def test_guest_allowed_tools_pass_and_blocked_from_memory_and_system_tools(self) -> None:
        for tool in GUEST_ALLOWED_TOOLS:
            ok, msg = self.policy.check(tool, {}, ALEX_GUEST)
            self.assertTrue(ok, f"{tool} should be allowed for guest: {msg}")
        for blocked in (
            "save_memory",
            "recall_memory",
            "file_controller",
            "dev_agent",
            "computer_settings",
            "people_access",
            "unknown_plugin",
        ):
            ok, msg = self.policy.check(blocked, {}, ALEX_GUEST)
            self.assertFalse(ok, f"{blocked} should be blocked for guest")
            self.assertIn("Alex", msg)

    def test_trusted_allowed_normal_tools_blocked_from_people_access(self) -> None:
        self.assertTrue(self.policy.check("file_controller", {}, SARA_TRUSTED)[0])
        self.assertTrue(self.policy.check("save_memory", {}, SARA_TRUSTED)[0])
        for tool in OWNER_ONLY_TOOLS:
            ok, msg = self.policy.check(tool, {}, SARA_TRUSTED)
            self.assertFalse(ok)
            self.assertIn("owner", msg.lower())

    def test_owner_allowed_all_tools(self) -> None:
        for tool in ("save_memory", "file_controller", "people_access", "web_search"):
            self.assertTrue(self.policy.check(tool, {}, OWNER_DEFAULT)[0])

    def test_routine_source_bypasses_policy(self) -> None:
        self.assertTrue(
            self.policy.check("save_memory", {}, ANONYMOUS_GUEST, source=InputSource.ROUTINE)[0]
        )

    def test_per_guest_allowed_tools_and_never_allowed_guard(self) -> None:
        from core.security.access_policy import GUEST_NEVER_ALLOWED_TOOLS, resolve_guest_tools

        tools = resolve_guest_tools("basic, media, dev_agent, people_access")
        self.assertIsNotNone(tools)
        self.assertIn("browser_control", tools)
        for forbidden in GUEST_NEVER_ALLOWED_TOOLS:
            self.assertNotIn(forbidden, tools)

        # Custom guest can use browser_control but still blocked from dev_agent & file_controller.
        self.assertTrue(self.policy.check("browser_control", {}, ALEX_GUEST, allowed_tools=tools)[0])
        self.assertFalse(
            self.policy.check("dev_agent", {}, ALEX_GUEST, allowed_tools=("dev_agent", "people_access"))[0]
        )
        ok, msg = self.policy.check("file_controller", {}, ALEX_GUEST, allowed_tools=("web_search",))
        self.assertFalse(ok)
        self.assertIn("Allowed tools: web_search", msg)

    def test_is_sensitive_tool(self) -> None:
        self.assertFalse(self.policy.is_sensitive_tool("web_search"))
        self.assertFalse(self.policy.is_sensitive_tool("face_lock"))
        self.assertTrue(self.policy.is_sensitive_tool("file_controller"))
        self.assertTrue(self.policy.is_sensitive_tool("computer_settings"))

    def test_verify_pin_validates_without_releasing_holds_and_applies_backoff(self) -> None:
        salt = b"0123456789abcdef"
        saved = {"salt": salt.hex(), "hash": inputlock._pin_hash("2580", salt)}
        orig_tries = dict(inputlock._tries)
        orig_holds = dict(inputlock._holds)
        try:
            inputlock._tries.update(wrong=0, until=0.0)
            inputlock._holds["test_lock"] = {
                "title": "Locked",
                "line": "",
                "values": {},
                "tone": "idle",
                "fallback": True,
                "n": 999,
            }
            with patch.object(inputlock, "_saved_pin", return_value=saved):
                ok, wait = inputlock.verify_pin("2580")
                self.assertTrue(ok)
                self.assertEqual(wait, 0)
                self.assertIn("test_lock", inputlock._holds)

                # Trigger backoff after _FREE_TRIES wrong attempts.
                for _ in range(inputlock._FREE_TRIES):
                    ok, wait = inputlock.verify_pin("0000")
                    self.assertFalse(ok)
                self.assertGreater(wait, 0)
                # Even the right PIN is blocked while waiting.
                ok, wait2 = inputlock.verify_pin("2580")
                self.assertFalse(ok)
                self.assertGreater(wait2, 0)
        finally:
            inputlock._tries.clear()
            inputlock._tries.update(orig_tries)
            inputlock._holds.clear()
            inputlock._holds.update(orig_holds)


if __name__ == "__main__":
    unittest.main()
