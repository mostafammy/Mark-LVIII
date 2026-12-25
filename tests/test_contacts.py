"""Unit tests for core.contacts macOS Contacts & alias resolver."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.contacts import _JXA_FIND_CONTACTS, Contact, ResolveResult, normalize_phone, resolve


class ContactsTests(unittest.TestCase):
    def test_normalize_phone_strips_formatting_and_applies_default_country_code(self) -> None:
        self.assertEqual(
            normalize_phone("(415) 555-0199", default_country_code="+1"),
            "+14155550199",
        )
        self.assertEqual(normalize_phone("+90 532 111 22 33"), "+905321112233")
        self.assertEqual(normalize_phone("abc"), "")
        self.assertEqual(normalize_phone("123-456"), "")
        self.assertEqual(normalize_phone("alice@example.com", "+1"), "")
        self.assertEqual(normalize_phone("(415) 555-0199"), "4155550199")

    def test_normalize_phone_rejects_mid_string_plus_and_handles_prefixes(self) -> None:
        self.assertEqual(normalize_phone("1+4155550199"), "")
        self.assertEqual(normalize_phone("1+4155550199", default_country_code="+1"), "")
        self.assertEqual(
            normalize_phone("14155550199", default_country_code="+1"),
            "+14155550199",
        )
        self.assertEqual(
            normalize_phone("4155550199", default_country_code="+1"),
            "+14155550199",
        )
        self.assertEqual(
            normalize_phone("00442079460958", default_country_code="+1"),
            "+442079460958",
        )

    def test_resolve_direct_phone_and_email_passthrough(self) -> None:
        with patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run") as run_mock:
            res_wa = resolve("+14155550199", channel="whatsapp")
            res_em = resolve("alice@example.com", channel="email")
            res_tg = resolve("@alice_tg", channel="telegram")
            res_bad = resolve("+14155550199", channel="email")

        run_mock.assert_not_called()
        self.assertEqual(res_wa.status, "exact")
        self.assertIsNotNone(res_wa.contact)
        self.assertEqual(res_wa.contact.phones, ("+14155550199",))
        self.assertEqual(res_wa.contact.source, "direct")

        self.assertEqual(res_em.status, "exact")
        self.assertIsNotNone(res_em.contact)
        self.assertEqual(res_em.contact.emails, ("alice@example.com",))

        self.assertEqual(res_tg.status, "exact")
        self.assertIsNotNone(res_tg.contact)
        self.assertEqual(res_tg.contact.telegram, "@alice_tg")

        self.assertEqual(res_bad.status, "not_found")

    def test_resolve_alias_beats_contacts_lookup(self) -> None:
        cfg = {
            "aliases": {
                "mom": {"name": "Jane Doe", "phone": "+14155550100"},
            },
            "default_country_code": "+1",
        }
        with patch("core.contacts.get_plugin_config", return_value=cfg), \
             patch("core.contacts.subprocess.run") as run_mock:
            res = resolve("Mom", channel="imessage")

        run_mock.assert_not_called()
        self.assertEqual(res.status, "exact")
        self.assertIsNotNone(res.contact)
        self.assertEqual(res.contact.name, "Jane Doe")
        self.assertEqual(res.contact.phones, ("+14155550100",))
        self.assertEqual(res.contact.source, "alias")

    def test_resolve_ambiguous_contacts_returns_candidates(self) -> None:
        payload = json.dumps([
            {
                "name": "Alex Smith",
                "phones": ["(415) 555-0101"],
                "emails": ["alex.smith@example.com"],
                "instantMessages": [],
            },
            {
                "name": "Alex Jones",
                "phones": ["+1 415 555 0102"],
                "emails": [],
                "instantMessages": [],
            },
        ])
        proc = subprocess.CompletedProcess(args=["osascript"], returncode=0, stdout=payload, stderr="")
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={"default_country_code": "+1"}), \
             patch("core.contacts.subprocess.run", return_value=proc):
            res = resolve("Alex", channel="whatsapp")

        self.assertEqual(res.status, "ambiguous")
        self.assertIsNone(res.contact)
        self.assertEqual(len(res.candidates), 2)
        self.assertEqual([c.name for c in res.candidates], ["Alex Smith", "Alex Jones"])
        self.assertEqual(res.candidates[0].phones, ("+14155550101",))
        self.assertEqual(res.candidates[1].phones, ("+14155550102",))

    def test_resolve_passes_query_via_argv_not_script_interpolation(self) -> None:
        evil_query = 'O"Brien\n; evil()'
        payload = json.dumps([
            {
                "name": "O'Brien",
                "phones": ["+14155550177"],
                "emails": [],
                "instantMessages": [],
            }
        ])
        proc = subprocess.CompletedProcess(args=["osascript"], returncode=0, stdout=payload, stderr="")
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run", return_value=proc) as run_mock:
            res = resolve(evil_query, channel="imessage")

        self.assertEqual(res.status, "exact")
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[:4], ["osascript", "-l", "JavaScript", "-e"])
        script_source = cmd[4]
        self.assertNotIn(evil_query, script_source)
        self.assertNotIn("evil()", script_source)
        self.assertEqual(cmd[5:], ["--", evil_query])
        self.assertEqual(run_mock.call_args.kwargs.get("timeout"), 6.0)

    def test_resolve_handles_permission_denied_gracefully(self) -> None:
        proc = subprocess.CompletedProcess(
            args=["osascript"],
            returncode=1,
            stdout="",
            stderr="execution error: Not authorized to send Apple events to Contacts. (-1743)",
        )
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run", return_value=proc):
            res = resolve("Alex")

        self.assertEqual(res.status, "error")
        self.assertIsNone(res.contact)
        self.assertIn("Privacy", res.detail)
        self.assertIn("Contacts", res.detail)

    def test_resolve_exact_full_name_beats_partial_matches(self) -> None:
        payload = json.dumps([
            {
                "name": "Alexander Lee",
                "phones": ["+14155550111"],
                "emails": [],
                "instantMessages": [],
            },
            {
                "name": "Alex",
                "phones": ["+14155550222"],
                "emails": [],
                "instantMessages": [],
            },
        ])
        proc = subprocess.CompletedProcess(args=["osascript"], returncode=0, stdout=payload, stderr="")
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run", return_value=proc):
            res = resolve("alex", channel="whatsapp")

        self.assertEqual(res.status, "exact")
        self.assertIsNotNone(res.contact)
        self.assertEqual(res.contact.name, "Alex")
        self.assertEqual(res.contact.phones, ("+14155550222",))

    def test_resolve_filters_by_channel_capability(self) -> None:
        payload = json.dumps([
            {
                "name": "Alex EmailOnly",
                "phones": [],
                "emails": ["alex@example.com"],
                "instantMessages": [],
            },
            {
                "name": "Alex PhoneOnly",
                "phones": ["+14155550333"],
                "emails": [],
                "instantMessages": [{"service": "Telegram", "username": "@alex_tg"}],
            },
        ])
        proc = subprocess.CompletedProcess(args=["osascript"], returncode=0, stdout=payload, stderr="")
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run", return_value=proc):
            res_wa = resolve("Alex", channel="whatsapp")
            res_em = resolve("Alex", channel="email")
            res_tg = resolve("Alex", channel="telegram")

        self.assertEqual(res_wa.status, "exact")
        self.assertEqual(res_wa.contact.name, "Alex PhoneOnly")

        self.assertEqual(res_em.status, "exact")
        self.assertEqual(res_em.contact.name, "Alex EmailOnly")

        self.assertEqual(res_tg.status, "exact")
        self.assertEqual(res_tg.contact.telegram, "@alex_tg")

    def test_resolve_non_darwin_skips_contacts_app(self) -> None:
        cfg = {"aliases": {"boss": {"name": "Sam Boss", "email": "sam@corp.com"}}}
        with patch("core.contacts.sys.platform", "win32"), \
             patch("core.contacts.get_plugin_config", return_value=cfg), \
             patch("core.contacts.subprocess.run") as run_mock:
            alias_res = resolve("boss", channel="email")
            direct_res = resolve("+14155550199", channel="whatsapp")
            missing_res = resolve("Unknown Person", channel="imessage")

        run_mock.assert_not_called()
        self.assertEqual(alias_res.status, "exact")
        self.assertEqual(alias_res.contact.emails, ("sam@corp.com",))
        self.assertEqual(direct_res.status, "exact")
        self.assertEqual(missing_res.status, "not_found")

    def test_resolve_handles_timeout_gracefully(self) -> None:
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value={}), \
             patch("core.contacts.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="osascript", timeout=6.0)):
            res = resolve("Alex")

        self.assertEqual(res.status, "error")
        self.assertIn("timed out", res.detail.lower())

    def test_resolve_alias_channel_mismatch_does_not_fall_through_to_contacts(self) -> None:
        cfg = {
            "aliases": {
                "mom": {"name": "Jane Doe", "email": "jane@example.com"},
            },
        }
        with patch("core.contacts.sys.platform", "darwin"), \
             patch("core.contacts.get_plugin_config", return_value=cfg), \
             patch("core.contacts.subprocess.run") as run_mock:
            res = resolve("mom", channel="whatsapp")

        run_mock.assert_not_called()
        self.assertEqual(res.status, "not_found")
        self.assertIsNone(res.contact)
        self.assertIn("mom", res.detail.lower())
        self.assertIn("whatsapp", res.detail.lower())

    def test_jxa_script_rethrows_auth_and_all_failed_queries(self) -> None:
        self.assertNotIn("whose(specs[i])()); } catch (e) {}", _JXA_FIND_CONTACTS)
        self.assertIn("-1743", _JXA_FIND_CONTACTS)
        self.assertIn("not authorized", _JXA_FIND_CONTACTS.lower())
        self.assertIn("if (isAuthError(e)) throw e;", _JXA_FIND_CONTACTS)
        self.assertIn("if (!anySucceeded && firstError) throw firstError;", _JXA_FIND_CONTACTS)


if __name__ == "__main__":
    unittest.main()
