"""Tests for plugins/people_access.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core import plugin_loader
from core.security.identity import IdentityContext
from core.security.person_store import PersonStore, Role
from plugins import people_access


def _vec(dim: int, idx: int) -> np.ndarray:
    arr = np.zeros(dim, dtype=np.float32)
    arr[idx % dim] = 1.0
    return arr


class PeopleAccessPluginTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = PersonStore(
            self.root / "security_profiles.json",
            face_model_id="sface_test",
            face_dim=4,
            voice_model_id="wespeaker_test",
            voice_dim=8,
        )
        self.ctx = IdentityContext()
        self.opened_voice: list[dict] = []
        self.logs: list[str] = []
        self.player = MagicMock()
        self.player.write_log.side_effect = self.logs.append
        self.face_svc = MagicMock()
        self.voice_svc = MagicMock()
        self.voice_svc.status.return_value = {"ready": True}
        people_access.configure(
            person_store=self.store,
            identity_ctx=self.ctx,
            face_service_getter=lambda: self.face_svc,
            voice_service_getter=lambda: self.voice_svc,
            open_voice_enroll_cb=lambda **kw: self.opened_voice.append(kw),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_plugin_validates_with_loader(self) -> None:
        rec = plugin_loader._validate(people_access, "people_access.py")
        self.assertTrue(rec.valid, rec.error)

    def test_refuses_targeting_owner_on_enroll_remove_and_set_role(self) -> None:
        self.store.set_face("owner", [_vec(4, 0)])
        self.store.set_voice("owner", [_vec(8, 0)])
        for params in (
            {"action": "enroll", "name": "Owner"},
            {"action": "remove", "name": "owner"},
            {"action": "set_role", "name": "Owner", "role": "guest"},
        ):
            res = people_access.run(params, player=self.player)
            self.assertIn("owner", res.lower())

    def test_enroll_requires_owner_modality_enrolled_first(self) -> None:
        res = people_access.run({"action": "enroll", "name": "Alex", "modalities": "face"})
        self.assertIn("owner's face", res.lower())
        self.store.set_face("owner", [_vec(4, 0)])
        res2 = people_access.run({"action": "enroll", "name": "Alex", "modalities": "both"})
        self.assertIn("owner's voice", res2.lower())

    def test_two_stage_aborts_voice_when_face_fails(self) -> None:
        self.store.set_face("owner", [_vec(4, 0)])
        self.store.set_voice("owner", [_vec(8, 0)])
        self.face_svc.enroll_person.return_value = (False, "Timed out — no face detected.")
        with patch.object(people_access.speaker_engine, "is_ready", return_value=True):
            people_access._run_two_stage_enroll(
                person_id="alex",
                name="Alex",
                role=Role.GUEST,
                expires_at=None,
                session_only=False,
                modalities="both",
                notes="Coworker",
                player=self.player,
                face_svc=self.face_svc,
                voice_svc=self.voice_svc,
                open_voice_cb=lambda **kw: self.opened_voice.append(kw),
            )
        self.assertEqual(self.opened_voice, [])
        self.assertTrue(any("aborted" in m.lower() for m in self.logs))

    def test_two_stage_opens_voice_overlay_after_face_succeeds(self) -> None:
        self.store.set_face("owner", [_vec(4, 0)])
        self.store.set_voice("owner", [_vec(8, 0)])
        self.face_svc.enroll_person.return_value = (True, "Face enrolled for Alex (5 samples saved).")
        with patch.object(people_access.speaker_engine, "is_ready", return_value=True):
            people_access._run_two_stage_enroll(
                person_id="alex",
                name="Alex",
                role=Role.TRUSTED,
                expires_at=None,
                session_only=False,
                modalities="both",
                notes="Lead dev",
                player=self.player,
                face_svc=self.face_svc,
                voice_svc=self.voice_svc,
                open_voice_cb=lambda **kw: self.opened_voice.append(kw),
            )
        self.assertEqual(len(self.opened_voice), 1)
        self.assertEqual(self.opened_voice[0]["person_id"], "alex")
        self.assertEqual(self.opened_voice[0]["role"], "trusted")
        self.assertEqual(self.opened_voice[0]["notes"], "Lead dev")

    def test_list_remove_set_role_and_set_notes_roundtrip(self) -> None:
        self.store.set_face("owner", [_vec(4, 0)])
        self.store.set_voice("owner", [_vec(8, 0)])
        self.store.upsert_person("Alex", Role.GUEST)

        listed = people_access.run({"action": "list"})
        self.assertIn("Alex", listed)
        self.assertIn("guest", listed)

        res_role = people_access.run({"action": "set_role", "name": "Alex", "role": "trusted"})
        self.assertIn("trusted", res_role)
        self.assertEqual(self.store.find_by_name("Alex").role, Role.TRUSTED)

        res_notes = people_access.run({"action": "set_notes", "name": "Alex", "notes": "Backend lead"})
        self.assertIn("notes", res_notes.lower())
        self.assertEqual(self.store.find_by_name("Alex").notes, "Backend lead")

        res_rm = people_access.run({"action": "remove", "name": "Alex"})
        self.assertIn("Removed Alex", res_rm)
        self.assertIsNone(self.store.find_by_name("Alex"))

    def test_set_tools_short_durations_and_auto_modalities(self) -> None:
        self.store.set_face("owner", [_vec(4, 0)])
        # Omitted modalities auto-selects face when only owner face is enrolled.
        res = people_access.run(
            {
                "action": "enroll",
                "name": "Maya",
                "role": "guest",
                "duration": "4h",
                "allowed_tools": "basic, media",
            },
            player=self.player,
        )
        self.assertIn("Maya", res)
        rec = self.store.find_by_name("Maya")
        self.assertIsNotNone(rec)
        self.assertIsNotNone(rec.expires_at)
        self.assertGreater(rec.expires_at - time.time(), 3.5 * 3600)
        self.assertIn("browser_control", rec.allowed_tools)

        # set_tools updates permissions and strips forbidden tools.
        upd = people_access.run(
            {"action": "set_tools", "name": "Maya", "allowed_tools": "web_search, dev_agent"},
            player=self.player,
        )
        self.assertIn("web_search", upd)
        self.assertEqual(self.store.find_by_name("Maya").allowed_tools, ("web_search",))

        # 1h duration helper check.
        exp_1h, sess_1h = people_access._expires_for("1h")
        self.assertFalse(sess_1h)
        self.assertAlmostEqual(exp_1h - time.time(), 3600.0, delta=5.0)


if __name__ == "__main__":
    unittest.main()
