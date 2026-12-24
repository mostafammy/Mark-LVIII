"""Tests for core.security.person_store."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from core.security.person_store import PersonStore, Role, slugify
from core.security.profile_store import ProfileStore
from tests.security.fakes import FakeClock

FACE_MODEL = "sface_test"
VOICE_MODEL = "wespeaker_test"
FACE_DIM = 4
VOICE_DIM = 8


def _vec(dim: int, idx: int) -> np.ndarray:
    arr = np.zeros(dim, dtype=np.float32)
    arr[idx % dim] = 1.0
    return arr


class PersonStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clock = FakeClock(1_700_000_000.0)
        self.store_path = self.root / "security_profiles.json"
        self.legacy_face = self.root / "owner_face.json"
        self.legacy_voice = self.root / "owner_voice.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_store(self) -> PersonStore:
        return PersonStore(
            self.store_path,
            legacy_face_path=self.legacy_face,
            legacy_voice_path=self.legacy_voice,
            face_model_id=FACE_MODEL,
            face_dim=FACE_DIM,
            voice_model_id=VOICE_MODEL,
            voice_dim=VOICE_DIM,
            clock=self.clock,
        )

    def test_migrates_legacy_owner_face_and_voice_without_deleting_legacy_files(self) -> None:
        ProfileStore(self.legacy_face, "face", FACE_MODEL, FACE_DIM).save([_vec(FACE_DIM, 0)])
        ProfileStore(self.legacy_voice, "voice", VOICE_MODEL, VOICE_DIM).save([_vec(VOICE_DIM, 1)])

        store = self._make_store()
        owner = store.get("owner")
        self.assertIsNotNone(owner)
        self.assertEqual(owner.role, Role.OWNER)
        self.assertIsNotNone(owner.face)
        self.assertIsNotNone(owner.voice)
        self.assertTrue(self.store_path.exists())
        self.assertTrue(self.legacy_face.exists())
        self.assertTrue(self.legacy_voice.exists())

    def test_round_trip_multiple_people_atomic_0600(self) -> None:
        store = self._make_store()
        store.set_face("owner", [_vec(FACE_DIM, 0)])
        store.set_voice("owner", [_vec(VOICE_DIM, 0)])
        alex = store.upsert_person("Alex", Role.GUEST, notes="Backend engineer")
        store.set_face(alex.person_id, [_vec(FACE_DIM, 1)], name="Alex", role=Role.GUEST)
        store.set_voice(alex.person_id, [_vec(VOICE_DIM, 1)], name="Alex", role=Role.GUEST)

        if os.name == "posix":
            mode = self.store_path.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)

        reloaded = self._make_store()
        people = reloaded.active_people()
        self.assertEqual([p.person_id for p in people], ["owner", alex.person_id])
        self.assertEqual(people[1].notes, "Backend engineer")
        self.assertEqual(people[1].role, Role.GUEST)
        self.assertIsNotNone(people[1].face)
        self.assertIsNotNone(people[1].voice)
        self.assertTrue(reloaded.has_non_owner())

    def test_expired_profile_hidden_and_pruned_on_save(self) -> None:
        store = self._make_store()
        store.set_face("owner", [_vec(FACE_DIM, 0)])
        temp = store.upsert_person("Sam", Role.GUEST, expires_at=self.clock.now() + 60.0)
        self.assertIsNotNone(store.get(temp.person_id))

        self.clock.advance(61.0)
        self.assertIsNone(store.get(temp.person_id))
        self.assertFalse(store.has_non_owner())

        # Next write prunes expired entry from disk.
        store.set_notes("owner", "Updated")
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.assertEqual([p["person_id"] for p in raw["people"]], ["owner"])

    def test_session_only_profile_active_in_memory_never_written_to_disk(self) -> None:
        store = self._make_store()
        store.set_face("owner", [_vec(FACE_DIM, 0)])
        guest = store.upsert_person("Maya", Role.GUEST, session_only=True)
        store.set_voice(guest.person_id, [_vec(VOICE_DIM, 2)], name="Maya", role=Role.GUEST, session_only=True)
        self.assertIsNotNone(store.get(guest.person_id))
        self.assertTrue(store.has_non_owner())

        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.assertEqual([p["person_id"] for p in raw["people"]], ["owner"])
        reloaded = self._make_store()
        self.assertIsNone(reloaded.get(guest.person_id))

    def test_owner_cannot_be_removed_or_demoted(self) -> None:
        store = self._make_store()
        store.set_face("owner", [_vec(FACE_DIM, 0)])
        with self.assertRaises(ValueError):
            store.remove_person("owner")
        with self.assertRaises(ValueError):
            store.set_role("owner", Role.GUEST)
        with self.assertRaises(ValueError):
            store.upsert_person("Imposter", Role.OWNER)
        alex = store.upsert_person("Alex", Role.GUEST)
        with self.assertRaises(ValueError):
            store.set_role(alex.person_id, Role.OWNER)

    def test_corrupt_security_profiles_json_falls_back_cleanly(self) -> None:
        self.store_path.write_text("{not valid json", encoding="utf-8")
        store = self._make_store()
        self.assertEqual(store.active_people(), [])
        self.assertFalse(store.has_non_owner())

    def test_duplicate_name_generates_unique_slug_and_find_by_name_matches(self) -> None:
        self.assertEqual(slugify("Owner"), "person")
        self.assertEqual(slugify("Alex Smith"), "alex_smith")
        store = self._make_store()
        first = store.upsert_person("Alex", Role.GUEST)
        second = store.upsert_person("Alex", Role.TRUSTED)
        self.assertNotEqual(first.person_id, second.person_id)
        found = store.find_by_name("alex")
        self.assertIsNotNone(found)
        self.assertEqual(found.person_id, first.person_id)

    def test_allowed_tools_persistence_and_owner_guard(self) -> None:
        store = self._make_store()
        store.set_face("owner", [_vec(FACE_DIM, 0)])
        alex = store.upsert_person(
            "Alex",
            Role.GUEST,
            allowed_tools=["web_search", "browser_control", "web_search"],
        )
        self.assertEqual(alex.allowed_tools, ("browser_control", "web_search"))

        # Reload from disk to confirm persistence.
        reloaded = self._make_store()
        loaded_alex = reloaded.get(alex.person_id)
        self.assertIsNotNone(loaded_alex)
        self.assertEqual(loaded_alex.allowed_tools, ("browser_control", "web_search"))

        # set_allowed_tools updates and None restores default.
        updated = reloaded.set_allowed_tools(alex.person_id, ["weather_report"])
        self.assertEqual(updated.allowed_tools, ("weather_report",))
        reset = reloaded.set_allowed_tools(alex.person_id, None)
        self.assertIsNone(reset.allowed_tools)

        with self.assertRaises(ValueError):
            reloaded.set_allowed_tools("owner", ["web_search"])


if __name__ == "__main__":
    unittest.main()
