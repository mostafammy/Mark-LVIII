"""Tests for plugins/face_lock.py."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ["JARVIS_NO_AUTOSTART"] = "1"

from core import plugin_loader
from plugins import face_lock


class FaceLockPluginTests(unittest.TestCase):
    def test_plugin_schema_exposes_only_safe_actions(self) -> None:
        self.assertEqual(
            set(face_lock.PLUGIN["parameters"]["properties"]["action"]["enum"]),
            {"lock", "status", "enable_auto_lock"},
        )

    def test_run_unknown_action_returns_string_never_raises(self) -> None:
        res = face_lock.run({"action": "clear"})
        self.assertIsInstance(res, str)
        self.assertIn("Plugin Settings", res)

    def test_run_with_none_player(self) -> None:
        res = face_lock.run({"action": "status"}, player=None)
        self.assertIsInstance(res, str)

    def test_plugin_validates_with_loader(self) -> None:
        rec = plugin_loader._validate(face_lock, "face_lock.py")
        self.assertTrue(rec.valid, rec.error)
        self.assertIsNotNone(rec.settings)
        self.assertEqual(rec.settings.get("namespace"), "face_lock")

    def test_enable_auto_lock_saves_config_and_updates_service(self) -> None:
        fake_svc = MagicMock()
        with (
            patch.object(face_lock, "_service", return_value=fake_svc),
            patch.object(face_lock, "save_plugin_config") as save_cfg,
        ):
            out = face_lock.run({"action": "enable_auto_lock"}, player=None)
        self.assertIsInstance(out, str)
        save_cfg.assert_called_once_with("face_lock", {"auto_lock_enabled": True})
        fake_svc.set_auto_lock.assert_called_once_with(True)

    def test_settings_action_clears_profile_when_checked(self) -> None:
        fake_svc = MagicMock()
        with (
            patch.object(face_lock, "_service", return_value=fake_svc),
            patch.object(face_lock, "save_plugin_config") as save_cfg,
        ):
            ok, msg = face_lock._settings_action({"clear_profile": True, "away_timeout": "30"})
        self.assertTrue(ok)
        self.assertEqual(msg, "Saved face deleted.")
        fake_svc.clear_profile.assert_called_once_with()
        save_cfg.assert_called_once_with("face_lock", {"clear_profile": False})

    def test_settings_action_enrolls_when_clear_false(self) -> None:
        fake_svc = MagicMock()
        fake_svc.enroll.return_value = (True, "Face enrolled (5 samples saved).")
        with patch.object(face_lock, "_service", return_value=fake_svc):
            ok, msg = face_lock._settings_action({"clear_profile": False, "sensitivity": "Strict"})
        self.assertTrue(ok)
        self.assertIn("enrolled", msg.lower())
        fake_svc.enroll.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
