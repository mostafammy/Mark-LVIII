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
            ok, msg = face_lock._settings_action({"clear_profile": "false", "sensitivity": "Strict"})
        self.assertTrue(ok)
        self.assertIn("enrolled", msg.lower())
        fake_svc.clear_profile.assert_not_called()
        fake_svc.enroll.assert_called_once_with()

    def test_settings_schemas_and_overlay_on_save_applies_live(self) -> None:
        from PyQt6.QtWidgets import QApplication
        from gui.overlays import PluginSettingsOverlay
        from memory import config_manager

        app = QApplication.instance() or QApplication([])
        rec = plugin_loader._validate(face_lock, "face_lock.py")
        reg = plugin_loader.PluginRegistry({"face_lock": rec}, logger=lambda _m: None)
        with (
            patch.object(plugin_loader, "get_plugin_enabled", return_value=True),
            patch.object(plugin_loader, "get_plugin_config", return_value={"auto_lock_enabled": True}),
        ):
            schemas = reg.settings_schemas()

        self.assertEqual(len(schemas), 1)
        self.assertTrue(callable(schemas[0].get("on_save")))

        fake_svc = MagicMock()
        saved_calls: list[tuple[str, dict]] = []

        def fake_save(ns: str, vals: dict) -> None:
            saved_calls.append((ns, dict(vals)))

        ov = PluginSettingsOverlay(schemas)
        try:
            ov._widgets[("face_lock", "auto_lock_enabled")].setChecked(False)
            ov._widgets[("face_lock", "clear_profile")].setChecked(True)
            with (
                patch.object(face_lock, "_service", return_value=fake_svc),
                patch.object(face_lock, "_needs_pin", return_value=False),
                patch.object(face_lock, "save_plugin_config", side_effect=fake_save),
                patch.object(config_manager, "save_plugin_config", side_effect=fake_save),
            ):
                ov._save_all()
                app.processEvents()

            fake_svc.apply_settings.assert_called_once()
            applied = fake_svc.apply_settings.call_args[0][0]
            self.assertFalse(applied.auto_lock_enabled)
            fake_svc.clear_profile.assert_called_once_with()
            self.assertFalse(ov._widgets[("face_lock", "clear_profile")].isChecked())
            self.assertIn(("face_lock", {"clear_profile": False}), saved_calls)
        finally:
            ov.deleteLater()

    def test_face_lock_plugin_requires_pin_when_non_owner_present(self) -> None:
        from PyQt6.QtWidgets import QApplication
        from gui.overlays import PluginSettingsOverlay
        from memory import config_manager

        app = QApplication.instance() or QApplication([])
        fake_store = MagicMock()
        fake_store.has_non_owner.return_value = True
        orig_store = face_lock._PERSON_STORE
        orig_prompt = face_lock._PIN_PROMPT
        try:
            face_lock.configure(person_store=fake_store, pin_prompt=lambda: False)
            rec = plugin_loader._validate(face_lock, "face_lock.py")
            reg = plugin_loader.PluginRegistry({"face_lock": rec}, logger=lambda _m: None)
            with (
                patch.object(plugin_loader, "get_plugin_enabled", return_value=True),
                patch.object(plugin_loader, "get_plugin_config", return_value={"auto_lock_enabled": True}),
            ):
                schemas = reg.settings_schemas()

            saved_calls: list[tuple[str, dict]] = []
            ov = PluginSettingsOverlay(schemas)
            try:
                ov._widgets[("face_lock", "auto_lock_enabled")].setChecked(False)
                with (
                    patch.object(face_lock.inputlock, "has_pin", return_value=True),
                    patch.object(config_manager, "save_plugin_config", side_effect=lambda n, v: saved_calls.append((n, v))),
                ):
                    ov._save_all()
                    app.processEvents()
                self.assertEqual(saved_calls, [])
                self.assertIn("PIN", ov._status_labels["face_lock"].text())
            finally:
                ov.deleteLater()
        finally:
            face_lock._PERSON_STORE = orig_store
            face_lock._PIN_PROMPT = orig_prompt


if __name__ == "__main__":
    unittest.main()
