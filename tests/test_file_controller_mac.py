"""Unit tests for macOS Spotlight search and Trash undo in actions.file_controller."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import actions.file_controller as fc
from core import undo as undo_mod


class FileControllerMacTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        with undo_mod._lock:
            self._saved_undo = list(undo_mod._stack)
            undo_mod._stack.clear()

    def tearDown(self) -> None:
        with undo_mod._lock:
            undo_mod._stack.clear()
            undo_mod._stack.extend(self._saved_undo)
        self._tmp.cleanup()

    def test_find_files_uses_mdfind_on_darwin(self) -> None:
        sub = self.tmp_path / "projects"
        sub.mkdir()
        f1 = sub / "report_q1.pdf"
        f2 = sub / "report_q2.pdf"
        f1.write_text("q1", encoding="utf-8")
        f2.write_text("q22", encoding="utf-8")

        completed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=0,
            stdout=f"{f1}\n{f2}\n",
            stderr="",
        )

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=completed) as run_mock:
            out = fc.find_files(name="report", extension=".pdf", path=str(self.tmp_path), max_results=20)

        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[0], "/usr/bin/mdfind")
        self.assertEqual(cmd[1:3], ["-onlyin", str(self.tmp_path)])
        self.assertIn("kMDItemFSName ==", cmd[3])
        self.assertEqual(run_mock.call_args.kwargs.get("timeout"), 4.0)

        expected = (
            "Found 2 file(s):\n"
            f"📄 {f1.name} ({fc._format_size(f1.stat().st_size)}) — {f1.parent}\n"
            f"📄 {f2.name} ({fc._format_size(f2.stat().st_size)}) — {f2.parent}"
        )
        self.assertEqual(out, expected)

    def test_find_files_escapes_spotlight_metacharacters(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=0,
            stdout="",
            stderr="",
        )

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=completed) as run_mock:
            fc.find_files(name='foo"bar*()\n', path=str(self.tmp_path))

        run_mock.assert_called_once()
        query = run_mock.call_args.args[0][3]
        self.assertNotIn("\n", query)
        self.assertNotIn("\r", query)
        self.assertIn(r'foo\"bar\*()', query)
        self.assertEqual(query, r"kMDItemFSName == '*foo\"bar\*()*'cd")

    def test_find_files_escapes_backslash_single_quote_and_question_mark(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=0,
            stdout="",
            stderr="",
        )

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=completed) as run_mock:
            fc.find_files(name="a\\b'c?\r\n", path=str(self.tmp_path))

        query = run_mock.call_args.args[0][3]
        self.assertNotIn("\r", query)
        self.assertNotIn("\n", query)
        self.assertEqual(query, r"kMDItemFSName == '*a\\b\'c\?*'cd")

    def test_find_files_falls_back_to_rglob_when_mdfind_fails(self) -> None:
        target = self.tmp_path / "nested" / "notes_mac.txt"
        target.parent.mkdir()
        target.write_text("fallback content", encoding="utf-8")

        failed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=1,
            stdout="",
            stderr="mdfind failed",
        )

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=failed):
            out = fc.find_files(name="notes_mac", path=str(self.tmp_path))

        self.assertTrue(out.startswith("Found 1 file(s):"))
        self.assertIn("notes_mac.txt", out)

    def test_find_files_dotless_extension_spotlight_and_rglob(self) -> None:
        pdf_file = self.tmp_path / "summary.pdf"
        txt_file = self.tmp_path / "notes.txt"
        pdf_file.write_text("pdf", encoding="utf-8")
        txt_file.write_text("txt", encoding="utf-8")

        completed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=0,
            stdout=f"{pdf_file}\n{txt_file}\n",
            stderr="",
        )
        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=completed):
            spotlight_out = fc.find_files(extension="pdf", path=str(self.tmp_path))

        self.assertTrue(spotlight_out.startswith("Found 1 file(s):"), spotlight_out)
        self.assertIn("summary.pdf", spotlight_out)
        self.assertNotIn("notes.txt", spotlight_out)

        failed = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=1,
            stdout="",
            stderr="mdfind failed",
        )
        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run", return_value=failed):
            rglob_out = fc.find_files(extension="pdf", path=str(self.tmp_path))

        self.assertTrue(rglob_out.startswith("Found 1 file(s):"), rglob_out)
        self.assertIn("summary.pdf", rglob_out)
        self.assertNotIn("notes.txt", rglob_out)

    def test_mac_trash_undo_restores_file_when_tracked(self) -> None:
        home = self.tmp_path / "home"
        trash = home / ".Trash"
        docs = home / "Documents"
        trash.mkdir(parents=True)
        docs.mkdir(parents=True)

        original = docs / "secret.txt"
        original.write_text("important data", encoding="utf-8")
        trashed_path = trash / "secret.txt"
        shutil.move(str(original), str(trashed_path))

        with patch.object(fc, "_OS", "Darwin"):
            msg = fc._restore_from_trash(original, trashed_path)

        self.assertTrue(original.exists())
        self.assertEqual(original.read_text(encoding="utf-8"), "important data")
        self.assertFalse(trashed_path.exists())
        self.assertIn("restored", msg.lower())

    def test_mac_trash_undo_refuses_overwrite_if_original_recreated(self) -> None:
        home = self.tmp_path / "home"
        trash = home / ".Trash"
        docs = home / "Documents"
        trash.mkdir(parents=True)
        docs.mkdir(parents=True)

        original = docs / "secret.txt"
        original.write_text("recreated content", encoding="utf-8")
        trashed_path = trash / "secret.txt"
        trashed_path.write_text("trashed content", encoding="utf-8")

        with patch.object(fc, "_OS", "Darwin"):
            msg = fc._restore_from_trash(original, trashed_path)

        self.assertTrue(original.exists())
        self.assertTrue(trashed_path.exists())
        self.assertEqual(original.read_text(encoding="utf-8"), "recreated content")
        self.assertEqual(trashed_path.read_text(encoding="utf-8"), "trashed content")
        self.assertIn("already exists", msg.lower())

    def test_delete_file_tracks_renamed_mac_trash_entry_and_undoes(self) -> None:
        home = self.tmp_path / "home"
        trash = home / ".Trash"
        docs = home / "Documents"
        trash.mkdir(parents=True)
        docs.mkdir(parents=True)

        # Existing older entry in Trash forces macOS-style rename for new item
        (trash / "report.txt").write_text("older trashed", encoding="utf-8")
        original = docs / "report.txt"
        original.write_text("fresh version", encoding="utf-8")

        def fake_send2trash(path_str: str) -> None:
            src = Path(path_str)
            dst = trash / "report 2.txt"
            shutil.move(str(src), str(dst))

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [home]), \
             patch.object(fc, "_SEND2TRASH", True), \
             patch.object(Path, "home", return_value=home), \
             patch("actions.file_controller.send2trash.send2trash", side_effect=fake_send2trash):
            del_msg = fc.delete_file(str(original))

        self.assertIn("Moved to Trash", del_msg)
        self.assertFalse(original.exists())
        self.assertTrue((trash / "report 2.txt").exists())

        with patch.object(fc, "_OS", "Darwin"):
            undo_msg = undo_mod.undo_last()

        self.assertIn("restored", undo_msg.lower())
        self.assertTrue(original.exists())
        self.assertEqual(original.read_text(encoding="utf-8"), "fresh version")
        self.assertFalse((trash / "report 2.txt").exists())
        self.assertTrue((trash / "report.txt").exists())

    def test_find_files_falls_back_on_mdfind_timeout_and_filters_unsafe_paths(self) -> None:
        safe_dir = self.tmp_path / "safe"
        outside_dir = self.tmp_path / "outside"
        safe_dir.mkdir()
        outside_dir.mkdir()
        safe_file = safe_dir / "budget.txt"
        outside_file = outside_dir / "budget.txt"
        safe_file.write_text("ok", encoding="utf-8")
        outside_file.write_text("nope", encoding="utf-8")

        completed_unsafe = subprocess.CompletedProcess(
            args=["/usr/bin/mdfind"],
            returncode=0,
            stdout=f"{outside_file}\n{safe_file}\n",
            stderr="",
        )
        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [safe_dir]), \
             patch("actions.file_controller.subprocess.run", return_value=completed_unsafe):
            out = fc.find_files(name="budget", path=str(safe_dir))

        self.assertTrue(out.startswith("Found 1 file(s):"))
        self.assertIn(str(safe_dir), out)
        self.assertNotIn(str(outside_dir), out)

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [safe_dir]), \
             patch("actions.file_controller.subprocess.run", side_effect=subprocess.TimeoutExpired("mdfind", 4.0)):
            out_timeout = fc.find_files(name="budget", path=str(safe_dir))

        self.assertTrue(out_timeout.startswith("Found 1 file(s):"))
        self.assertIn("budget.txt", out_timeout)

    def test_non_darwin_preserves_rglob_and_generic_restore_message(self) -> None:
        target = self.tmp_path / "linux_note.txt"
        target.write_text("hi", encoding="utf-8")

        with patch.object(fc, "_OS", "Linux"), \
             patch.object(fc, "_SAFE_ROOTS", [self.tmp_path]), \
             patch("actions.file_controller.subprocess.run") as run_mock:
            out = fc.find_files(name="linux_note", path=str(self.tmp_path))
            restore_msg = fc._restore_from_trash(target, self.tmp_path / "trashed")

        run_mock.assert_not_called()
        self.assertIn("linux_note.txt", out)
        self.assertIn("Recycle Bin", restore_msg)

    def test_find_new_trash_entry_ignores_unrelated_single_entry(self) -> None:
        home = self.tmp_path / "home"
        trash = home / ".Trash"
        docs = home / "Documents"
        external_trash = self.tmp_path / "external_volume_trash"
        trash.mkdir(parents=True)
        docs.mkdir(parents=True)
        external_trash.mkdir(parents=True)

        original = docs / "budget.csv"
        original.write_text("my budget", encoding="utf-8")
        unrelated = trash / "other_unrelated.png"

        self.assertIsNone(
            fc._find_new_trash_entry(trash, set(), original)
        )
        unrelated.write_text("not budget", encoding="utf-8")
        self.assertIsNone(
            fc._find_new_trash_entry(trash, set(), original)
        )

        # Also verify end-to-end delete_file + undo_last never touches the unrelated entry
        unrelated.unlink()

        def fake_send2trash_other_volume(path_str: str) -> None:
            shutil.move(path_str, str(external_trash / "budget.csv"))
            unrelated.write_text("unrelated file", encoding="utf-8")

        with patch.object(fc, "_OS", "Darwin"), \
             patch.object(fc, "_SAFE_ROOTS", [home]), \
             patch.object(fc, "_SEND2TRASH", True), \
             patch.object(Path, "home", return_value=home), \
             patch("actions.file_controller.send2trash.send2trash", side_effect=fake_send2trash_other_volume):
            del_msg = fc.delete_file(str(original))

        self.assertIn("Moved to Trash", del_msg)
        with patch.object(fc, "_OS", "Darwin"):
            undo_msg = undo_mod.undo_last()

        self.assertFalse(original.exists())
        self.assertTrue(unrelated.exists())
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "unrelated file")
        self.assertIn("could not pull it back", undo_msg.lower())


if __name__ == "__main__":
    unittest.main()
