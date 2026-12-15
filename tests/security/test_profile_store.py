"""Tests for BiometricProfile and ProfileStore."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

import numpy as np

from core.security.profile_store import BiometricProfile, ProfileStore


class ProfileStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.profile_path = self.tmp_dir / "owner_face.json"
        self.store = ProfileStore(
            path=self.profile_path,
            kind="face",
            model_id="sface-2021dec",
            dim=128,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_round_trip_normalizes_and_computes_centroid(self) -> None:
        rng = np.random.default_rng(42)
        raw_samples = [rng.normal(size=128).astype(np.float32) * 5.0 for _ in range(3)]

        saved = self.store.save(raw_samples)
        loaded = self.store.load()

        self.assertIsInstance(saved, BiometricProfile)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.schema, 1)
        self.assertEqual(loaded.kind, "face")
        self.assertEqual(loaded.model_id, "sface-2021dec")
        self.assertEqual(loaded.dim, 128)
        self.assertEqual(len(loaded.samples), 3)
        for sample in loaded.samples:
            self.assertEqual(sample.shape, (128,))
            self.assertAlmostEqual(float(np.linalg.norm(sample)), 1.0, places=5)
        self.assertEqual(loaded.centroid.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(loaded.centroid)), 1.0, places=5)
        self.assertTrue(self.store.exists())

    @unittest.skipIf(sys.platform == "win32", "POSIX file permissions only")
    def test_file_mode_is_0600(self) -> None:
        rng = np.random.default_rng(7)
        self.store.save([rng.normal(size=128).astype(np.float32)])
        mode = stat.S_IMODE(os.stat(self.profile_path).st_mode)
        self.assertEqual(mode, 0o600)

    def test_save_is_atomic_no_tmp_left(self) -> None:
        rng = np.random.default_rng(9)
        self.store.save([rng.normal(size=128).astype(np.float32)])
        entries = sorted(p.name for p in self.tmp_dir.iterdir())
        self.assertEqual(entries, ["owner_face.json"])

    def test_corrupt_profile_is_not_enrolled(self) -> None:
        self.profile_path.write_text("{not json", encoding="utf-8")
        self.assertIsNone(self.store.load())
        self.assertFalse(self.store.exists())

    def test_model_mismatch_is_not_enrolled(self) -> None:
        rng = np.random.default_rng(11)
        store_a = ProfileStore(self.profile_path, kind="face", model_id="a", dim=128)
        store_b = ProfileStore(self.profile_path, kind="face", model_id="b", dim=128)
        store_a.save([rng.normal(size=128).astype(np.float32)])
        self.assertIsNone(store_b.load())
        self.assertFalse(store_b.exists())

    def test_wrong_dim_is_not_enrolled(self) -> None:
        rng = np.random.default_rng(13)
        store_64 = ProfileStore(self.profile_path, kind="face", model_id="m", dim=64)
        store_128 = ProfileStore(self.profile_path, kind="face", model_id="m", dim=128)
        store_64.save([rng.normal(size=64).astype(np.float32)])
        self.assertIsNone(store_128.load())
        self.assertFalse(store_128.exists())

    def test_save_rejects_empty_samples(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save([])

    def test_save_accepts_2d_numpy_array(self) -> None:
        rng = np.random.default_rng(19)
        arr = rng.normal(size=(2, 128)).astype(np.float32)
        prof = self.store.save(arr)
        self.assertEqual(len(prof.samples), 2)

    def test_clear_removes_file(self) -> None:
        rng = np.random.default_rng(17)
        self.store.save([rng.normal(size=128).astype(np.float32)])
        self.assertTrue(self.store.clear())
        self.assertFalse(self.store.exists())
        self.assertFalse(self.store.clear())


if __name__ == "__main__":
    unittest.main()
