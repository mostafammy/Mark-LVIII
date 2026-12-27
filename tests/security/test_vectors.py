"""Tests for vector math and sensitivity presets."""

from __future__ import annotations

import unittest

import numpy as np

from core.security.sensitivity import FACE_THRESHOLDS, VOICE_THRESHOLDS, Sensitivity
from core.security.vectors import best_score, centroid, cosine, l2_normalize


class VectorTests(unittest.TestCase):
    def test_cosine_identical_is_one(self) -> None:
        v = l2_normalize(np.array([3.0, 4.0]))
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)

    def test_cosine_orthogonal_is_zero(self) -> None:
        self.assertAlmostEqual(
            cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])),
            0.0,
            places=6,
        )

    def test_zero_vector_normalizes_without_nan(self) -> None:
        normed = l2_normalize(np.zeros(4))
        self.assertFalse(np.isnan(normed).any())
        self.assertEqual(float(np.linalg.norm(normed)), 0.0)

    def test_best_score_takes_max_of_centroid_and_samples(self) -> None:
        s = [l2_normalize(np.array([1.0, 0.0])), l2_normalize(np.array([0.0, 1.0]))]
        self.assertAlmostEqual(best_score(s[0], s, centroid(s)), 1.0, places=6)

    def test_centroid_accepts_2d_numpy_array(self) -> None:
        arr = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        c = centroid(arr)
        self.assertEqual(c.shape, (2,))
        self.assertAlmostEqual(float(np.linalg.norm(c)), 1.0, places=5)

    def test_sensitivity_parse_unknown_defaults_balanced(self) -> None:
        self.assertIs(Sensitivity.parse("weird"), Sensitivity.BALANCED)
        self.assertIs(Sensitivity.parse(None), Sensitivity.BALANCED)
        self.assertEqual(FACE_THRESHOLDS[Sensitivity.parse("Strict")], 0.48)
        self.assertEqual(FACE_THRESHOLDS[Sensitivity.STANDARD], 0.38)
        self.assertEqual(FACE_THRESHOLDS[Sensitivity.BALANCED], 0.42)
        self.assertEqual(VOICE_THRESHOLDS[Sensitivity.STANDARD], 0.40)
        self.assertEqual(VOICE_THRESHOLDS[Sensitivity.BALANCED], 0.46)
        self.assertEqual(VOICE_THRESHOLDS[Sensitivity.STRICT], 0.54)


if __name__ == "__main__":
    unittest.main()
