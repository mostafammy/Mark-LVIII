"""Tests for the OpenCV YuNet + SFace face engine adapter."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import MagicMock

import numpy as np

from core.security import face_engine
from core.security.face_engine import OpenCvFaceEngine
from core.security.ports import Face, FaceEngine


class OpenCvFaceEngineTests(unittest.TestCase):
    def test_cv2_not_imported_at_module_level(self) -> None:
        self.assertNotIn("cv2", vars(face_engine))

    def test_constants_and_protocol(self) -> None:
        self.assertEqual(OpenCvFaceEngine.MODEL_ID, "sface_2021dec_int8")
        self.assertEqual(OpenCvFaceEngine.DIM, 128)
        self.assertIsInstance(OpenCvFaceEngine(), FaceEngine)

    def test_blank_frame_has_no_faces(self) -> None:
        self.assertEqual(
            OpenCvFaceEngine().detect(np.zeros((480, 640, 3), np.uint8)),
            [],
        )

    def test_missing_model_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            OpenCvFaceEngine(det_path=Path("/nonexistent.onnx"))
        with self.assertRaises(FileNotFoundError):
            OpenCvFaceEngine(rec_path=Path("/nonexistent_rec.onnx"))

    def test_detect_handles_frame_size_change(self) -> None:
        eng = OpenCvFaceEngine()
        self.assertEqual(eng.detect(np.zeros((240, 320, 3), np.uint8)), [])
        self.assertEqual(eng.detect(np.zeros((720, 1280, 3), np.uint8)), [])

    def test_detect_filters_by_min_score_and_maps_face(self) -> None:
        eng = OpenCvFaceEngine(min_score=0.8)
        rows = np.array(
            [
                [10.2, 20.8, 50.1, 60.9, 20, 35, 45, 35, 32, 48, 22, 60, 42, 60, 0.79],
                [100.0, 120.0, 80.0, 90.0, 120, 145, 160, 145, 140, 165, 125, 185, 155, 185, 0.92],
            ],
            dtype=np.float32,
        )
        fake_det = MagicMock()
        fake_det.detect.return_value = (1, rows)
        eng._det = fake_det

        faces = eng.detect(np.zeros((240, 320, 3), np.uint8))
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0].box, (100, 120, 80, 90))
        self.assertAlmostEqual(faces[0].score, 0.92, places=5)
        np.testing.assert_array_equal(faces[0].raw, rows[1])
        fake_det.setInputSize.assert_called_once_with((320, 240))

        fake_det.setInputSize.reset_mock()
        eng.detect(np.zeros((240, 320, 3), np.uint8))
        fake_det.setInputSize.assert_not_called()

        eng.detect(np.zeros((480, 640, 3), np.uint8))
        fake_det.setInputSize.assert_called_once_with((640, 480))

    def test_embed_returns_normalized_128d_float32_vector(self) -> None:
        eng = OpenCvFaceEngine()
        frame = np.zeros((240, 320, 3), np.uint8)
        raw = np.array(
            [60, 40, 100, 120, 90, 85, 130, 85, 110, 110, 95, 135, 125, 135, 0.95],
            dtype=np.float32,
        )
        face = Face(box=(60, 40, 100, 120), score=0.95, raw=raw)

        vec = eng.embed(frame, face)
        self.assertEqual(vec.shape, (OpenCvFaceEngine.DIM,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_embed_requires_raw_payload(self) -> None:
        eng = OpenCvFaceEngine()
        with self.assertRaises(ValueError):
            eng.embed(np.zeros((240, 320, 3), np.uint8), Face(box=(0, 0, 10, 10), score=0.9))


if __name__ == "__main__":
    unittest.main()
