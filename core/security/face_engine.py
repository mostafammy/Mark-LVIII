"""OpenCV YuNet + SFace adapter implementing core.security.ports.FaceEngine."""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np

from core.paths import resource
from core.security.ports import Face, FaceEngine
from core.security.vectors import l2_normalize

_DEFAULT_INPUT_SIZE: tuple[int, int] = (320, 320)


class OpenCvFaceEngine(FaceEngine):
    """YuNet face detector and SFace 128-D face embedder backed by OpenCV DNN."""

    MODEL_ID = "sface_2021dec_int8"
    DIM = 128

    def __init__(
        self,
        det_path: Path | None = None,
        rec_path: Path | None = None,
        min_score: float = 0.8,
    ) -> None:
        det = (
            Path(det_path)
            if det_path is not None
            else resource("models", "face", "face_detection_yunet_2023mar.onnx")
        )
        rec = (
            Path(rec_path)
            if rec_path is not None
            else resource("models", "face", "face_recognition_sface_2021dec_int8.onnx")
        )
        if not det.is_file():
            raise FileNotFoundError(f"Face detection model not found: {det}")
        if not rec.is_file():
            raise FileNotFoundError(f"Face recognition model not found: {rec}")

        import cv2

        self._det = cv2.FaceDetectorYN.create(str(det), "", _DEFAULT_INPUT_SIZE)
        self._rec = cv2.FaceRecognizerSF.create(str(rec), "")
        self._min_score = float(min_score)
        self._input_size: tuple[int, int] = _DEFAULT_INPUT_SIZE
        self._lock = threading.Lock()

    def detect(self, frame: np.ndarray) -> list[Face]:
        """Detect faces in a BGR frame and filter by min_score."""
        if frame is None or frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            return []

        size = (int(frame.shape[1]), int(frame.shape[0]))
        with self._lock:
            if size != self._input_size:
                self._det.setInputSize(size)
                self._input_size = size
            _, rows = self._det.detect(frame)

        if rows is None:
            return []

        faces: list[Face] = []
        for row in rows:
            score = float(row[-1])
            if score < self._min_score:
                continue
            box = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
            faces.append(Face(box=box, score=score, raw=row))
        return faces

    def embed(self, frame: np.ndarray, face: Face) -> np.ndarray:
        """Align, extract, and L2-normalize a 128-D float32 SFace embedding."""
        if face.raw is None:
            raise ValueError("Face.raw must contain a YuNet detection row for embedding extraction")

        with self._lock:
            aligned = self._rec.alignCrop(frame, face.raw)
            feat = self._rec.feature(aligned)

        return l2_normalize(np.asarray(feat, dtype=np.float32).reshape(-1))
