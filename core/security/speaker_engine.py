"""Local speaker verification engine backed by sherpa-onnx WeSpeaker ResNet34."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Callable

import numpy as np

from core import paths
from core.security.ports import SpeakerEmbedder
from core.security.vectors import l2_normalize

MODEL_ID = "wespeaker_en_voxceleb_resnet34"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"
)
MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34.onnx")
_MIN_MODEL_BYTES = 1_000_000
_DEFAULT_DIM = 256


def is_installed() -> bool:
    """Return True if the sherpa_onnx package is importable without importing it."""
    try:
        return importlib.util.find_spec("sherpa_onnx") is not None
    except Exception:
        return False


def is_ready(model_path: Path | str | None = None) -> bool:
    """Return True if sherpa_onnx is installed and the speaker model file is >= 1 MB."""
    if not is_installed():
        return False
    target = Path(model_path) if model_path is not None else MODEL_PATH
    try:
        return target.is_file() and target.stat().st_size >= _MIN_MODEL_BYTES
    except OSError:
        return False


def _install_package(logger: Callable[[str], None], tell: Callable[[str], None]) -> tuple[bool, str]:
    """Install sherpa-onnx via pip_install_argv; return (ok, error_message)."""
    argv = paths.pip_install_argv("sherpa-onnx")
    if argv is None:
        msg = paths.missing_hint("sherpa-onnx")
        logger(f"Voice Lock: {msg}")
        return False, msg

    logger("Voice Lock: installing sherpa-onnx (one-time)...")
    tell("Voice Lock: installing sherpa-onnx (one-time)...")
    if importlib.util.find_spec("pip") is None and len(argv) >= 3 and argv[1:3] == ["-m", "pip"]:
        subprocess.run(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    res = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        lines = (res.stderr or res.stdout or "").strip().splitlines()
        tail = lines[-1] if lines else "unknown error"
        logger(f"Voice Lock: pip install failed — {tail[:200]}")
        return False, f"pip install failed: {tail[:160]}"
    importlib.invalidate_caches()
    return True, ""


def _download_model(
    target: Path,
    logger: Callable[[str], None],
    tell: Callable[[str], None],
) -> tuple[bool, str]:
    """Stream-download the speaker model to a .part file and atomically rename."""
    import requests

    logger("Voice Lock: downloading speaker model (~25 MB)...")
    tell("Voice Lock: downloading speaker model (~25 MB)...")
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")
    try:
        with requests.get(MODEL_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(part_path, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)
        if not part_path.is_file() or part_path.stat().st_size < _MIN_MODEL_BYTES:
            part_path.unlink(missing_ok=True)
            return False, "downloaded speaker model was incomplete or too small."
        os.replace(part_path, target)
        return True, ""
    except Exception as exc:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        logger(f"Voice Lock: model download failed — {exc}")
        return False, f"model download failed: {exc}"


def install_and_download(
    logger: Callable[[str], None] = print,
    notify: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Install sherpa-onnx if missing, download the speaker model, and trial-load it."""
    tell = notify or (lambda _msg: None)
    try:
        if not is_installed():
            ok, err = _install_package(logger, tell)
            if not ok:
                return False, err

        if not (MODEL_PATH.is_file() and MODEL_PATH.stat().st_size >= _MIN_MODEL_BYTES):
            ok, err = _download_model(MODEL_PATH, logger, tell)
            if not ok:
                return False, err

        if not is_ready():
            return False, "installed, but speaker model files are missing or incomplete."

        try:
            embedder = SherpaSpeakerEmbedder()
            embedder._load_extractor()
        except Exception as exc:
            logger(f"Voice Lock: trial-load failed — {exc}")
            return False, f"installed, but speaker model failed to load: {exc}"

        logger("Voice Lock: ready.")
        tell("Voice Lock ready.")
        return True, "Voice Lock installed and ready."
    except Exception as exc:
        logger(f"Voice Lock: setup error — {exc}")
        return False, f"setup error: {exc}"


class SherpaSpeakerEmbedder(SpeakerEmbedder):
    """Lazy-loading sherpa-onnx speaker embedding extractor."""

    MODEL_ID = MODEL_ID
    DIM = _DEFAULT_DIM

    def __init__(
        self,
        model_path: Path | str | None = None,
        num_threads: int = 2,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else MODEL_PATH
        self._num_threads = int(num_threads)
        self._extractor: Any = None
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        """Embedding dimension (256 for WeSpeaker ResNet34, or loaded extractor dim)."""
        if self._extractor is not None:
            return int(self._extractor.dim)
        return self.DIM

    def ready(self) -> bool:
        """Return True iff sherpa_onnx is installed and the ONNX model file is >= 1 MB."""
        return is_ready(self._model_path)

    def _load_extractor(self) -> Any:
        """Lazy-import sherpa_onnx and initialize SpeakerEmbeddingExtractor."""
        with self._lock:
            if self._extractor is not None:
                return self._extractor
            import sherpa_onnx

            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self._model_path),
                num_threads=self._num_threads,
                debug=False,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            return self._extractor

    def embed(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray | None:
        """Extract an L2-normalized speaker embedding from int16 or float32 mono PCM."""
        if not self.ready() or pcm is None:
            return None
        arr = np.asarray(pcm)
        if arr.size == 0:
            return None
        if arr.ndim > 1:
            arr = arr[:, 0]
        if np.issubdtype(arr.dtype, np.integer):
            waveform = (arr.astype(np.float32) / 32768.0).reshape(-1)
        else:
            waveform = arr.astype(np.float32, copy=False).reshape(-1)
        if waveform.size == 0:
            return None

        try:
            extractor = self._load_extractor()
            with self._lock:
                stream = extractor.create_stream()
                stream.accept_waveform(sample_rate=int(sample_rate), waveform=waveform)
                stream.input_finished()
                if not extractor.is_ready(stream):
                    return None
                raw = extractor.compute(stream)
        except Exception:
            return None

        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) <= 1e-12:
            return None
        return l2_normalize(vec)
