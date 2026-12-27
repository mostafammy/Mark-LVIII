"""Local speaker verification engine backed by sherpa-onnx WeSpeaker ResNet34-LM and Silero VAD."""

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
from core.security.audio_prep import preprocess_pcm, trim_boundaries
from core.security.ports import SpeakerEmbedder
from core.security.vectors import l2_normalize

MODEL_ID = "wespeaker_en_voxceleb_resnet34_LM"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
)
MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34_LM.onnx")
LEGACY_MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34.onnx")
VAD_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
VAD_MODEL_PATH = paths.data("models", "voice", "silero_vad.onnx")

_MIN_MODEL_BYTES = 1_000_000
_MIN_VAD_BYTES = 200_000
_DEFAULT_DIM = 256
_DOWNLOAD_TIMEOUT_S = 60
_DOWNLOAD_CHUNK_BYTES = 65536
_SPEAKER_LABEL = "speaker model (~25 MB)"
_VAD_LABEL = "Silero VAD model (~2 MB)"


def _file_ready(target: Path, min_bytes: int) -> bool:
    """Return True if `target` is a regular file with at least `min_bytes` bytes."""
    try:
        return target.is_file() and target.stat().st_size >= min_bytes
    except OSError:
        return False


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
    return _file_ready(target, _MIN_MODEL_BYTES)


def is_vad_ready(vad_model_path: Path | str | None = None) -> bool:
    """Return True if sherpa_onnx is installed and the Silero VAD model file is >= 200 KB."""
    if not is_installed():
        return False
    target = Path(vad_model_path) if vad_model_path is not None else VAD_MODEL_PATH
    return _file_ready(target, _MIN_VAD_BYTES)


def has_legacy_model() -> bool:
    """Return True only when the legacy ResNet34 model exists and ResNet34-LM is missing."""
    try:
        return LEGACY_MODEL_PATH.is_file() and not MODEL_PATH.is_file()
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


def _download_file(
    url: str,
    target: Path,
    min_bytes: int,
    label: str,
    logger: Callable[[str], None],
    tell: Callable[[str], None],
) -> tuple[bool, str]:
    """Stream-download `url` to a `.part` file, verify size, and atomically rename."""
    import requests

    msg = f"Voice Lock: downloading {label}..."
    logger(msg)
    tell(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=_DOWNLOAD_TIMEOUT_S) as resp:
            resp.raise_for_status()
            with open(part_path, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                    if chunk:
                        handle.write(chunk)
        if not _file_ready(part_path, min_bytes):
            part_path.unlink(missing_ok=True)
            return False, f"downloaded {label} was incomplete or too small."
        os.replace(part_path, target)
        return True, ""
    except Exception as exc:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        logger(f"Voice Lock: {label} download failed — {exc}")
        return False, f"{label} download failed: {exc}"


def _download_model(
    target: Path,
    logger: Callable[[str], None],
    tell: Callable[[str], None],
) -> tuple[bool, str]:
    """Stream-download the speaker model to a .part file and atomically rename."""
    return _download_file(MODEL_URL, target, _MIN_MODEL_BYTES, _SPEAKER_LABEL, logger, tell)


def _ensure_asset(
    url: str,
    target: Path,
    min_bytes: int,
    label: str,
    logger: Callable[[str], None],
    tell: Callable[[str], None],
) -> tuple[bool, str]:
    """Download an ONNX asset if missing or smaller than `min_bytes`."""
    if _file_ready(target, min_bytes):
        return True, ""
    return _download_file(url, target, min_bytes, label, logger, tell)


def _trial_load_models(logger: Callable[[str], None]) -> tuple[bool, str]:
    """Trial-load both the speaker extractor and Silero VAD to verify ONNX assets."""
    try:
        embedder = SherpaSpeakerEmbedder(model_path=MODEL_PATH)
        embedder._load_extractor()
    except Exception as exc:
        logger(f"Voice Lock: trial-load failed — {exc}")
        return False, f"installed, but speaker model failed to load: {exc}"

    try:
        from core.security.vad import SileroVad

        SileroVad(VAD_MODEL_PATH)
    except Exception as exc:
        logger(f"Voice Lock: VAD trial-load failed — {exc}")
        return False, f"installed, but Silero VAD model failed to load: {exc}"

    return True, ""


def install_and_download(
    logger: Callable[[str], None] = print,
    notify: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    """Install sherpa-onnx if missing, download speaker + VAD models, and trial-load both."""
    tell = notify or (lambda _msg: None)
    try:
        if not is_installed():
            ok, err = _install_package(logger, tell)
            if not ok:
                return False, err

        ok, err = _ensure_asset(MODEL_URL, MODEL_PATH, _MIN_MODEL_BYTES, _SPEAKER_LABEL, logger, tell)
        if not ok:
            return False, err

        ok, err = _ensure_asset(VAD_MODEL_URL, VAD_MODEL_PATH, _MIN_VAD_BYTES, _VAD_LABEL, logger, tell)
        if not ok:
            return False, err

        if not is_ready():
            return False, "installed, but speaker model files are missing or incomplete."
        if not is_vad_ready():
            return False, "installed, but Silero VAD model file is missing or incomplete."

        ok, err = _trial_load_models(logger)
        if not ok:
            return False, err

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
        """Embedding dimension (256 for WeSpeaker ResNet34-LM, or loaded extractor dim)."""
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
        sr = int(sample_rate)
        waveform = preprocess_pcm(pcm, sample_rate=sr)
        if waveform.size == 0:
            return None
        waveform = trim_boundaries(waveform, sample_rate=sr)
        if waveform.size == 0:
            return None

        try:
            extractor = self._load_extractor()
            with self._lock:
                stream = extractor.create_stream()
                stream.accept_waveform(sample_rate=sr, waveform=waveform)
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
