"""Voice activity detection strategies (Silero neural VAD and bounded energy VAD)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from core.security.ports import VadDetector

_DEFAULT_SAMPLE_RATE = 16000
_SILERO_WINDOW_SIZE = 512
_SILERO_BUFFER_SECONDS = 60.0
_INT16_SCALE = 32768.0

_DEFAULT_FLOOR_INIT = 220.0
_DEFAULT_RATIO = 2.6
_DEFAULT_MIN_RMS = 180.0
_DEFAULT_ALPHA_UP = 0.01
_DEFAULT_ALPHA_DOWN = 0.08
_DEFAULT_MAX_FLOOR = 900.0


def _to_mono_float32(block: np.ndarray | None) -> np.ndarray:
    """Convert mono or multi-channel int16/float PCM to 1-D float32 in [-1, 1]."""
    if block is None:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(block)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / _INT16_SCALE).reshape(-1)
    return arr.astype(np.float32, copy=False).reshape(-1)


class SileroVad:
    """Neural voice activity detector backed by sherpa-onnx Silero VAD."""

    def __init__(
        self,
        model_path: Path | str,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        *,
        threshold: float = 0.45,
        min_silence_duration: float = 0.25,
        min_speech_duration: float = 0.10,
        max_speech_duration: float = 30.0,
        window_size: int = _SILERO_WINDOW_SIZE,
    ) -> None:
        import sherpa_onnx

        self._sample_rate = int(sample_rate)
        self._window_size = max(1, int(window_size))
        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(model_path),
            threshold=float(threshold),
            min_silence_duration=float(min_silence_duration),
            min_speech_duration=float(min_speech_duration),
            window_size=self._window_size,
            max_speech_duration=float(max_speech_duration),
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=self._sample_rate,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        self._vad: Any = sherpa_onnx.VoiceActivityDetector(
            vad_cfg,
            buffer_size_in_seconds=_SILERO_BUFFER_SECONDS,
        )
        self._pending = np.empty(0, dtype=np.float32)
        self._lock = threading.Lock()

    def _drain_segments(self) -> None:
        """Discard completed queued speech segments to keep VAD memory bounded."""
        while not self._vad.empty():
            self._vad.pop()

    def is_speech(self, block: np.ndarray) -> bool:
        """Buffer incoming samples into fixed Silero windows and report speech activity."""
        waveform = _to_mono_float32(block)
        if waveform.size == 0:
            return False
        with self._lock:
            self._pending = (
                np.concatenate((self._pending, waveform))
                if self._pending.size > 0
                else waveform
            )
            detected = False
            while self._pending.size >= self._window_size:
                chunk = self._pending[: self._window_size]
                self._pending = self._pending[self._window_size :]
                self._vad.accept_waveform(chunk)
                if self._vad.is_speech_detected():
                    detected = True
                self._drain_segments()
            if not detected and self._vad.is_speech_detected():
                detected = True
            return detected

    def reset(self) -> None:
        """Clear pending samples and reset Silero internal RNN state."""
        with self._lock:
            self._pending = np.empty(0, dtype=np.float32)
            self._vad.reset()


class AdaptiveEnergyVad:
    """Bounded asymmetric-EMA energy VAD with DC offset removal."""

    def __init__(
        self,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
        floor_init: float = _DEFAULT_FLOOR_INIT,
        ratio: float = _DEFAULT_RATIO,
        min_rms: float = _DEFAULT_MIN_RMS,
        alpha_up: float = _DEFAULT_ALPHA_UP,
        alpha_down: float = _DEFAULT_ALPHA_DOWN,
        max_floor: float = _DEFAULT_MAX_FLOOR,
        ema_alpha: float | None = None,
    ) -> None:
        self._sample_rate = int(sample_rate)
        self._floor_init = float(floor_init)
        self._max_floor = float(max_floor)
        self._noise_floor = min(self._floor_init, self._max_floor)
        self._ratio = float(ratio)
        self._min_rms = float(min_rms)
        if ema_alpha is not None:
            alpha = float(ema_alpha)
            self._alpha_up = alpha
            self._alpha_down = alpha
        else:
            self._alpha_up = float(alpha_up)
            self._alpha_down = float(alpha_down)

    @property
    def noise_floor(self) -> float:
        """Current adaptive background RMS estimate."""
        return self._noise_floor

    @property
    def max_floor(self) -> float:
        """Upper bound preventing noise floor poisoning."""
        return self._max_floor

    def is_speech(self, block: np.ndarray) -> bool:
        """Return True if DC-removed block RMS exceeds the adaptive threshold."""
        if block is None:
            return False
        samples = np.asarray(block, dtype=np.float64)
        if samples.size == 0:
            return False
        if samples.ndim > 1:
            samples = samples[:, 0]
        centered = samples - float(np.mean(samples))
        rms = float(np.sqrt(np.mean(centered * centered)))
        threshold = max(self._min_rms, self._ratio * self._noise_floor)
        if rms > threshold:
            return True
        alpha = self._alpha_up if rms > self._noise_floor else self._alpha_down
        updated = (1.0 - alpha) * self._noise_floor + alpha * rms
        self._noise_floor = min(self._max_floor, updated)
        return False

    def reset(self) -> None:
        """Restore the noise floor estimate to its initial value."""
        self._noise_floor = min(self._floor_init, self._max_floor)


def create_vad(
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    model_path: Path | str | None = None,
) -> VadDetector:
    """Create SileroVad when the ONNX asset is ready, else fall back to AdaptiveEnergyVad."""
    from core.security import speaker_engine

    is_vad_ready = getattr(speaker_engine, "is_vad_ready", None)
    target = (
        model_path
        if model_path is not None
        else getattr(speaker_engine, "VAD_MODEL_PATH", None)
    )
    if callable(is_vad_ready) and target is not None and is_vad_ready(target):
        try:
            return SileroVad(target, sample_rate=sample_rate)
        except Exception as exc:
            print(f"[Security] Silero VAD unavailable, falling back to AdaptiveEnergyVad: {exc}")
    return AdaptiveEnergyVad(sample_rate=sample_rate)
