"""Domain ports and value types for owner biometric security."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Clock(Protocol):
    """Time source returning monotonic seconds."""

    def now(self) -> float: ...


class MonotonicClock:
    """Production clock backed by time.monotonic."""

    def now(self) -> float:
        return time.monotonic()


@dataclass(frozen=True)
class Face:
    """Detected face bounding box, confidence score, and engine-specific payload."""

    box: tuple[int, int, int, int]
    score: float
    raw: Any = None


@runtime_checkable
class FaceEngine(Protocol):
    """Port for face detection and 128-D embedding extraction."""

    def detect(self, frame: np.ndarray) -> list[Face]: ...

    def embed(self, frame: np.ndarray, face: Face) -> np.ndarray: ...


@runtime_checkable
class SpeakerEmbedder(Protocol):
    """Port for speaker verification embedding extraction."""

    def ready(self) -> bool: ...

    def embed(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray | None: ...


@runtime_checkable
class VadDetector(Protocol):
    """Port for voice activity detection on mono PCM blocks."""

    def is_speech(self, block: np.ndarray) -> bool: ...

    def reset(self) -> None: ...


@runtime_checkable
class LockPort(Protocol):
    """Port controlling the lock screen overlay and live feedback."""

    def hold(self, title: str, line: str) -> None: ...

    def release(self) -> None: ...

    def held_by_me(self) -> bool: ...

    def any_held(self) -> bool: ...

    def fallback_available(self) -> bool: ...

    def show(self, line: str, tone: str) -> None: ...

    def frame(self, jpeg: bytes) -> None: ...
