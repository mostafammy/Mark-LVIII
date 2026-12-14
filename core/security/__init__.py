"""Owner security domain foundation: ports, vectors, sensitivity, profile store."""

from __future__ import annotations

from core.security.ports import (
    Clock,
    Face,
    FaceEngine,
    LockPort,
    MonotonicClock,
    SpeakerEmbedder,
)
from core.security.profile_store import BiometricProfile, ProfileStore
from core.security.sensitivity import FACE_THRESHOLDS, VOICE_THRESHOLDS, Sensitivity
from core.security.vectors import best_score, centroid, cosine, l2_normalize

__all__ = [
    "BiometricProfile",
    "Clock",
    "FACE_THRESHOLDS",
    "Face",
    "FaceEngine",
    "LockPort",
    "MonotonicClock",
    "ProfileStore",
    "Sensitivity",
    "SpeakerEmbedder",
    "VOICE_THRESHOLDS",
    "best_score",
    "centroid",
    "cosine",
    "l2_normalize",
]
