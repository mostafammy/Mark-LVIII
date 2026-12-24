"""Sensitivity presets and cosine match thresholds for face and voice locks."""

from __future__ import annotations

from enum import Enum


class Sensitivity(str, Enum):
    """Verification strictness levels for biometric matching."""

    STANDARD = "standard"
    BALANCED = "balanced"
    STRICT = "strict"

    @classmethod
    def parse(cls, value: str | None) -> Sensitivity:
        """Parse a sensitivity label case-insensitively, defaulting to BALANCED."""
        if not isinstance(value, str):
            return cls.BALANCED
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return cls.BALANCED


FACE_THRESHOLDS: dict[Sensitivity, float] = {
    Sensitivity.STANDARD: 0.38,
    Sensitivity.BALANCED: 0.42,
    Sensitivity.STRICT: 0.48,
}

VOICE_THRESHOLDS: dict[Sensitivity, float] = {
    Sensitivity.STANDARD: 0.38,
    Sensitivity.BALANCED: 0.45,
    Sensitivity.STRICT: 0.54,
}
