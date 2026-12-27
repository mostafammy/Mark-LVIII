"""Sensitivity presets and cosine match thresholds for face and voice locks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class VoiceThresholdPolicy:
    """Progressive verification thresholds for a Voice Lock sensitivity preset."""

    accept: float
    hard_reject: float
    wake: float
    lease_short: float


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

VOICE_POLICIES: dict[Sensitivity, VoiceThresholdPolicy] = {
    Sensitivity.STANDARD: VoiceThresholdPolicy(
        accept=0.40,
        hard_reject=0.22,
        wake=0.36,
        lease_short=0.34,
    ),
    Sensitivity.BALANCED: VoiceThresholdPolicy(
        accept=0.46,
        hard_reject=0.26,
        wake=0.42,
        lease_short=0.39,
    ),
    Sensitivity.STRICT: VoiceThresholdPolicy(
        accept=0.54,
        hard_reject=0.32,
        wake=0.50,
        lease_short=0.47,
    ),
}

VOICE_THRESHOLDS: dict[Sensitivity, float] = {
    sens: pol.accept for sens, pol in VOICE_POLICIES.items()
}
