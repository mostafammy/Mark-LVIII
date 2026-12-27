"""Role-safe conversational speaker lease for short follow-up utterances."""

from __future__ import annotations

import math
import threading

from core.security.identity import ANONYMOUS_GUEST, IdentityMatch
from core.security.person_store import Role

DEFAULT_LEASE_S = 15.0
DEFAULT_SHORT_UTTERANCE_S = 0.85
DEFAULT_MULTI_SPEAKER_MARGIN = 0.05


def _is_anonymous_guest(identity: IdentityMatch | None) -> bool:
    """Return True when the identity represents an unrecognized stranger/guest."""
    if identity is None:
        return False
    return identity.person_id == ANONYMOUS_GUEST.person_id or (
        identity.role == Role.GUEST and identity == ANONYMOUS_GUEST
    )


class SpeakerLease:
    """Short-lived speaker lease that lowers the bar only for the same verified speaker."""

    def __init__(
        self,
        lease_s: float = DEFAULT_LEASE_S,
        short_utterance_s: float = DEFAULT_SHORT_UTTERANCE_S,
        multi_speaker_margin: float = DEFAULT_MULTI_SPEAKER_MARGIN,
    ) -> None:
        self.lease_s = float(lease_s)
        self.short_utterance_s = float(short_utterance_s)
        self.multi_speaker_margin = float(multi_speaker_margin)
        self._lock = threading.RLock()
        self._holder: IdentityMatch | None = None
        self._expires_at: float = 0.0

    def grant(
        self,
        match: IdentityMatch,
        *,
        now: float,
        second_best_score: float | None = None,
    ) -> bool:
        """Grant or refresh the lease for a clearly separated recognized speaker."""
        if _is_anonymous_guest(match) or not match.person_id:
            return False
        if not math.isfinite(now) or not math.isfinite(match.score):
            return False
        if second_best_score is not None and (
            not math.isfinite(second_best_score)
            or not ((match.score - second_best_score) >= self.multi_speaker_margin)
        ):
            return False
        with self._lock:
            self._holder = match
            self._expires_at = float(now) + self.lease_s
            return True

    def active_speaker(self, now: float) -> IdentityMatch | None:
        """Return the active lease holder if unexpired (`now < expires_at`), else None."""
        with self._lock:
            if self._holder is None:
                return None
            if not (math.isfinite(now) and float(now) < self._expires_at):
                self._holder = None
                self._expires_at = 0.0
                return None
            return self._holder

    def allows_short_match(
        self,
        match: IdentityMatch,
        *,
        speech_s: float,
        threshold: float,
        now: float,
        viewer: IdentityMatch | None = None,
    ) -> bool:
        """Allow a short-utterance lease shortcut only when all security invariants hold."""
        with self._lock:
            if _is_anonymous_guest(viewer):
                self.revoke()
                return False
            active = self.active_speaker(now)
            if active is None:
                return False
            if not (math.isfinite(speech_s) and speech_s < self.short_utterance_s):
                return False
            if match.person_id != active.person_id or match.role != active.role:
                return False
            return (
                math.isfinite(match.score)
                and math.isfinite(threshold)
                and match.score >= threshold
            )

    def revoke(self) -> None:
        """Clear any active speaker lease immediately."""
        with self._lock:
            self._holder = None
            self._expires_at = 0.0
