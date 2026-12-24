"""Thread-safe active viewer, speaker, and input source identity resolution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading

from core.security.person_store import OWNER_ID, OWNER_NAME, Role


class InputSource(str, Enum):
    """Origin of an incoming command or utterance."""

    MIC = "mic"
    HUD_TEXT = "hud_text"
    PHONE = "phone"
    ROUTINE = "routine"


@dataclass(frozen=True)
class IdentityMatch:
    """Resolved identity snapshot for a recognized viewer or speaker."""

    person_id: str
    name: str
    role: Role
    score: float = 1.0


OWNER_DEFAULT = IdentityMatch(OWNER_ID, OWNER_NAME, Role.OWNER, 1.0)
ANONYMOUS_GUEST = IdentityMatch("guest", "Guest", Role.GUEST, 0.0)


class IdentityContext:
    """Shared thread-safe tracker for active viewer, speaker, and input source."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._viewer: IdentityMatch | None = None
        self._speaker: IdentityMatch | None = None
        self._last_source: InputSource = InputSource.MIC

    def set_viewer(self, match: IdentityMatch | None) -> None:
        with self._lock:
            self._viewer = match

    def viewer(self) -> IdentityMatch | None:
        with self._lock:
            return self._viewer

    def set_speaker(self, match: IdentityMatch | None) -> None:
        with self._lock:
            self._speaker = match

    def clear_speaker(self) -> None:
        with self._lock:
            self._speaker = None

    def speaker(self) -> IdentityMatch | None:
        with self._lock:
            return self._speaker

    def set_last_source(self, source: InputSource) -> None:
        with self._lock:
            self._last_source = source

    def last_source(self) -> InputSource:
        with self._lock:
            return self._last_source

    def effective_identity(
        self,
        voice_lock_active: bool,
        source: InputSource | None = None,
    ) -> IdentityMatch:
        """Resolve the effective identity for the current command source."""
        with self._lock:
            src = self._last_source if source is None else source
            viewer = self._viewer
            speaker = self._speaker

        if src in (InputSource.PHONE, InputSource.ROUTINE):
            return OWNER_DEFAULT

        if src == InputSource.HUD_TEXT:
            if viewer is not None and viewer.role != Role.OWNER:
                return viewer
            if voice_lock_active:
                return speaker if speaker is not None else ANONYMOUS_GUEST
            return OWNER_DEFAULT

        # InputSource.MIC
        if voice_lock_active:
            return speaker if speaker is not None else ANONYMOUS_GUEST
        return viewer if viewer is not None else OWNER_DEFAULT
