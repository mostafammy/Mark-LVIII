"""Pure auto-lock presence state machine for Face Lock."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

from core.security.ports import Clock


class Observation(str, Enum):
    """Frame-level presence classification fed into PresenceMonitor."""

    OWNER = "owner"
    STRANGER = "stranger"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"
    RESERVED = "reserved"


class Decision(str, Enum):
    """Action requested by PresenceMonitor after an observation."""

    NONE = "none"
    LOCK = "lock"
    NOTIFY_CAMERA_PAUSED = "notify_camera_paused"


class PresenceMonitor:
    """Clock-injected FSM deciding when Face Lock should auto-lock.

    Tracks owner absence (away timeout), stranger dwell with brief-miss
    tolerance, PIN-unlock disarming until the owner returns, and camera
    downtime exclusion for unavailable or reserved camera states.
    """

    def __init__(
        self,
        clock: Clock,
        can_lock: Callable[[], bool],
        away_timeout: float = 60.0,
        stranger_dwell: float = 10.0,
        miss_tolerance: float = 1.5,
    ) -> None:
        self._clock = clock
        self._can_lock = can_lock
        self._away_timeout = float(away_timeout)
        self._stranger_dwell = float(stranger_dwell)
        self._miss_tolerance = float(miss_tolerance)
        self._last_seen: float = 0.0
        self._stranger_since: float | None = None
        self._last_stranger_seen: float | None = None
        self._paused_until_owner: bool = False
        self._camera_paused_since: float | None = None
        self._unavailable_notified: bool = False
        self.reset()

    @property
    def armed(self) -> bool:
        """Whether auto-lock triggers are currently armed."""
        return not self._paused_until_owner

    def pause_until_owner(self) -> None:
        """Disarm auto-lock until the owner is observed again."""
        self._paused_until_owner = True

    def reset(self) -> None:
        """Reset all presence timers and re-arm monitoring."""
        self._last_seen = self._clock.now()
        self._stranger_since = None
        self._last_stranger_seen = None
        self._paused_until_owner = False
        self._camera_paused_since = None
        self._unavailable_notified = False

    def set_away_timeout(self, seconds: float) -> None:
        """Update the empty-desk away timeout in seconds."""
        self._away_timeout = float(seconds)

    def observe(self, obs: Observation) -> Decision:
        """Advance the state machine with a new observation and return a Decision."""
        now = self._clock.now()

        if obs in (Observation.UNAVAILABLE, Observation.RESERVED):
            if self._camera_paused_since is None:
                self._camera_paused_since = now
            if obs is Observation.UNAVAILABLE and not self._unavailable_notified:
                self._unavailable_notified = True
                return Decision.NOTIFY_CAMERA_PAUSED
            return Decision.NONE

        self._resume_from_camera_pause(now)

        if obs is Observation.OWNER:
            self._last_seen = now
            self._clear_stranger()
            self._paused_until_owner = False
            return Decision.NONE

        if obs is Observation.STRANGER:
            if self._stranger_since is None or self._stranger_miss_expired(now):
                self._stranger_since = now
            self._last_stranger_seen = now
            if self._should_lock(now - self._stranger_since, self._stranger_dwell):
                self.reset()
                return Decision.LOCK
            return Decision.NONE

        if obs is Observation.EMPTY:
            if self._stranger_miss_expired(now):
                self._clear_stranger()
            if self._should_lock(now - self._last_seen, self._away_timeout):
                self.reset()
                return Decision.LOCK
            return Decision.NONE

        raise ValueError(f"Unknown observation: {obs!r}")

    def _resume_from_camera_pause(self, now: float) -> None:
        if self._camera_paused_since is not None:
            paused_duration = max(0.0, now - self._camera_paused_since)
            self._last_seen += paused_duration
            if self._stranger_since is not None:
                self._stranger_since += paused_duration
            if self._last_stranger_seen is not None:
                self._last_stranger_seen += paused_duration
            self._camera_paused_since = None
        self._unavailable_notified = False

    def _clear_stranger(self) -> None:
        self._stranger_since = None
        self._last_stranger_seen = None

    def _stranger_miss_expired(self, now: float) -> bool:
        return (
            self._last_stranger_seen is not None
            and (now - self._last_stranger_seen) > self._miss_tolerance
        )

    def _should_lock(self, elapsed: float, threshold: float) -> bool:
        return self.armed and elapsed >= threshold and self._can_lock()
