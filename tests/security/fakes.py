"""Test doubles for core.security domain tests."""

from __future__ import annotations


class FakeClock:
    """Deterministic clock test double implementing core.security.ports.Clock."""

    def __init__(self, now: float = 0.0) -> None:
        self._now = float(now)

    def now(self) -> float:
        return self._now

    def advance(self, dt: float) -> float:
        self._now += float(dt)
        return self._now


class FakeLock:
    """In-memory lock screen test double implementing core.security.ports.LockPort."""

    def __init__(self, fallback: bool = True, external_held: bool = False) -> None:
        self._fallback = bool(fallback)
        self._external_held = bool(external_held)
        self.held: bool = False
        self.holds: list[tuple[str, str]] = []
        self.releases: int = 0
        self.lines: list[tuple[str, str]] = []
        self.frames: list[bytes] = []

    def hold(self, title: str, line: str) -> None:
        self.held = True
        self.holds.append((title, line))

    def release(self) -> None:
        self.held = False
        self.releases += 1

    def held_by_me(self) -> bool:
        return self.held

    def any_held(self) -> bool:
        return self.held or self._external_held

    def fallback_available(self) -> bool:
        return self._fallback

    def show(self, line: str, tone: str) -> None:
        self.lines.append((line, tone))

    def frame(self, jpeg: bytes) -> None:
        self.frames.append(jpeg)
