"""LockPort adapter over core.inputlock."""

from __future__ import annotations

from core import inputlock
from core.security.ports import LockPort


class InputLockAdapter(LockPort):
    """Adapts core.inputlock functions for a specific lock owner."""

    def __init__(self, owner: str = "face_lock", fallback: bool = True) -> None:
        self._owner = str(owner or "").strip() or "face_lock"
        self._fallback = bool(fallback)

    def hold(self, title: str, line: str) -> None:
        inputlock.hold(self._owner, title, line, fallback=self._fallback)

    def release(self) -> None:
        inputlock.release(self._owner)

    def held_by_me(self) -> bool:
        return inputlock.holds(self._owner)

    def any_held(self) -> bool:
        return inputlock.held()

    def fallback_available(self) -> bool:
        return inputlock.fallback_available()

    def show(self, line: str, tone: str) -> None:
        inputlock.show(self._owner, line=line, tone=tone)

    def frame(self, jpeg: bytes) -> None:
        inputlock.frame(self._owner, jpeg)
