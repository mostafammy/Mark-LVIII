"""Cross-platform OS idle detection helpers for Face Lock."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import math
import shutil
import subprocess
import sys

_CG_EVENT_SOURCE_STATE_COMBINED = 0
_CG_ANY_INPUT_EVENT_TYPE = 0xFFFFFFFF

_cg_fn_loaded = False
_cg_fn = None

_xprintidle_checked = False
_xprintidle_path: str | None = None


def _valid_seconds(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


def _darwin_idle_seconds() -> float | None:
    global _cg_fn_loaded, _cg_fn
    if not _cg_fn_loaded:
        _cg_fn_loaded = True
        try:
            cg = ctypes.CDLL(
                "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            )
            fn = cg.CGEventSourceSecondsSinceLastEventType
            fn.argtypes = [ctypes.c_int32, ctypes.c_uint32]
            fn.restype = ctypes.c_double
            _cg_fn = fn
        except Exception:
            _cg_fn = None
    if _cg_fn is None:
        return None
    return _valid_seconds(
        _cg_fn(_CG_EVENT_SOURCE_STATE_COMBINED, _CG_ANY_INPUT_EVENT_TYPE)
    )


def _win32_idle_seconds() -> float | None:
    class _LASTINPUTINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.c_uint),
            ("dwTime", ctypes.c_uint),
        ]

    lii = _LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
        return None
    tick = ctypes.windll.kernel32.GetTickCount()
    elapsed_ms = (tick - lii.dwTime) & 0xFFFFFFFF
    return _valid_seconds(elapsed_ms / 1000.0)


def _linux_idle_seconds() -> float | None:
    global _xprintidle_checked, _xprintidle_path
    if not _xprintidle_checked:
        _xprintidle_checked = True
        _xprintidle_path = shutil.which("xprintidle")
    if not _xprintidle_path:
        return None
    proc = subprocess.run(
        [_xprintidle_path],
        capture_output=True,
        text=True,
        timeout=1.0,
    )
    if proc.returncode != 0:
        return None
    return _valid_seconds(int(proc.stdout.strip()) / 1000.0)


def system_idle_seconds() -> float | None:
    """Return seconds since last OS keyboard/mouse input, or None if unavailable."""
    try:
        if sys.platform == "darwin":
            return _darwin_idle_seconds()
        if sys.platform == "win32":
            return _win32_idle_seconds()
        if sys.platform.startswith("linux"):
            return _linux_idle_seconds()
        return None
    except Exception:
        return None


def combined_idle_seconds(
    os_idle_fn: Callable[[], float | None] = system_idle_seconds,
    speech_idle_fn: Callable[[], float | None] | None = None,
) -> float | None:
    """Return the minimum valid idle duration across OS input and JARVIS speech."""
    values: list[float] = []
    try:
        os_val = _valid_seconds(os_idle_fn())
        if os_val is not None:
            values.append(os_val)
    except Exception:
        pass
    if speech_idle_fn is not None:
        try:
            sp_val = _valid_seconds(speech_idle_fn())
            if sp_val is not None:
                values.append(sp_val)
        except Exception:
            pass
    return min(values) if values else None
