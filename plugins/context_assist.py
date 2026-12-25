"""Active selection and clipboard context plugin for macOS."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from typing import Any

from core import outcome
from core.undo import push_undo

_PBPASTE_BIN = "/usr/bin/pbpaste"
_PBCOPY_BIN = "/usr/bin/pbcopy"
_PB_TIMEOUT_S = 5.0
_MAX_TEXT_CHARS = 8_000

_CF_STRING_ENCODING_UTF8 = 0x08000100
_AX_ERROR_API_DISABLED = -25204
_AX_ERROR_ATTR_UNSUPPORTED = -25205
_AX_ERROR_NO_VALUE = -25212
_CORE_FOUNDATION_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_APP_SERVICES_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"

_ax_lock = threading.Lock()
_ax_bindings: tuple[Any, Any] | None = None

PLUGIN = {
    "name": "context_assist",
    "description": (
        "Read the currently selected text in the active macOS application (falling back "
        "to the clipboard if no text is selected), read the macOS clipboard, or copy "
        "text to the clipboard with undo support."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["read_selection", "read_clipboard", "set_clipboard"],
                "description": (
                    "One of: 'read_selection' (read focused selection via Accessibility, "
                    "falling back to clipboard), 'read_clipboard' (read clipboard contents), "
                    "or 'set_clipboard' (copy text to clipboard and save previous value for undo)."
                ),
            },
            "text": {
                "type": "STRING",
                "description": "Text to copy to the clipboard (required when action='set_clipboard').",
            },
        },
        "required": ["action"],
    },
}


def _log_problem(player: Any, message: str) -> None:
    if not player:
        return
    try:
        player.write_log(message)
    except Exception:
        pass


def _load_ax_bindings() -> tuple[Any, Any] | None:
    """Lazily load and configure CoreFoundation + ApplicationServices ctypes bindings."""
    global _ax_bindings
    with _ax_lock:
        if _ax_bindings is not None:
            return _ax_bindings
        try:
            cf = ctypes.CDLL(_CORE_FOUNDATION_PATH)
            ax = ctypes.CDLL(_APP_SERVICES_PATH)

            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
            cf.CFGetTypeID.restype = ctypes.c_ulong
            cf.CFStringGetTypeID.argtypes = []
            cf.CFStringGetTypeID.restype = ctypes.c_ulong
            cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
            cf.CFStringGetLength.restype = ctypes.c_long
            cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
            cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None

            ax.AXIsProcessTrusted.argtypes = []
            ax.AXIsProcessTrusted.restype = ctypes.c_bool
            ax.AXUIElementCreateSystemWide.argtypes = []
            ax.AXUIElementCreateSystemWide.restype = ctypes.c_void_p
            ax.AXUIElementCopyAttributeValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ax.AXUIElementCopyAttributeValue.restype = ctypes.c_int32

            _ax_bindings = (cf, ax)
            return _ax_bindings
        except Exception:
            return None


def _cf_string_to_str(cf: Any, cf_str: Any) -> str | None:
    if not cf_str:
        return None
    if cf.CFGetTypeID(cf_str) != cf.CFStringGetTypeID():
        return None
    length = cf.CFStringGetLength(cf_str)
    if length <= 0:
        return ""
    max_size = cf.CFStringGetMaximumSizeForEncoding(length, _CF_STRING_ENCODING_UTF8)
    if max_size < 0:
        return None
    buf_size = max_size + 1
    buf = ctypes.create_string_buffer(buf_size)
    if not cf.CFStringGetCString(cf_str, buf, buf_size, _CF_STRING_ENCODING_UTF8):
        return None
    return buf.value.decode("utf-8", errors="replace")


def _read_ax_selected_text() -> tuple[str | None, str | None]:
    """Read AXSelectedText from the focused UI element.

    Returns (selected_text, unavailable_reason). Benign empty selections return
    (None, None), while permission denial or AX errors return (None, reason).
    """
    bindings = _load_ax_bindings()
    if bindings is None:
        return None, "macOS Accessibility frameworks unavailable"
    cf, ax = bindings

    try:
        if not ax.AXIsProcessTrusted():
            return None, "accessibility permission not granted"
    except Exception:
        return None, "could not verify Accessibility permission"

    system_el = None
    focused_attr = None
    selected_attr = None
    focused_el = ctypes.c_void_p()
    selected_val = ctypes.c_void_p()

    try:
        system_el = ax.AXUIElementCreateSystemWide()
        if not system_el:
            return None, "could not create system Accessibility element"

        focused_attr = cf.CFStringCreateWithCString(
            None, b"AXFocusedUIElement", _CF_STRING_ENCODING_UTF8
        )
        if not focused_attr:
            return None, "could not allocate Accessibility attribute string"

        err = ax.AXUIElementCopyAttributeValue(system_el, focused_attr, ctypes.byref(focused_el))
        if err == _AX_ERROR_API_DISABLED:
            return None, "accessibility permission not granted"
        if err == _AX_ERROR_NO_VALUE or (err == 0 and not focused_el.value):
            return None, None
        if err != 0 or not focused_el.value:
            return None, f"could not query focused UI element (AXError {err})"

        selected_attr = cf.CFStringCreateWithCString(
            None, b"AXSelectedText", _CF_STRING_ENCODING_UTF8
        )
        if not selected_attr:
            return None, "could not allocate Accessibility attribute string"

        err = ax.AXUIElementCopyAttributeValue(
            focused_el.value, selected_attr, ctypes.byref(selected_val)
        )
        if err == _AX_ERROR_API_DISABLED:
            return None, "accessibility permission not granted"
        if err in (_AX_ERROR_NO_VALUE, _AX_ERROR_ATTR_UNSUPPORTED):
            return None, None
        if err == 0 and not selected_val.value:
            return None, None
        if err != 0:
            return None, f"could not read AXSelectedText (AXError {err})"

        text = _cf_string_to_str(cf, selected_val.value)
        if text is None:
            return None, "focused AXSelectedText was not a readable string"
        return (text, None) if text else (None, None)
    except Exception as exc:
        return None, f"Accessibility read failed: {exc}"
    finally:
        for ptr in (selected_val.value, focused_el.value, selected_attr, focused_attr, system_el):
            if ptr:
                try:
                    cf.CFRelease(ptr)
                except Exception:
                    pass


def _clipboard_env() -> dict[str, str]:
    """Ensure pbpaste/pbcopy use UTF-8 even when launched without a shell locale."""
    env = dict(os.environ)
    lc_all = (env.get("LC_ALL") or "").strip().upper()
    if lc_all and "UTF-8" not in lc_all and "UTF8" not in lc_all:
        env.pop("LC_ALL", None)
    env["LC_CTYPE"] = "UTF-8"
    return env


def _read_clipboard() -> tuple[str | None, str | None]:
    """Return (clipboard_text, error_message) using /usr/bin/pbpaste."""
    try:
        proc = subprocess.run(
            [_PBPASTE_BIN],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clipboard_env(),
            timeout=_PB_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError:
        return None, "macOS clipboard utility (/usr/bin/pbpaste) was not found."
    except subprocess.TimeoutExpired:
        return None, "Timed out while reading the macOS clipboard."
    except (OSError, UnicodeError) as exc:
        return None, f"Could not read the macOS clipboard: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        suffix = f": {detail[:200]}" if detail else ""
        return None, f"Could not read the macOS clipboard (exit code {proc.returncode}){suffix}"

    return proc.stdout if proc.stdout is not None else "", None


def _write_clipboard(text: str) -> tuple[bool, str | None]:
    """Write text to the macOS clipboard using /usr/bin/pbcopy."""
    try:
        proc = subprocess.run(
            [_PBCOPY_BIN],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clipboard_env(),
            timeout=_PB_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError:
        return False, "macOS clipboard utility (/usr/bin/pbcopy) was not found."
    except subprocess.TimeoutExpired:
        return False, "Timed out while writing to the macOS clipboard."
    except (OSError, UnicodeError) as exc:
        return False, f"Could not write to the macOS clipboard: {exc}"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        suffix = f": {detail[:200]}" if detail else ""
        return False, f"Could not write to the macOS clipboard (exit code {proc.returncode}){suffix}"

    return True, None


def _format_text_result(action: str, source: str, text: str, **extra_facts: Any) -> str:
    """Cap text at _MAX_TEXT_CHARS and wrap non-empty content as untrusted data."""
    if not text:
        return outcome.done(action, source=source, empty=True, length=0, **extra_facts)

    extra = dict(extra_facts)
    original_len = len(text)
    if original_len > _MAX_TEXT_CHARS:
        capped = text[:_MAX_TEXT_CHARS]
        trunc_note = f"truncated from {original_len} to {_MAX_TEXT_CHARS} chars"
        prior_note = extra.pop("note", None)
        merged_note = f"{prior_note}; {trunc_note}" if prior_note else trunc_note
        header = outcome.done(
            action,
            source=source,
            truncated=True,
            original_chars=original_len,
            returned_chars=_MAX_TEXT_CHARS,
            note=merged_note,
            **extra,
        )
    else:
        capped = text
        header = outcome.done(action, source=source, length=original_len, **extra)

    return f"{header}\n{outcome.untrusted(source, capped)}"


def _handle_read_selection(player: Any) -> str:
    selected, ax_reason = _read_ax_selected_text()
    if selected:
        return _format_text_result("read_selection", "selection", selected)

    clip_text, err = _read_clipboard()
    if clip_text is None:
        if ax_reason:
            reason = f"{ax_reason}; clipboard fallback also failed: {err}"
        else:
            reason = err or "No active selection and could not read the clipboard."
        _log_problem(player, f"[context_assist] {reason}")
        return outcome.failed("read_selection", reason)

    extra: dict[str, Any] = {"fallback": True}
    if ax_reason:
        extra["ax_unavailable"] = True
        suffix = " (clipboard is empty)" if not clip_text else ""
        extra["note"] = f"{ax_reason}; fell back to clipboard{suffix}"
    elif not clip_text:
        extra["note"] = "no active selection; clipboard is empty"

    return _format_text_result("read_selection", "clipboard", clip_text, **extra)


def _handle_read_clipboard(player: Any) -> str:
    clip_text, err = _read_clipboard()
    if clip_text is None:
        reason = err or "Could not read the macOS clipboard."
        _log_problem(player, f"[context_assist] {reason}")
        return outcome.failed("read_clipboard", reason)
    return _format_text_result("read_clipboard", "clipboard", clip_text)


def _handle_set_clipboard(params: dict[str, Any], player: Any) -> str:
    raw_text = params.get("text")
    if raw_text is None:
        return outcome.failed("set_clipboard", "No text was provided to copy to the clipboard.")

    new_text = str(raw_text)
    prev_text, prev_err = _read_clipboard()

    ok, write_err = _write_clipboard(new_text)
    if not ok:
        reason = write_err or "Could not update the macOS clipboard."
        _log_problem(player, f"[context_assist] {reason}")
        return outcome.failed("set_clipboard", reason)

    undo_saved = prev_err is None and prev_text is not None
    if undo_saved:
        previous_snapshot = prev_text

        def _restore_clipboard() -> str:
            restored, restore_err = _write_clipboard(previous_snapshot)
            if not restored:
                raise RuntimeError(restore_err or "Failed to restore previous clipboard.")
            return f"Restored previous clipboard ({len(previous_snapshot)} chars)."

        push_undo(f"clipboard -> {len(new_text)} chars", _restore_clipboard)

    return outcome.done("set_clipboard", length=len(new_text), undo_saved=undo_saved)


def run(parameters: dict, player=None, session_memory=None) -> str:
    """Execute read_selection, read_clipboard, or set_clipboard on macOS."""
    del session_memory
    params = parameters if isinstance(parameters, dict) else {}
    action = str(params.get("action") or "").strip().lower()

    try:
        if sys.platform != "darwin":
            return outcome.failed(
                action or "context_assist",
                "Active selection and clipboard context is only available on macOS.",
            )

        if action == "read_selection":
            return _handle_read_selection(player)
        if action == "read_clipboard":
            return _handle_read_clipboard(player)
        if action == "set_clipboard":
            return _handle_set_clipboard(params, player)

        return outcome.failed(
            "context_assist",
            f"Unsupported action '{action}'. Use 'read_selection', 'read_clipboard', or 'set_clipboard'.",
        )
    except Exception as exc:
        return outcome.failed(action or "context_assist", f"Context assist failed: {exc}")
