"""Verified macOS messaging transports (iMessage/SMS, WhatsApp, Telegram).

Every transport returns a `core.outcome` status line:
- `done`: confirmed by a deterministic API return or observed UI postcondition.
- `unverified`: the request/draft was opened, but delivery could not be verified.
- `failed`: sending did not happen (or was refused due to a safety mismatch).

All `osascript` invocations pass untrusted recipient/message values via `argv`
(`on run argv`) — never interpolated into script source. Optional `telethon` is
imported lazily inside a `try/except ImportError` guard.

Telegram secret names bound via `core.secretstore.reveal`:
- `"telegram.api_hash"`
- `"telegram.session_string"`
"""
from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import time
import urllib.parse

from core import outcome, screenact, screenview
from core.appidentity import fold
from core.secretstore import reveal
from memory.config_manager import get_plugin_config

_ACTION = "send_message"
_OSASCRIPT_TIMEOUT_S = 15.0
_OPEN_TIMEOUT_S = 10.0
_WAIT_STABLE_TIMEOUT_S = 5.0
_TELETHON_TIMEOUT_S = 20.0
_POST_SEND_SLEEP_S = 0.15
_POST_SEND_RETRIES = 3

_PHONE_CHARS_RE = re.compile(r"^\+[\d\s().-]+$")
_HANDLE_RE = re.compile(r"^@[A-Za-z0-9_]{2,64}$")
_WORD_OR_UNDERSCORE_RE = re.compile(r"[A-Za-z0-9_]+")
_TOKEN_SPLIT_RE = re.compile(r"[\W_]+", re.UNICODE)

# Static AppleScript source: all caller-supplied strings arrive strictly via argv.
_IMESSAGE_SCRIPT = """on run argv
    set targetHandle to item 1 of argv
    set msgText to item 2 of argv
    tell application "Messages"
        try
            set targetService to 1st service whose service type = iMessage
            set targetBuddy to buddy targetHandle of targetService
            send msgText to targetBuddy
        on error imErr
            try
                set targetService to 1st service whose service type = SMS
                set targetBuddy to buddy targetHandle of targetService
                send msgText to targetBuddy
            on error smsErr
                error imErr & " (SMS fallback: " & smsErr & ")"
            end try
        end try
    end tell
end run"""


def _sanitize_error(raw: object, *, secrets: tuple[str, ...] = ()) -> str:
    """Collapse whitespace, strip any secret substrings, and bound length."""
    text = str(raw or "")
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 220:
        text = text[:217].rstrip() + "..."
    return text


def _fold_tokens(text: str) -> set[str]:
    return {
        tok
        for part in _TOKEN_SPLIT_RE.split(str(text or ""))
        if (tok := fold(part))
    }


def _normalize_message(text: str) -> str:
    return " ".join(str(text or "").split())


def _header_candidates(view: screenview.View, app_key: str) -> list[str]:
    """Extract text from the window title and top chat-pane header controls only.

    Sidebar chat previews (both list items and flattened left-pane labels) and
    composers (ROLE_EDIT) are excluded so a contact name appearing elsewhere on
    screen can never spoof the active chat.
    """
    candidates: list[str] = []
    if view.title and fold(view.title) != app_key:
        candidates.append(view.title)

    wl, wt, ww, wh = view.window_rect
    if ww <= 0 or wh <= 0:
        bl, bt, bw, bh = view.bounds
        if ww <= 0:
            wl, ww = bl, bw
        if wh <= 0:
            wt, wh = bt, bh
    if wh > 0:
        top_limit = wt + max(90, min(140, int(wh * 0.14)))
    else:
        top_limit = 140
    # Exclude the left chat-list sidebar on wide split-pane windows.
    sidebar_right = wl + int(ww * 0.28) if ww >= 600 else None

    for el in view.elements:
        if el.protected or el.role in (
            screenview.ROLE_EDIT,
            screenview.ROLE_LISTITEM,
            screenview.ROLE_TREEITEM,
        ):
            continue
        if el.top > top_limit:
            continue
        if sidebar_right is not None and el.left < sidebar_right:
            continue
        if el.name:
            candidates.append(el.name)
        if el.value and el.value != el.name:
            candidates.append(el.value)
    return candidates


def _header_matches(
    view: screenview.View,
    *,
    app_key: str,
    contact_name: str = "",
    phone_digits: str = "",
    handle: str = "",
) -> bool:
    candidates = _header_candidates(view, app_key)
    if not candidates:
        return False

    want_tokens = _fold_tokens(contact_name)
    tail = phone_digits[-6:] if len(phone_digits) >= 6 else ""
    want_handle = handle.lstrip("@").strip().lower()

    for text in candidates:
        if want_tokens and want_tokens.issubset(_fold_tokens(text)):
            return True
        if tail and tail in re.sub(r"\D", "", text):
            return True
        if want_handle:
            words = {w.lower() for w in _WORD_OR_UNDERSCORE_RE.findall(text)}
            if want_handle in words:
                return True
    return False


def _open_deep_link(url: str, *, platform: str, to: str) -> str | None:
    """Open a macOS URL scheme via `open`; return an outcome.failed string on error."""
    try:
        proc = subprocess.run(
            ["open", url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_OPEN_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return outcome.failed(
            _ACTION,
            f"{platform} took too long to open the chat link",
            platform=platform,
            to=to,
        )
    except OSError as exc:
        return outcome.failed(
            _ACTION,
            f"Could not launch {platform}: {_sanitize_error(exc)}",
            platform=platform,
            to=to,
        )

    if proc.returncode != 0:
        err = _sanitize_error(proc.stderr or proc.stdout) or f"open exited with {proc.returncode}"
        return outcome.failed(
            _ACTION,
            f"Could not open {platform} link: {err}",
            platform=platform,
            to=to,
        )
    return None


def _wait_composer_cleared(platform: str, target_label: str) -> str:
    """Re-read the focused composer after Return to confirm it emptied."""
    for attempt in range(_POST_SEND_RETRIES + 1):
        if attempt > 0:
            time.sleep(_POST_SEND_SLEEP_S)
        after = screenview.focused_field_value()
        if after is None:
            return outcome.unverified(
                _ACTION,
                f"Pressed Return in {platform}, but could not re-read the composer "
                f"to confirm it cleared.",
                platform=platform,
                to=target_label,
            )
        if not after.strip():
            return outcome.done(
                _ACTION,
                platform=platform,
                to=target_label,
                verified=True,
            )
    return outcome.unverified(
        _ACTION,
        f"Pressed Return in {platform}, but the composer still contained text, "
        f"so sending is not confirmed.",
        platform=platform,
        to=target_label,
    )


def _verify_and_send_in_app(
    *,
    platform: str,
    app_key: str,
    target_label: str,
    message: str,
    contact_name: str = "",
    phone_digits: str = "",
    handle: str = "",
    type_if_empty: bool = False,
) -> str:
    """Verify foreground app, chat header, and composer before/after Return."""
    view = screenview.wait_stable(timeout_s=_WAIT_STABLE_TIMEOUT_S)
    if view is None or view.degraded:
        return outcome.unverified(
            _ACTION,
            f"Accessibility is unavailable, so the chat header could not be verified; "
            f"the draft is open in {platform} for manual send.",
            platform=platform,
            to=target_label,
        )

    if app_key not in fold(view.app):
        focused = screenact.focus_app(platform)
        if focused.ok:
            view = screenview.look()
            if view is None or view.degraded:
                return outcome.unverified(
                    _ACTION,
                    f"Accessibility is unavailable, so the chat header could not be verified; "
                    f"the draft is open in {platform} for manual send.",
                    platform=platform,
                    to=target_label,
                )
        if app_key not in fold(view.app):
            return outcome.failed(
                _ACTION,
                f"{platform} did not come to the front, so nothing was sent.",
                platform=platform,
                to=target_label,
            )

    if not _header_matches(
        view,
        app_key=app_key,
        contact_name=contact_name,
        phone_digits=phone_digits,
        handle=handle,
    ):
        return outcome.failed(
            _ACTION,
            f"Active chat header in {platform} did not match {target_label}, so nothing was sent.",
            platform=platform,
            to=target_label,
        )

    before = screenview.focused_field_value()
    if before is None:
        return outcome.unverified(
            _ACTION,
            f"Matched the chat header in {platform}, but the composer text could not be read; "
            f"the draft is open in {platform} for manual send.",
            platform=platform,
            to=target_label,
        )

    expected_text = _normalize_message(message)
    if not before.strip():
        if not type_if_empty:
            return outcome.unverified(
                _ACTION,
                f"Matched the chat header in {platform}, but the composer appeared empty, "
                f"so Return was not pressed.",
                platform=platform,
                to=target_label,
            )
        typed = screenact.type_text(message)
        if not typed.ok:
            return outcome.failed(
                _ACTION,
                f"Could not type the message into {platform}: {_sanitize_error(typed.error)}",
                platform=platform,
                to=target_label,
            )
        draft = screenview.focused_field_value()
        if draft is None or not draft.strip():
            return outcome.unverified(
                _ACTION,
                f"Typed the message in {platform}, but could not confirm it landed in the composer; "
                f"the draft is open in {platform} for manual send.",
                platform=platform,
                to=target_label,
            )
        if _normalize_message(draft) != expected_text:
            return outcome.unverified(
                _ACTION,
                f"Typed the message in {platform}, but the composer contents did not match "
                f"the requested message, so Return was not pressed.",
                platform=platform,
                to=target_label,
            )
    elif _normalize_message(before) != expected_text:
        return outcome.unverified(
            _ACTION,
            f"The composer contents in {platform} did not match the requested message, "
            f"so Return was not pressed.",
            platform=platform,
            to=target_label,
        )

    pressed = screenact.press("return")
    if not pressed.ok:
        return outcome.failed(
            _ACTION,
            f"Could not press Return in {platform}: {_sanitize_error(pressed.error)}",
            platform=platform,
            to=target_label,
        )
    return _wait_composer_cleared(platform, target_label)


def send_imessage(handle: str, message: str) -> str:
    """Send an iMessage (with SMS service fallback) via Messages.app AppleScript."""
    target = (handle or "").strip()
    if not target:
        return outcome.failed(_ACTION, "no recipient handle was given", platform="iMessage")
    if message is None or not str(message).strip():
        return outcome.failed(
            _ACTION, "no message text was given", platform="iMessage", to=target
        )
    if sys.platform != "darwin":
        return outcome.failed(
            _ACTION, "iMessage is only available on macOS.", platform="iMessage", to=target
        )

    cmd = ["osascript", "-e", _IMESSAGE_SCRIPT, "--", target, str(message)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_OSASCRIPT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return outcome.failed(
            _ACTION,
            "Messages timed out while sending the message.",
            platform="iMessage",
            to=target,
        )
    except OSError as exc:
        return outcome.failed(
            _ACTION,
            f"Could not invoke osascript: {_sanitize_error(exc)}",
            platform="iMessage",
            to=target,
        )

    if proc.returncode != 0:
        raw_err = (proc.stderr or proc.stdout or "").strip()
        lower = raw_err.lower()
        if "-1743" in lower or "not authorized" in lower:
            return outcome.failed(
                _ACTION,
                "Automation access to Messages was denied. Grant access in "
                "System Settings > Privacy & Security > Automation.",
                platform="iMessage",
                to=target,
            )
        reason = _sanitize_error(raw_err) or f"osascript exited with {proc.returncode}"
        return outcome.failed(_ACTION, reason, platform="iMessage", to=target)

    return outcome.done(_ACTION, platform="iMessage", to=target, verified=True)


def send_whatsapp_mac(phone_e164: str, contact_name: str, message: str) -> str:
    """Open a WhatsApp deep link, verify header + composer via AX, then send."""
    digits = re.sub(r"\D", "", str(phone_e164 or ""))
    label = (contact_name or "").strip() or (phone_e164 or "").strip()
    if len(digits) < 7:
        return outcome.failed(
            _ACTION,
            "a valid phone number is required for WhatsApp on macOS",
            platform="WhatsApp",
            to=label,
        )
    if message is None or not str(message).strip():
        return outcome.failed(
            _ACTION, "no message text was given", platform="WhatsApp", to=label
        )
    if sys.platform != "darwin":
        return outcome.failed(
            _ACTION,
            "WhatsApp macOS driver is only available on macOS.",
            platform="WhatsApp",
            to=label,
        )

    encoded = urllib.parse.quote(str(message), safe="")
    url = f"whatsapp://send?phone={digits}&text={encoded}"
    err = _open_deep_link(url, platform="WhatsApp", to=label)
    if err is not None:
        return err

    return _verify_and_send_in_app(
        platform="WhatsApp",
        app_key="whatsapp",
        target_label=label,
        message=str(message),
        contact_name=(contact_name or "").strip(),
        phone_digits=digits,
        type_if_empty=False,
    )


def _telegram_credentials() -> tuple[int, str, str] | None:
    cfg = get_plugin_config("telegram") or {}
    raw_id = cfg.get("api_id")
    try:
        api_id = int(str(raw_id).strip()) if raw_id is not None and str(raw_id).strip() else 0
    except (TypeError, ValueError):
        api_id = 0
    api_hash = reveal(str(cfg.get("api_hash", "") or ""), "telegram.api_hash").strip()
    session_string = reveal(
        str(cfg.get("session_string", "") or ""), "telegram.session_string"
    ).strip()
    if not (api_id and api_hash and session_string):
        return None
    return api_id, api_hash, session_string


def _send_telegram_telethon(
    target: str, message: str, api_id: int, api_hash: str, session_string: str
) -> str | None:
    """Send via optional Telethon client on an isolated event loop.

    Returns None only when `telethon` is not installed so caller may fall back
    to deep-link + AX verification. Once Telethon runs, its result stands.
    """
    try:
        from telethon import TelegramClient
        from telethon.sessions import StringSession
    except ImportError:
        return None

    async def _send_async() -> None:
        client = TelegramClient(StringSession(session_string), api_id, api_hash)
        await client.connect()
        try:
            if not await client.is_user_authorized():
                raise RuntimeError("Telegram session is not authorized")
            sent = await client.send_message(target, message)
            if sent is None:
                raise RuntimeError("Telethon returned no sent message confirmation")
        finally:
            try:
                await asyncio.wait_for(client.disconnect(), timeout=2.0)
            except Exception:
                pass

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(
            asyncio.wait_for(_send_async(), timeout=_TELETHON_TIMEOUT_S)
        )
    except asyncio.TimeoutError:
        return outcome.failed(
            _ACTION,
            f"Telegram request timed out after {_TELETHON_TIMEOUT_S:g} seconds.",
            platform="Telegram",
            to=target,
        )
    except Exception as exc:
        reason = _sanitize_error(exc, secrets=(api_hash, session_string)) or type(exc).__name__
        return outcome.failed(_ACTION, reason, platform="Telegram", to=target)
    finally:
        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()

    return outcome.done(_ACTION, platform="Telegram", to=target, via="telethon", verified=True)


def send_telegram_mac(target: str, message: str) -> str:
    """Send a Telegram message via configured Telethon, or tg:// deep link + AX."""
    dest = (target or "").strip()
    if not dest:
        return outcome.failed(_ACTION, "no recipient was given", platform="Telegram")
    if message is None or not str(message).strip():
        return outcome.failed(
            _ACTION, "no message text was given", platform="Telegram", to=dest
        )

    creds = _telegram_credentials()
    if creds is not None:
        api_id, api_hash, session_string = creds
        telethon_result = _send_telegram_telethon(
            dest, str(message), api_id, api_hash, session_string
        )
        if telethon_result is not None:
            return telethon_result

    if sys.platform != "darwin":
        return outcome.failed(
            _ACTION,
            "Telegram macOS deep-link driver is only available on macOS.",
            platform="Telegram",
            to=dest,
        )

    encoded = urllib.parse.quote(str(message), safe="")
    if _HANDLE_RE.fullmatch(dest):
        handle = dest[1:]
        url = f"tg://resolve?domain={handle}&text={encoded}"
        err = _open_deep_link(url, platform="Telegram", to=dest)
        if err is not None:
            return err
        return _verify_and_send_in_app(
            platform="Telegram",
            app_key="telegram",
            target_label=dest,
            message=str(message),
            handle=handle,
            type_if_empty=True,
        )

    digits = re.sub(r"\D", "", dest)
    if _PHONE_CHARS_RE.fullmatch(dest) and len(digits) >= 7:
        url = f"tg://resolve?phone={digits}&text={encoded}"
        err = _open_deep_link(url, platform="Telegram", to=dest)
        if err is not None:
            return err
        return _verify_and_send_in_app(
            platform="Telegram",
            app_key="telegram",
            target_label=dest,
            message=str(message),
            phone_digits=digits,
            type_if_empty=True,
        )

    return outcome.failed(
        _ACTION,
        "Cannot send to a Telegram display name without Telethon configured. "
        "Provide an @username or +phone number, or install telethon and set "
        "api_id, api_hash, and session_string in plugin config 'telegram'.",
        platform="Telegram",
        to=dest,
    )
