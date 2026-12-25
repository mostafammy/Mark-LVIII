"""Apple Workspace plugin for macOS (Calendar, Notes, and Mail via JXA)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

from core import confirm, contacts, outcome

_JXA_TIMEOUT_S = 8.0
_OPEN_TIMEOUT_S = 5.0
_DEFAULT_CALENDAR_LIMIT = 10
_DEFAULT_NEXT_LIMIT = 5
_DEFAULT_NOTES_LIMIT = 10
_DEFAULT_MAIL_LIMIT = 5
_MAX_ITEMS = 25
_MAX_SNIPPET_CHARS = 350
_MAX_RETURN_CHARS = 2400
_MAX_DISPLAY_CHARS = 4000
_MAX_CONFIRM_BODY_CHARS = 2000
_DEFAULT_DURATION_MINUTES = 30
_MIN_DURATION_MINUTES = 1
_MAX_DURATION_MINUTES = 1440

_MEETING_HOSTS: tuple[tuple[str, str], ...] = (
    ("zoom.us", "Zoom"),
    ("zoomgov.com", "Zoom"),
    ("meet.google.com", "Google Meet"),
    ("teams.microsoft.com", "Microsoft Teams"),
    ("teams.live.com", "Microsoft Teams"),
    ("webex.com", "Webex"),
)

_NON_HTTPS_MEETING_SCHEMES: frozenset[str] = frozenset(
    {"zoommtg", "zoomus", "msteams", "webex", "http", "javascript", "file", "data", "vbscript"}
)

_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"'\)\]]+")
_SPECIAL_SCHEME_RE = re.compile(r"\b(?:javascript|data|vbscript):[^\s<>\"']*|file:///[^\s<>\"']*", re.IGNORECASE)
_EMAIL_RE = re.compile(r"^[^@\s\r\n\x00]+@[^@\s\r\n\x00]+\.[^@\s\r\n\x00]+$")
_SAFE_HOST_RE = re.compile(r"^[a-z0-9.-]+$")

# ── JXA scripts (all untrusted inputs MUST arrive via argv after "--") ───────

_JXA_CALENDAR_LIST = """
function run(argv) {
    const startMs = Number(argv[0]);
    const endMs = Number(argv[1]);
    const limit = Math.max(1, Math.min(25, Number(argv[2]) || 10));
    const query = String(argv[3] || "").trim().toLowerCase();
    if (!Number.isFinite(startMs) || !Number.isFinite(endMs)) {
        throw new Error("Invalid calendar date range.");
    }
    const windowStart = new Date(startMs);
    const windowEnd = new Date(endMs);
    function isAuthError(err) {
        if (!err) return false;
        if (err.errorNumber === -1743) return true;
        return /not authorized|-1743|authorization/i.test(String(err.message || err));
    }
    const cal = Application("Calendar");
    const calendars = cal.calendars();
    const collected = [];
    for (let i = 0; i < calendars.length; i++) {
        const c = calendars[i];
        let calName = "";
        try { calName = String(c.name() || ""); } catch (e) {
            if (isAuthError(e)) throw e;
        }
        let events = [];
        try {
            events = c.events.whose({
                _and: [
                    {startDate: {_lessThanEquals: windowEnd}},
                    {endDate: {_greaterThanEquals: windowStart}}
                ]
            })();
        } catch (e) {
            if (isAuthError(e)) throw e;
            try {
                events = c.events();
            } catch (e2) {
                if (isAuthError(e2)) throw e2;
                continue;
            }
        }
        for (let j = 0; j < events.length; j++) {
            const ev = events[j];
            let sDate = null;
            let eDate = null;
            try { sDate = ev.startDate(); } catch (e) { continue; }
            try { eDate = ev.endDate(); } catch (e) { eDate = sDate; }
            if (!sDate || isNaN(sDate.getTime())) continue;
            const sMs = sDate.getTime();
            const eMs = (eDate && !isNaN(eDate.getTime())) ? eDate.getTime() : sMs;
            if (sMs > endMs || eMs < startMs) continue;
            let title = "";
            let loc = "";
            let desc = "";
            let url = "";
            try { title = String(ev.summary() || ""); } catch (e) {}
            try { loc = String(ev.location() || ""); } catch (e) {}
            try { desc = String(ev.description() || ""); } catch (e) {}
            try { url = String(ev.url() || ""); } catch (e) {}
            if (query) {
                const hay = (title + " " + loc + " " + desc).toLowerCase();
                if (hay.indexOf(query) === -1) continue;
            }
            collected.push({
                title: title,
                calendar: calName,
                start: sDate.toISOString(),
                end: (eDate && !isNaN(eDate.getTime())) ? eDate.toISOString() : "",
                startMs: sMs,
                location: loc,
                description: desc.slice(0, 4000),
                url: url
            });
        }
    }
    collected.sort(function(a, b) { return a.startMs - b.startMs; });
    const out = collected.slice(0, limit).map(function(item) {
        return {
            title: item.title,
            calendar: item.calendar,
            start: item.start,
            end: item.end,
            location: item.location,
            description: item.description,
            url: item.url
        };
    });
    return JSON.stringify(out);
}
""".strip()

_JXA_CALENDAR_CREATE = """
function run(argv) {
    const title = String(argv[0] || "").trim();
    const startMs = Number(argv[1]);
    const endMs = Number(argv[2]);
    const notes = String(argv[3] || "");
    const location = String(argv[4] || "");
    const calName = String(argv[5] || "").trim();
    if (!title) throw new Error("Missing event title.");
    if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs <= startMs) {
        throw new Error("Invalid event start/end time.");
    }
    function isAuthError(err) {
        if (!err) return false;
        if (err.errorNumber === -1743) return true;
        return /not authorized|-1743|authorization/i.test(String(err.message || err));
    }
    const cal = Application("Calendar");
    const calendars = cal.calendars();
    if (!calendars || calendars.length === 0) {
        throw new Error("No calendars found in Calendar.app.");
    }
    let target = null;
    if (calName) {
        const lower = calName.toLowerCase();
        for (let i = 0; i < calendars.length; i++) {
            let n = "";
            try { n = String(calendars[i].name() || ""); } catch (e) {
                if (isAuthError(e)) throw e;
            }
            if (n === calName || (!target && n.toLowerCase() === lower)) {
                target = calendars[i];
                if (n === calName) break;
            }
        }
        if (!target) {
            throw new Error("Calendar not found: " + calName);
        }
    } else {
        for (let i = 0; i < calendars.length; i++) {
            try {
                if (calendars[i].writable()) {
                    target = calendars[i];
                    break;
                }
            } catch (e) {
                if (isAuthError(e)) throw e;
            }
        }
        if (!target) target = calendars[0];
    }
    const props = {
        summary: title,
        startDate: new Date(startMs),
        endDate: new Date(endMs)
    };
    if (notes) props.description = notes;
    if (location) props.location = location;
    const ev = cal.Event(props);
    target.events.push(ev);
    let eid = "";
    try { eid = String(ev.id() || ""); } catch (e) {}
    let resolvedCal = calName;
    try { resolvedCal = String(target.name() || calName); } catch (e) {}
    return JSON.stringify({
        id: eid,
        calendar: resolvedCal,
        verified: Boolean(eid)
    });
}
""".strip()

_JXA_NOTES_SEARCH = """
function run(argv) {
    const query = String(argv[0] || "").trim();
    const limit = Math.max(1, Math.min(25, Number(argv[1]) || 10));
    if (!query) return "[]";
    function isAuthError(err) {
        if (!err) return false;
        if (err.errorNumber === -1743) return true;
        return /not authorized|-1743|authorization/i.test(String(err.message || err));
    }
    function stripHtml(html) {
        return String(html || "").replace(/<[^>]+>/g, " ").replace(/\\s+/g, " ").trim();
    }
    const Notes = Application("Notes");
    let matches = [];
    try {
        matches = Notes.notes.whose({
            _or: [
                {name: {_contains: query}},
                {plaintext: {_contains: query}}
            ]
        })();
    } catch (e) {
        if (isAuthError(e)) throw e;
        const qLower = query.toLowerCase();
        const all = Notes.notes();
        for (let i = 0; i < all.length; i++) {
            const n = all[i];
            let nm = "";
            let txt = "";
            try { nm = String(n.name() || ""); } catch (e2) {}
            try { txt = String(n.plaintext() || ""); } catch (e2) {
                try { txt = stripHtml(n.body()); } catch (e3) {}
            }
            if (nm.toLowerCase().indexOf(qLower) !== -1 || txt.toLowerCase().indexOf(qLower) !== -1) {
                matches.push(n);
            }
        }
    }
    const out = [];
    for (let i = 0; i < matches.length && out.length < limit; i++) {
        const n = matches[i];
        let title = "";
        let folder = "";
        let modified = "";
        let snippet = "";
        try { title = String(n.name() || ""); } catch (e) {}
        try {
            const container = n.container();
            folder = container ? String(container.name() || "") : "";
        } catch (e) {}
        try {
            const md = n.modificationDate();
            modified = md ? md.toISOString() : "";
        } catch (e) {}
        try { snippet = String(n.plaintext() || ""); } catch (e) {
            try { snippet = stripHtml(n.body()); } catch (e2) {}
        }
        snippet = snippet.replace(/\\s+/g, " ").trim().slice(0, 350);
        out.push({
            title: title,
            folder: folder,
            modified: modified,
            snippet: snippet
        });
    }
    return JSON.stringify(out);
}
""".strip()

_JXA_NOTES_APPEND = """
function run(argv) {
    const title = String(argv[0] || "").trim();
    const content = String(argv[1] || "");
    const timestamp = String(argv[2] || "");
    if (!title || !content) {
        throw new Error("Both note title and content are required.");
    }
    function isAuthError(err) {
        if (!err) return false;
        if (err.errorNumber === -1743) return true;
        return /not authorized|-1743|authorization/i.test(String(err.message || err));
    }
    function escapeHtml(s) {
        return String(s || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }
    const Notes = Application("Notes");
    let matches = [];
    try {
        matches = Notes.notes.whose({name: title})();
    } catch (e) {
        if (isAuthError(e)) throw e;
        const all = Notes.notes();
        for (let i = 0; i < all.length; i++) {
            try {
                if (String(all[i].name() || "") === title) matches.push(all[i]);
            } catch (e2) {}
        }
    }
    if (matches.length > 1) {
        const folders = [];
        for (let i = 0; i < matches.length; i++) {
            try {
                const c = matches[i].container();
                folders.push(c ? String(c.name() || "") : "");
            } catch (e) {
                folders.push("");
            }
        }
        return JSON.stringify({
            status: "ambiguous",
            count: matches.length,
            folders: folders
        });
    }
    const entryHtml = "<div><br>[" + escapeHtml(timestamp) + "] " +
        escapeHtml(content).replace(/\\r?\\n/g, "<br>") + "</div>";
    const probe = content.trim().split(/\\r?\\n/)[0].slice(0, 32);
    if (matches.length === 1) {
        const note = matches[0];
        let existing = "";
        try { existing = String(note.body() || ""); } catch (e) {
            if (isAuthError(e)) throw e;
        }
        note.body = existing + entryHtml;
        let folder = "";
        try {
            const c = note.container();
            folder = c ? String(c.name() || "") : "";
        } catch (e) {}
        let verified = false;
        try {
            const txt = String(note.plaintext() || "");
            verified = probe ? txt.indexOf(probe) !== -1 : true;
        } catch (e) {}
        return JSON.stringify({
            status: "appended",
            title: title,
            folder: folder,
            verified: verified
        });
    }
    let folderObj = null;
    try { folderObj = Notes.defaultAccount().defaultFolder(); } catch (e) {
        if (isAuthError(e)) throw e;
    }
    if (!folderObj) {
        const allFolders = Notes.folders();
        if (!allFolders || allFolders.length === 0) {
            throw new Error("No Apple Notes folder available.");
        }
        folderObj = allFolders[0];
    }
    const html = "<div>" + escapeHtml(title) + "</div>" + entryHtml;
    const created = Notes.Note({body: html});
    folderObj.notes.push(created);
    let folderName = "";
    try { folderName = String(folderObj.name() || ""); } catch (e) {}
    let verified = false;
    try {
        const txt = String(created.plaintext() || "");
        verified = probe ? txt.indexOf(probe) !== -1 : Boolean(created.id());
    } catch (e) {}
    return JSON.stringify({
        status: "created",
        title: title,
        folder: folderName,
        verified: verified
    });
}
""".strip()

_JXA_MAIL_UNREAD = """
function run(argv) {
    const limit = Math.max(1, Math.min(25, Number(argv[0]) || 5));
    const Mail = Application("Mail");
    const messages = Mail.inbox.messages.whose({readStatus: false})();
    const rows = [];
    for (let i = 0; i < messages.length; i++) {
        const m = messages[i];
        let dateMs = 0;
        let dateIso = "";
        try {
            const dateObj = m.dateReceived();
            if (dateObj && !isNaN(dateObj.getTime())) {
                dateMs = dateObj.getTime();
                dateIso = dateObj.toISOString();
            }
        } catch (e) {}
        let sender = "";
        let subject = "";
        try { sender = String(m.sender() || ""); } catch (e) {}
        try { subject = String(m.subject() || ""); } catch (e) {}
        rows.push({m: m, dateMs: dateMs, date: dateIso, sender: sender, subject: subject});
    }
    rows.sort(function(a, b) { return b.dateMs - a.dateMs; });
    const top = rows.slice(0, limit);
    const out = [];
    for (let i = 0; i < top.length; i++) {
        const item = top[i];
        let snippet = "";
        try {
            snippet = String(item.m.content() || "").replace(/\\s+/g, " ").trim().slice(0, 350);
        } catch (e) {}
        out.push({
            sender: item.sender,
            subject: item.subject,
            date: item.date,
            snippet: snippet
        });
    }
    return JSON.stringify(out);
}
""".strip()

# Draft-only JXA script: structurally has NO .send() call.
_JXA_MAIL_CREATE_DRAFT = """
function run(argv) {
    const toList = JSON.parse(String(argv[0] || "[]"));
    const ccList = JSON.parse(String(argv[1] || "[]"));
    const subject = String(argv[2] || "");
    const body = String(argv[3] || "");
    if (!Array.isArray(toList) || toList.length === 0) {
        throw new Error("At least one recipient email is required.");
    }
    const Mail = Application("Mail");
    const msg = Mail.OutgoingMessage({
        subject: subject,
        content: body,
        visible: true
    });
    Mail.outgoingMessages.push(msg);
    for (let i = 0; i < toList.length; i++) {
        msg.toRecipients.push(Mail.ToRecipient({address: String(toList[i])}));
    }
    if (Array.isArray(ccList)) {
        for (let i = 0; i < ccList.length; i++) {
            msg.ccRecipients.push(Mail.CcRecipient({address: String(ccList[i])}));
        }
    }
    let mid = "";
    try { mid = String(msg.id() || ""); } catch (e) {}
    let isVisible = false;
    try { isVisible = Boolean(msg.visible()); } catch (e) {}
    return JSON.stringify({
        id: mid,
        visible: isVisible,
        verified: Boolean(mid || isVisible)
    });
}
""".strip()

# Send JXA script: invoked ONLY from the core.confirm.request() callback.
_JXA_MAIL_SEND = """
function run(argv) {
    const toList = JSON.parse(String(argv[0] || "[]"));
    const ccList = JSON.parse(String(argv[1] || "[]"));
    const subject = String(argv[2] || "");
    const body = String(argv[3] || "");
    if (!Array.isArray(toList) || toList.length === 0) {
        throw new Error("At least one recipient email is required.");
    }
    const Mail = Application("Mail");
    const msg = Mail.OutgoingMessage({
        subject: subject,
        content: body,
        visible: false
    });
    Mail.outgoingMessages.push(msg);
    for (let i = 0; i < toList.length; i++) {
        msg.toRecipients.push(Mail.ToRecipient({address: String(toList[i])}));
    }
    if (Array.isArray(ccList)) {
        for (let i = 0; i < ccList.length; i++) {
            msg.ccRecipients.push(Mail.CcRecipient({address: String(ccList[i])}));
        }
    }
    msg.send();
    return JSON.stringify({
        sent: true,
        verified: false
    });
}
""".strip()

# ── Plugin metadata ──────────────────────────────────────────────────────────

PLUGIN = {
    "name": "apple_workspace",
    "description": (
        "Interact with Apple Calendar, Apple Notes, and Apple Mail on macOS. "
        "Use for checking today's or upcoming calendar events, joining a Zoom/Meet/Teams/Webex "
        "meeting from an event, creating a calendar event, searching or appending to Apple Notes, "
        "summarizing unread Mail.app messages, or drafting an email (sending requires HUD confirmation). "
        "Do NOT use this for quick system reminders — use reminder instead. "
        "Do NOT use this for iMessage, SMS, WhatsApp, or Telegram — use send_message instead."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": [
                    "calendar_today",
                    "calendar_next",
                    "calendar_join_meeting",
                    "calendar_create",
                    "notes_search",
                    "notes_append",
                    "mail_unread_summary",
                    "mail_draft",
                ],
                "description": "Workspace action to perform.",
            },
            "query": {
                "type": "STRING",
                "description": "Search text for notes_search or event filter for calendar_join_meeting.",
            },
            "limit": {
                "type": "INTEGER",
                "description": "Maximum number of items to return (calendar_today, calendar_next, notes_search, mail_unread_summary).",
            },
            "title": {
                "type": "STRING",
                "description": "Event title (calendar_create) or note title (notes_append).",
            },
            "start": {
                "type": "STRING",
                "description": "ISO 8601 start date/time for calendar_create (e.g. '2026-12-25T14:30:00').",
            },
            "duration_minutes": {
                "type": "INTEGER",
                "description": "Event duration in minutes for calendar_create (default 30).",
            },
            "notes": {
                "type": "STRING",
                "description": "Optional event notes/description for calendar_create.",
            },
            "location": {
                "type": "STRING",
                "description": "Optional event location or meeting URL for calendar_create.",
            },
            "calendar_name": {
                "type": "STRING",
                "description": "Optional target calendar name for calendar_create.",
            },
            "content": {
                "type": "STRING",
                "description": "Text to append for notes_append.",
            },
            "to": {
                "type": "STRING",
                "description": "Recipient contact name, alias, or email address for mail_draft.",
            },
            "cc": {
                "type": "STRING",
                "description": "Optional CC recipient name, alias, or email address (comma-separated for multiple) for mail_draft.",
            },
            "subject": {
                "type": "STRING",
                "description": "Email subject for mail_draft.",
            },
            "body": {
                "type": "STRING",
                "description": "Email body for mail_draft.",
            },
            "send": {
                "type": "BOOLEAN",
                "description": "If true on mail_draft, requests HUD confirmation before sending; false creates a visible draft only.",
            },
        },
        "required": ["action"],
    },
}

# ── Helpers ──────────────────────────────────────────────────────────────────


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    return default


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _maybe_show_content(player: Any, title: str, text: str) -> None:
    if player is None or not text:
        return
    try:
        player.show_content(title, text[:_MAX_DISPLAY_CHARS])
    except Exception:
        pass


def _log_problem(player: Any, message: str) -> None:
    if player is None:
        return
    try:
        player.write_log(message)
    except Exception:
        pass


def _run_jxa(
    script: str,
    args: tuple[str, ...] | list[str] = (),
    *,
    app_name: str,
    timeout: float = _JXA_TIMEOUT_S,
) -> tuple[bool, str, str]:
    cmd = ["osascript", "-l", "JavaScript", "-e", script, "--", *[str(a) for a in args]]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return False, "", "osascript was not found on this Mac."
    except subprocess.TimeoutExpired:
        return False, "", f"{app_name} request timed out after {timeout:g}s."
    except OSError as exc:
        return False, "", f"Could not invoke osascript for {app_name}: {exc}"

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if re.search(r"not authorized|-1743|authorization", stderr, re.IGNORECASE):
            return (
                False,
                "",
                (
                    f"{app_name} access was denied. Grant permission in "
                    f"System Settings > Privacy & Security > Automation."
                ),
            )
        summary = f"{app_name} request failed (exit code {proc.returncode})."
        if stderr:
            summary = f"{summary} {outcome.untrusted(app_name.lower(), stderr[:400])}"
        return False, "", summary

    return True, (proc.stdout or "").strip(), ""


def _parse_json_output(raw: str, app_name: str) -> tuple[Any, str]:
    if not raw:
        return None, ""
    try:
        return json.loads(raw), ""
    except ValueError:
        return None, f"{app_name} returned invalid JSON."


def _match_meeting_provider(hostname: str) -> str:
    host = hostname.lower().rstrip(".")
    for domain, provider in _MEETING_HOSTS:
        if host == domain or host.endswith(f".{domain}"):
            return provider
    return ""


def _extract_meeting_url(event: dict[str, Any]) -> tuple[str | None, str, str | None]:
    """Return (valid_https_url, provider, rejected_scheme).

    Only accepts https:// URLs belonging to known meeting providers without
    embedded credentials or control characters.
    """
    fields = (
        ("url", str(event.get("url") or "")),
        ("location", str(event.get("location") or "")),
        ("description", str(event.get("description") or "")),
    )
    rejected_scheme: str | None = None

    for field_name, raw_text in fields:
        if not raw_text:
            continue
        candidates = _URL_RE.findall(raw_text) + _SPECIAL_SCHEME_RE.findall(raw_text)
        for raw_candidate in candidates:
            candidate = raw_candidate.rstrip(".,;:!?")
            if any(ch.isspace() or ord(ch) < 32 for ch in candidate):
                continue
            try:
                parsed = urlsplit(candidate)
            except ValueError:
                continue
            scheme = (parsed.scheme or "").lower()
            netloc = parsed.netloc or ""
            host = (parsed.hostname or "").lower()
            netloc_suspicious = (
                "@" in netloc
                or "\\" in netloc
                or "%" in netloc
                or bool(parsed.username)
                or bool(parsed.password)
            )
            safe_host = bool(
                host
                and not netloc_suspicious
                and _SAFE_HOST_RE.fullmatch(host)
                and not host.startswith(".")
                and ".." not in host
            )
            provider = _match_meeting_provider(host) if safe_host else ""
            if scheme == "https" and provider:
                return candidate, provider, None
            if scheme != "https":
                if (
                    field_name in {"url", "location"}
                    or provider
                    or scheme in _NON_HTTPS_MEETING_SCHEMES
                ):
                    if rejected_scheme is None:
                        rejected_scheme = scheme or "unknown"

    return None, "", rejected_scheme


def _parse_iso_datetime(raw: str) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        local_tz = datetime.now().astimezone().tzinfo
        dt = dt.replace(tzinfo=local_tz)
    return dt


def _sanitize_header_text(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("\x00", "").strip()


def _resolve_email_recipient(query: str) -> tuple[str, str, str | None]:
    """Return (display_name, email, error_or_ask_outcome)."""
    q = (query or "").strip()
    if not q:
        return "", "", outcome.ask("mail_draft", "Who should receive this email?")

    res = contacts.resolve(q, channel="email")
    if res.status == "ambiguous":
        options = ", ".join(
            f"{c.name} ({c.emails[0]})" if c.emails else c.name for c in res.candidates[:5]
        )
        return "", "", outcome.ask(
            "mail_draft",
            f"Multiple contacts match '{q}': {options}. Which one should I use?",
        )
    if res.status == "error":
        return "", "", outcome.failed(
            "mail_draft",
            res.detail or f"Could not look up '{q}' in Contacts.",
        )
    if res.status != "exact" or res.contact is None or not res.contact.emails:
        return "", "", outcome.ask(
            "mail_draft",
            f"I could not find an email address for '{q}'. What email address should I use?",
        )

    addr = res.contact.emails[0].strip()
    if not _EMAIL_RE.fullmatch(addr):
        return "", "", outcome.failed(
            "mail_draft",
            f"Resolved contact '{q}' has an invalid email address.",
        )
    display_name = _sanitize_header_text(res.contact.name or addr)
    return display_name, addr, None


def _format_event_line(ev: dict[str, Any]) -> str:
    title = str(ev.get("title") or "(Untitled)").strip()
    start = str(ev.get("start") or "").strip()
    end = str(ev.get("end") or "").strip()
    cal = str(ev.get("calendar") or "").strip()
    location = str(ev.get("location") or "").strip()
    meeting_url, provider, _ = _extract_meeting_url(ev)
    parts = [f"- {title}"]
    if start:
        span = f"{start} to {end}" if end else start
        parts.append(f"({span})")
    if cal:
        parts.append(f"[{cal}]")
    if location:
        parts.append(f"@ {location}")
    if meeting_url:
        parts.append(f"{provider}: {meeting_url}")
    return " ".join(parts)


# ── Action handlers ──────────────────────────────────────────────────────────


def _calendar_query(
    action: str,
    start_dt: datetime,
    end_dt: datetime,
    limit: int,
    query: str = "",
) -> tuple[list[dict[str, Any]] | None, str]:
    start_ms = str(int(start_dt.timestamp() * 1000))
    end_ms = str(int(end_dt.timestamp() * 1000))
    ok, raw, err = _run_jxa(
        _JXA_CALENDAR_LIST,
        [start_ms, end_ms, str(limit), query],
        app_name="Calendar",
    )
    if not ok:
        return None, err
    data, parse_err = _parse_json_output(raw, "Calendar")
    if parse_err:
        return None, parse_err
    if not isinstance(data, list):
        return [], ""
    return [item for item in data if isinstance(item, dict)], ""


def _handle_calendar_list(action: str, params: dict[str, Any], player: Any) -> str:
    now_local = datetime.now().astimezone()
    if action == "calendar_today":
        start_dt = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = start_dt + timedelta(days=1) - timedelta(milliseconds=1)
        limit = _clamp_int(params.get("limit"), _DEFAULT_CALENDAR_LIMIT, 1, _MAX_ITEMS)
        panel_title = "Calendar — Today"
    else:
        start_dt = now_local
        end_dt = now_local + timedelta(days=7)
        limit = _clamp_int(params.get("limit"), _DEFAULT_NEXT_LIMIT, 1, _MAX_ITEMS)
        panel_title = "Calendar — Upcoming"

    events, err = _calendar_query(action, start_dt, end_dt, limit)
    if events is None:
        _log_problem(player, f"[calendar] {err[:160]}")
        return outcome.failed(action, err)
    if not events:
        return outcome.done(action, count=0)

    lines = [_format_event_line(ev) for ev in events]
    display_text = "\n".join(lines)
    _maybe_show_content(player, panel_title, display_text)
    return (
        outcome.done(action, count=len(events))
        + "\n"
        + outcome.untrusted("calendar", display_text[:_MAX_RETURN_CHARS])
    )


def _handle_calendar_join_meeting(params: dict[str, Any], player: Any) -> str:
    query = str(params.get("query") or "").strip()
    now_utc = datetime.now(timezone.utc)
    start_dt = now_utc - timedelta(minutes=15)
    end_dt = now_utc + timedelta(hours=24)

    events, err = _calendar_query("calendar_join_meeting", start_dt, end_dt, _MAX_ITEMS, query=query)
    if events is None:
        _log_problem(player, f"[calendar] {err[:160]}")
        return outcome.failed("calendar_join_meeting", err)
    if not events:
        detail = f"No matching upcoming event found for '{query}'." if query else "No upcoming events found."
        return outcome.failed("calendar_join_meeting", detail)

    first_rejected: tuple[str, str] | None = None
    for ev in events:
        url, provider, rejected = _extract_meeting_url(ev)
        if url:
            try:
                proc = subprocess.run(
                    ["open", url],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_OPEN_TIMEOUT_S,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return outcome.failed("calendar_join_meeting", f"Could not open meeting URL: {exc}", url=url)
            if proc.returncode != 0:
                return outcome.failed(
                    "calendar_join_meeting",
                    f"macOS open failed (exit code {proc.returncode}).",
                    url=url,
                )
            title = str(ev.get("title") or "").strip()
            msg = outcome.unverified(
                "calendar_join_meeting",
                "Requested macOS to open the meeting URL; confirm it opened in your browser or app.",
                provider=provider,
                url=url,
            )
            if title:
                msg += "\n" + outcome.untrusted("calendar", title[:200])
            return msg
        if rejected and first_rejected is None:
            first_rejected = (rejected, str(ev.get("title") or "").strip())

    if first_rejected is not None:
        bad_scheme, title = first_rejected
        msg = outcome.failed(
            "calendar_join_meeting",
            f"Refused to open non-HTTPS URL scheme '{bad_scheme}'. Only https:// meeting links are allowed.",
        )
        if title:
            msg += "\n" + outcome.untrusted("calendar", title[:200])
        return msg

    return outcome.failed(
        "calendar_join_meeting",
        "No supported HTTPS meeting link (Zoom, Google Meet, Microsoft Teams, or Webex) found.",
    )


def _handle_calendar_create(params: dict[str, Any], player: Any) -> str:
    title = str(params.get("title") or "").strip()
    start_raw = str(params.get("start") or "").strip()
    if not title:
        return outcome.ask("calendar_create", "What should the calendar event be titled?")
    if not start_raw:
        return outcome.ask("calendar_create", "When should the calendar event start?")

    start_dt = _parse_iso_datetime(start_raw)
    if start_dt is None:
        return outcome.failed(
            "calendar_create",
            f"Invalid ISO 8601 start date/time '{start_raw}'.",
        )

    duration = _clamp_int(
        params.get("duration_minutes"),
        _DEFAULT_DURATION_MINUTES,
        _MIN_DURATION_MINUTES,
        _MAX_DURATION_MINUTES,
    )
    end_dt = start_dt + timedelta(minutes=duration)
    notes = str(params.get("notes") or "")
    location = str(params.get("location") or "")
    calendar_name = str(params.get("calendar_name") or "").strip()

    ok, raw, err = _run_jxa(
        _JXA_CALENDAR_CREATE,
        [
            title,
            str(int(start_dt.timestamp() * 1000)),
            str(int(end_dt.timestamp() * 1000)),
            notes,
            location,
            calendar_name,
        ],
        app_name="Calendar",
    )
    if not ok:
        _log_problem(player, f"[calendar] {err[:160]}")
        return outcome.failed("calendar_create", err)

    data, parse_err = _parse_json_output(raw, "Calendar")
    if parse_err or not isinstance(data, dict):
        return outcome.unverified(
            "calendar_create",
            parse_err or "Calendar returned no confirmation data; check Calendar.app.",
            title=title,
            start=start_dt.isoformat(),
        )

    verified = bool(data.get("verified"))
    resolved_cal = str(data.get("calendar") or calendar_name or "default")
    if verified:
        return outcome.done(
            "calendar_create",
            title=title,
            calendar=resolved_cal,
            start=start_dt.isoformat(),
            duration_minutes=duration,
            verified=True,
        )
    return outcome.unverified(
        "calendar_create",
        "Event creation returned without an event ID; check Calendar.app to confirm.",
        title=title,
        calendar=resolved_cal,
        start=start_dt.isoformat(),
    )


def _handle_notes_search(params: dict[str, Any], player: Any) -> str:
    query = str(params.get("query") or "").strip()
    if not query:
        return outcome.ask("notes_search", "What should I search for in Apple Notes?")
    limit = _clamp_int(params.get("limit"), _DEFAULT_NOTES_LIMIT, 1, _MAX_ITEMS)

    ok, raw, err = _run_jxa(_JXA_NOTES_SEARCH, [query, str(limit)], app_name="Notes")
    if not ok:
        _log_problem(player, f"[notes] {err[:160]}")
        return outcome.failed("notes_search", err)

    data, parse_err = _parse_json_output(raw, "Notes")
    if parse_err:
        return outcome.failed("notes_search", parse_err)
    notes = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
    if not notes:
        return outcome.done("notes_search", count=0)

    lines: list[str] = []
    for item in notes:
        title = str(item.get("title") or "(Untitled)").strip()
        folder = str(item.get("folder") or "").strip()
        snippet = str(item.get("snippet") or "").strip()[:_MAX_SNIPPET_CHARS]
        header = f"- {title} [{folder}]" if folder else f"- {title}"
        lines.append(f"{header}: {snippet}" if snippet else header)

    display_text = "\n".join(lines)
    _maybe_show_content(player, "Apple Notes Search", display_text)
    return (
        outcome.done("notes_search", count=len(notes))
        + "\n"
        + outcome.untrusted("notes", display_text[:_MAX_RETURN_CHARS])
    )


def _handle_notes_append(params: dict[str, Any], player: Any) -> str:
    title = str(params.get("title") or "").strip()
    content = str(params.get("content") or "")
    if not title:
        return outcome.ask("notes_append", "Which Apple Note title should I append to?")
    if not content.strip():
        return outcome.ask("notes_append", "What text should I append to that note?")

    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    ok, raw, err = _run_jxa(_JXA_NOTES_APPEND, [title, content, timestamp], app_name="Notes")
    if not ok:
        _log_problem(player, f"[notes] {err[:160]}")
        return outcome.failed("notes_append", err)

    data, parse_err = _parse_json_output(raw, "Notes")
    if parse_err or not isinstance(data, dict):
        return outcome.unverified(
            "notes_append",
            parse_err or "Notes returned no confirmation data; check Notes.app.",
            title=title,
        )

    status = str(data.get("status") or "")
    if status == "ambiguous":
        count = data.get("count", "multiple")
        folders = ", ".join(str(f) for f in (data.get("folders") or []) if f)
        msg = outcome.ask(
            "notes_append",
            f"Found {count} notes titled '{title}'. Please specify which note or rename one first.",
        )
        if folders:
            msg += "\n" + outcome.untrusted("notes", f"Folders: {folders}")
        return msg

    folder = str(data.get("folder") or "")
    verified = bool(data.get("verified"))
    if verified:
        return outcome.done(
            "notes_append",
            mode=status or "appended",
            title=title,
            folder=folder or None,
            verified=True,
        )
    return outcome.unverified(
        "notes_append",
        "Requested update to Apple Notes, but could not verify the appended text.",
        mode=status or "appended",
        title=title,
        folder=folder or None,
    )


def _handle_mail_unread_summary(params: dict[str, Any], player: Any) -> str:
    limit = _clamp_int(params.get("limit"), _DEFAULT_MAIL_LIMIT, 1, _MAX_ITEMS)
    ok, raw, err = _run_jxa(_JXA_MAIL_UNREAD, [str(limit)], app_name="Mail")
    if not ok:
        _log_problem(player, f"[mail] {err[:160]}")
        return outcome.failed("mail_unread_summary", err)

    data, parse_err = _parse_json_output(raw, "Mail")
    if parse_err:
        return outcome.failed("mail_unread_summary", parse_err)
    messages = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
    if not messages:
        return outcome.done("mail_unread_summary", count=0)

    lines: list[str] = []
    for item in messages:
        sender = str(item.get("sender") or "Unknown sender").strip()
        subject = str(item.get("subject") or "(No subject)").strip()
        date_str = str(item.get("date") or "").strip()
        snippet = str(item.get("snippet") or "").strip()[:_MAX_SNIPPET_CHARS]
        head = f"- From: {sender} | Subject: {subject}"
        if date_str:
            head += f" ({date_str})"
        lines.append(f"{head}\n  {snippet}" if snippet else head)

    display_text = "\n".join(lines)
    _maybe_show_content(player, "Unread Mail", display_text)
    return (
        outcome.done("mail_unread_summary", count=len(messages))
        + "\n"
        + outcome.untrusted("mail", display_text[:_MAX_RETURN_CHARS])
    )


def _send_mail_jxa(to_emails: list[str], cc_emails: list[str], subject: str, body: str) -> str:
    ok, raw, err = _run_jxa(
        _JXA_MAIL_SEND,
        [json.dumps(to_emails), json.dumps(cc_emails), subject, body],
        app_name="Mail",
    )
    if not ok:
        return outcome.failed("mail_send", err, to=",".join(to_emails))

    _parse_json_output(raw, "Mail")
    return outcome.unverified(
        "mail_send",
        "Requested Mail.app to send the email; check Sent mailbox to confirm delivery.",
        to=",".join(to_emails),
    )


def _report_mail_send(player: Any, recipient: str, result: str) -> None:
    print(f"[AppleWorkspace] {result[:160]}")
    if player is None:
        return
    if outcome.is_problem(result):
        _log_problem(player, f"[mail] send to {recipient} needs checking — see terminal.")
    if hasattr(player, "request_say"):
        try:
            player.request_say(
                "Tell the user briefly in their own language what happened with the email: "
                + result
            )
        except Exception:
            pass


def _create_mail_draft(
    to_email: str,
    cc_emails: list[str],
    subject: str,
    body: str,
    player: Any,
) -> tuple[str, str]:
    """Create a visible Mail.app draft only. Returns (status_kind, outcome_str)."""
    ok, raw, jxa_err = _run_jxa(
        _JXA_MAIL_CREATE_DRAFT,
        [json.dumps([to_email]), json.dumps(cc_emails), subject, body],
        app_name="Mail",
    )
    if not ok:
        _log_problem(player, f"[mail] {jxa_err[:160]}")
        return "failed", outcome.failed("mail_draft", jxa_err, to=to_email)

    data, parse_err = _parse_json_output(raw, "Mail")
    if parse_err or not isinstance(data, dict):
        return "unverified", outcome.unverified(
            "mail_draft",
            parse_err or "Mail returned no confirmation data; check open draft windows.",
            to=to_email,
            sent=False,
        )

    verified = bool(data.get("verified"))
    if verified:
        return "done", outcome.done(
            "mail_draft",
            to=to_email,
            sent=False,
            visible=bool(data.get("visible", True)),
            verified=True,
        )
    return "unverified", outcome.unverified(
        "mail_draft",
        "Requested a visible draft in Mail.app, but could not confirm it opened.",
        to=to_email,
        sent=False,
    )


def _handle_mail_draft(params: dict[str, Any], player: Any) -> str:
    to_raw = str(params.get("to") or "").strip()
    cc_raw = str(params.get("cc") or "").strip()
    subject = _sanitize_header_text(str(params.get("subject") or ""))
    body = str(params.get("body") or "")
    should_send = _parse_bool(params.get("send"), False)

    display_name, to_email, err = _resolve_email_recipient(to_raw)
    if err is not None:
        return err

    cc_emails: list[str] = []
    if cc_raw:
        for part in cc_raw.split(","):
            token = part.strip()
            if not token:
                continue
            _, cc_addr, cc_err = _resolve_email_recipient(token)
            if cc_err is not None:
                return cc_err
            cc_emails.append(cc_addr)

    if should_send:
        if len(body) > _MAX_CONFIRM_BODY_CHARS:
            draft_status, draft_result = _create_mail_draft(to_email, cc_emails, subject, body, player)
            if draft_status == "failed":
                return draft_result
            draft_note = (
                "I opened it as a visible draft in Mail.app (not sent)"
                if draft_status == "done"
                else "I requested a visible draft in Mail.app (not sent), though I could not confirm it opened"
            )
            return outcome.ask(
                "mail_draft",
                (
                    f"This email body is {len(body)} characters, which is too long to review "
                    f"completely in the HUD confirmation banner. {draft_note}; please review "
                    f"and send it directly from Mail.app."
                ),
                to=to_email,
                sent=False,
                length=len(body),
                draft_verified=draft_status == "done",
            )

        detail_lines = [f"To: {display_name} <{to_email}>"]
        if cc_emails:
            detail_lines.append(f"CC: {', '.join(cc_emails)}")
        detail_lines.append(f"Subject: {subject or '(No subject)'}")
        detail_lines.append("")
        detail_lines.append(body)

        def _run_confirmed() -> str:
            return _send_mail_jxa([to_email], cc_emails, subject, body)

        return confirm.request(
            key=f"apple_workspace:mail_send:{to_email}",
            title=f"Send email to {display_name}",
            detail="\n".join(detail_lines),
            run=_run_confirmed,
            report=lambda res: _report_mail_send(player, display_name, res),
        )

    _, draft_result = _create_mail_draft(to_email, cc_emails, subject, body, player)
    return draft_result


# ── Entrypoint ───────────────────────────────────────────────────────────────


def run(parameters: dict, player=None, session_memory=None) -> str:
    """Execute an Apple Calendar, Notes, or Mail action safely off the Qt thread."""
    del session_memory
    params = parameters if isinstance(parameters, dict) else {}
    action = str(params.get("action") or "").strip().lower()

    try:
        if sys.platform != "darwin":
            return outcome.failed(
                action or "apple_workspace",
                "Apple Workspace (Calendar, Notes, and Mail) is only available on macOS.",
            )

        if action in {"calendar_today", "calendar_next"}:
            return _handle_calendar_list(action, params, player)
        if action == "calendar_join_meeting":
            return _handle_calendar_join_meeting(params, player)
        if action == "calendar_create":
            return _handle_calendar_create(params, player)
        if action == "notes_search":
            return _handle_notes_search(params, player)
        if action == "notes_append":
            return _handle_notes_append(params, player)
        if action == "mail_unread_summary":
            return _handle_mail_unread_summary(params, player)
        if action == "mail_draft":
            return _handle_mail_draft(params, player)

        return outcome.failed(
            "apple_workspace",
            f"Unsupported action '{action}'.",
        )
    except Exception as exc:
        return outcome.failed(action or "apple_workspace", f"Apple Workspace failed: {exc}")
