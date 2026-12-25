"""macOS Contacts.app lookup, config alias resolution, and E.164 normalization."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Literal

from memory.config_manager import get_plugin_config

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_HANDLE_RE = re.compile(r"^@[A-Za-z0-9_]{2,64}$")
_JXA_TIMEOUT_S = 6.0

_JXA_FIND_CONTACTS = """
function run(argv) {
    const query = (argv && argv.length > 0 ? String(argv[0]) : "").trim();
    if (!query) return "[]";
    const Contacts = Application("Contacts");
    const seen = new Set();
    const matches = [];
    function collect(list) {
        for (let i = 0; i < list.length; i++) {
            const p = list[i];
            let pid = "";
            try { pid = String(p.id() || ""); } catch (e) { pid = ""; }
            if (pid) {
                if (seen.has(pid)) continue;
                seen.add(pid);
            }
            matches.push(p);
        }
    }
    function isAuthError(err) {
        if (!err) return false;
        if (err.errorNumber === -1743) return true;
        const msg = String(err.message || err);
        return /not authorized|-1743|authorization/i.test(msg);
    }
    const specs = [
        {name: {_contains: query}},
        {firstName: {_contains: query}},
        {lastName: {_contains: query}},
        {nickname: {_contains: query}}
    ];
    let anySucceeded = false;
    let firstError = null;
    for (let i = 0; i < specs.length; i++) {
        try {
            collect(Contacts.people.whose(specs[i])());
            anySucceeded = true;
        } catch (e) {
            if (isAuthError(e)) throw e;
            if (!firstError) firstError = e;
        }
    }
    if (!anySucceeded && firstError) throw firstError;
    const out = [];
    for (let i = 0; i < matches.length; i++) {
        const p = matches[i];
        let name = "";
        try { name = p.name() || ""; } catch (e) {}
        if (!name) {
            let fn = "";
            let ln = "";
            try { fn = p.firstName() || ""; } catch (e) {}
            try { ln = p.lastName() || ""; } catch (e) {}
            name = (fn + " " + ln).trim();
        }
        const phones = [];
        try {
            const ps = p.phones();
            for (let j = 0; j < ps.length; j++) {
                const v = ps[j].value();
                if (v) phones.push(String(v));
            }
        } catch (e) {}
        const emails = [];
        try {
            const es = p.emails();
            for (let j = 0; j < es.length; j++) {
                const v = es[j].value();
                if (v) emails.push(String(v));
            }
        } catch (e) {}
        const instantMessages = [];
        try {
            const ims = p.instantMessages();
            for (let j = 0; j < ims.length; j++) {
                let svc = "";
                let user = "";
                try { svc = String(ims[j].service() || ""); } catch (e) {}
                try { user = String(ims[j].username() || ""); } catch (e) {}
                if (user) instantMessages.push({service: svc, username: user});
            }
        } catch (e) {}
        out.push({
            name: String(name),
            phones: phones,
            emails: emails,
            instantMessages: instantMessages
        });
    }
    return JSON.stringify(out);
}
""".strip()


@dataclass(frozen=True)
class Contact:
    """Resolved contact record across direct input, aliases, or Contacts.app."""

    name: str
    phones: tuple[str, ...]
    emails: tuple[str, ...]
    telegram: str = ""
    source: str = "contacts"


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving a contact query for an optional messaging channel."""

    status: Literal["exact", "ambiguous", "not_found", "error"]
    contact: Contact | None = None
    candidates: tuple[Contact, ...] = ()
    detail: str = ""


def normalize_phone(raw: str, default_country_code: str = "") -> str:
    """Return digits-only E.164 with leading '+' when country code is known, else '' if <7 digits."""
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    if re.search(r"[A-Za-z@]", s) or not re.fullmatch(r"^\+?[\d\s().-]+$", s):
        return ""
    has_plus = s.startswith("+")
    digits = re.sub(r"\D", "", s)
    if not has_plus and digits.startswith("00"):
        digits = digits[2:]
        has_plus = True
    if len(digits) < 7:
        return ""
    if has_plus:
        return f"+{digits}"
    cc_digits = re.sub(r"\D", "", default_country_code or "")
    if cc_digits:
        if digits.startswith(cc_digits) and len(digits) > len(cc_digits) + 8:
            return f"+{digits}"
        return f"+{cc_digits}{digits}"
    return digits


def _supports_channel(contact: Contact, channel: str) -> bool:
    ch = (channel or "").strip().lower()
    if not ch:
        return True
    if ch in {"whatsapp", "sms"}:
        return bool(contact.phones)
    if ch in {"imessage", "messages", "text"}:
        return bool(contact.phones or contact.emails)
    if ch == "email":
        return bool(contact.emails)
    if ch == "telegram":
        return bool(contact.telegram or contact.phones)
    return True


def _dedupe_phones(raw_values: list[str] | tuple[str, ...], default_cc: str) -> tuple[str, ...]:
    seen: list[str] = []
    for item in raw_values:
        if not isinstance(item, str):
            continue
        norm = normalize_phone(item, default_country_code=default_cc)
        if norm and norm not in seen:
            seen.append(norm)
    return tuple(seen)


def _dedupe_emails(raw_values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: list[str] = []
    seen_lower: set[str] = set()
    for item in raw_values:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            seen_lower.add(cleaned.lower())
            seen.append(cleaned)
    return tuple(seen)


def _extract_telegram(rec: dict) -> str:
    direct = str(rec.get("telegram", "") or "").strip()
    if direct:
        return direct
    ims = rec.get("instantMessages")
    if not isinstance(ims, list):
        return ""
    for item in ims:
        if isinstance(item, dict):
            service = str(item.get("service", "") or "").strip().lower()
            username = str(item.get("username", "") or "").strip()
            if username and ("telegram" in service or (not service and username.startswith("@"))):
                return username
        elif isinstance(item, str) and item.strip().startswith("@"):
            return item.strip()
    return ""


def _resolve_direct(query: str, default_cc: str, channel: str) -> ResolveResult | None:
    phone = normalize_phone(query, default_country_code=default_cc)
    if phone:
        contact = Contact(name=phone, phones=(phone,), emails=(), source="direct")
        if _supports_channel(contact, channel):
            return ResolveResult(status="exact", contact=contact, candidates=(contact,))
        return ResolveResult(
            status="not_found",
            detail=f"'{query}' is a phone number and cannot be used for {channel}.",
        )

    if _EMAIL_RE.fullmatch(query):
        contact = Contact(name=query, phones=(), emails=(query,), source="direct")
        if _supports_channel(contact, channel):
            return ResolveResult(status="exact", contact=contact, candidates=(contact,))
        return ResolveResult(
            status="not_found",
            detail=f"'{query}' is an email address and cannot be used for {channel}.",
        )

    if _HANDLE_RE.fullmatch(query):
        contact = Contact(name=query, phones=(), emails=(), telegram=query, source="direct")
        if _supports_channel(contact, channel):
            return ResolveResult(status="exact", contact=contact, candidates=(contact,))
        return ResolveResult(
            status="not_found",
            detail=f"'{query}' is a handle and cannot be used for {channel}.",
        )

    return None


def _alias_to_contact(alias_key: str, entry: dict, default_cc: str) -> Contact:
    raw_phones: list[str] = []
    if isinstance(entry.get("phones"), (list, tuple)):
        raw_phones.extend(str(p) for p in entry["phones"] if p)
    if entry.get("phone"):
        raw_phones.append(str(entry["phone"]))

    raw_emails: list[str] = []
    if isinstance(entry.get("emails"), (list, tuple)):
        raw_emails.extend(str(e) for e in entry["emails"] if e)
    if entry.get("email"):
        raw_emails.append(str(entry["email"]))

    name = str(entry.get("name", "") or "").strip() or alias_key.strip()
    telegram = str(entry.get("telegram", "") or "").strip()
    return Contact(
        name=name,
        phones=_dedupe_phones(raw_phones, default_cc),
        emails=_dedupe_emails(raw_emails),
        telegram=telegram,
        source="alias",
    )


def _resolve_alias(
    query: str,
    aliases: dict,
    default_cc: str,
    channel: str,
) -> ResolveResult | None:
    if not isinstance(aliases, dict):
        return None
    q_norm = " ".join(query.lower().split())
    for key, entry in aliases.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            continue
        if " ".join(key.lower().split()) == q_norm:
            contact = _alias_to_contact(key, entry, default_cc)
            if _supports_channel(contact, channel):
                return ResolveResult(status="exact", contact=contact, candidates=(contact,))
            return ResolveResult(
                status="not_found",
                detail=f"Alias '{key}' ({contact.name}) cannot be used for {channel}.",
            )
    return None


def _query_macos_contacts(query: str, default_cc: str) -> tuple[list[Contact], str]:
    cmd = ["osascript", "-l", "JavaScript", "-e", _JXA_FIND_CONTACTS, "--", query]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_JXA_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return [], f"Contacts lookup timed out after {_JXA_TIMEOUT_S:g} seconds."
    except OSError as exc:
        return [], f"Failed to run Contacts lookup: {exc}"

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        detail = (
            "Contacts access was denied or failed. "
            "Grant access in System Settings > Privacy & Security > Contacts."
        )
        if stderr:
            detail = f"{detail} ({stderr})"
        return [], detail

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return [], ""

    try:
        records = json.loads(raw_out)
    except ValueError:
        return [], "Contacts lookup returned invalid JSON."

    if not isinstance(records, list):
        return [], "Contacts lookup returned unexpected data."

    contacts: list[Contact] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        name = str(rec.get("name", "") or "").strip()
        phones = _dedupe_phones(
            rec.get("phones") if isinstance(rec.get("phones"), list) else [],
            default_cc,
        )
        emails = _dedupe_emails(
            rec.get("emails") if isinstance(rec.get("emails"), list) else [],
        )
        telegram = _extract_telegram(rec)
        resolved_name = name or (phones[0] if phones else (emails[0] if emails else telegram))
        if not resolved_name and not phones and not emails and not telegram:
            continue
        contact = Contact(
            name=resolved_name,
            phones=phones,
            emails=emails,
            telegram=telegram,
            source="contacts",
        )
        if contact not in contacts:
            contacts.append(contact)
    return contacts, ""


def resolve(query: str, *, channel: str = "") -> ResolveResult:
    """Resolve a name, alias, phone, email, or @handle to a Contact."""
    q = (query or "").strip()
    if not q:
        return ResolveResult(status="not_found", detail="Empty contact query.")

    cfg = get_plugin_config("contacts") or {}
    default_cc = str(cfg.get("default_country_code", "") or "").strip()
    aliases = cfg.get("aliases")
    ch = (channel or "").strip().lower()

    direct = _resolve_direct(q, default_cc, ch)
    if direct is not None:
        return direct

    alias_res = _resolve_alias(q, aliases, default_cc, ch)
    if alias_res is not None:
        return alias_res

    if sys.platform != "darwin":
        return ResolveResult(
            status="not_found",
            detail=f"No matching contact or alias found for '{q}'.",
        )

    contacts, err = _query_macos_contacts(q, default_cc)
    if err:
        return ResolveResult(status="error", detail=err)

    if not contacts:
        return ResolveResult(status="not_found", detail=f"No contacts matched '{q}'.")

    capable = [c for c in contacts if _supports_channel(c, ch)]
    if not capable:
        return ResolveResult(
            status="not_found",
            detail=f"Found contact(s) for '{q}', but none support {ch}.",
        )

    q_norm = " ".join(q.lower().split())
    exact_name_matches = [c for c in capable if " ".join(c.name.lower().split()) == q_norm]
    winners = exact_name_matches if exact_name_matches else capable

    if len(winners) == 1:
        return ResolveResult(status="exact", contact=winners[0], candidates=(winners[0],))

    return ResolveResult(
        status="ambiguous",
        candidates=tuple(winners),
        detail=f"Multiple contacts match '{q}'.",
    )
