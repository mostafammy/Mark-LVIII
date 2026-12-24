"""Owner-only plugin to enroll, list, update, add context notes, and remove recognized people."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from core.security import speaker_engine
from core.security.access_policy import GUEST_TOOL_PRESETS, resolve_guest_tools
from core.security.identity import IdentityContext
from core.security.person_store import OWNER_ID, PersonStore, Role

_CFG_LOCK = threading.Lock()
_PERSON_STORE: PersonStore | None = None
_IDENTITY_CTX: IdentityContext | None = None
_FACE_SVC_GETTER: Callable[[], Any] | None = None
_VOICE_SVC_GETTER: Callable[[], Any] | None = None
_OPEN_VOICE_ENROLL_CB: Callable[..., Any] | None = None

_HOUR_SECONDS = 3_600.0
_DAY_SECONDS = 86_400.0

PLUGIN = {
    "name": "people_access",
    "description": (
        "Owner-only tool to recognize and manage other people (friends, family, colleagues) "
        "for Face Lock and Voice Lock. Use when the owner says to recognize, add, list, "
        "remove, change role (guest/trusted), set allowed tools for a guest, or save context notes."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["enroll", "list", "remove", "set_role", "set_notes", "set_tools"],
                "description": "One of: enroll, list, remove, set_role, set_notes, set_tools.",
            },
            "name": {
                "type": "STRING",
                "description": "Display name of the person (e.g. 'Alex').",
            },
            "role": {
                "type": "STRING",
                "enum": ["guest", "trusted"],
                "description": "Access role for non-owner: 'guest' (default) or 'trusted'.",
            },
            "duration": {
                "type": "STRING",
                "enum": ["permanent", "1h", "4h", "24h", "session"],
                "description": "How long access lasts: 'permanent' (default), '1h', '4h', '24h', or 'session'.",
            },
            "modalities": {
                "type": "STRING",
                "enum": ["both", "face", "voice"],
                "description": "Which biometrics to enroll: 'both', 'face', or 'voice' (auto-selects available if omitted).",
            },
            "allowed_tools": {
                "type": "STRING",
                "description": (
                    "Comma-separated tool names or presets for a guest: "
                    f"{', '.join(sorted(GUEST_TOOL_PRESETS.keys()))}, or 'default'."
                ),
            },
            "notes": {
                "type": "STRING",
                "description": "Optional context note about this person (role, relationship, team, project).",
            },
        },
        "required": ["action"],
    },
}


def configure(
    person_store: PersonStore | None = None,
    identity_ctx: IdentityContext | None = None,
    face_service_getter: Callable[[], Any] | None = None,
    voice_service_getter: Callable[[], Any] | None = None,
    open_voice_enroll_cb: Callable[..., Any] | None = None,
) -> None:
    """Attach shared security services and Qt voice-enrollment callback."""
    global _PERSON_STORE, _IDENTITY_CTX, _FACE_SVC_GETTER, _VOICE_SVC_GETTER, _OPEN_VOICE_ENROLL_CB
    with _CFG_LOCK:
        if person_store is not None:
            _PERSON_STORE = person_store
        if identity_ctx is not None:
            _IDENTITY_CTX = identity_ctx
        if face_service_getter is not None:
            _FACE_SVC_GETTER = face_service_getter
        if voice_service_getter is not None:
            _VOICE_SVC_GETTER = voice_service_getter
        if open_voice_enroll_cb is not None:
            _OPEN_VOICE_ENROLL_CB = open_voice_enroll_cb


def _log(player: Any, message: str) -> None:
    if player is not None:
        try:
            player.write_log(message)
            return
        except Exception:
            pass
    print(message, flush=True)


def _expires_for(duration: str) -> tuple[float | None, bool]:
    norm = str(duration or "permanent").strip().lower()
    if norm == "1h":
        return (time.time() + _HOUR_SECONDS, False)
    if norm == "4h":
        return (time.time() + 4.0 * _HOUR_SECONDS, False)
    if norm == "24h":
        return (time.time() + _DAY_SECONDS, False)
    if norm == "session":
        return (None, True)
    return (None, False)


def _is_owner_target(name: str, store: PersonStore | None) -> bool:
    low = str(name or "").strip().lower()
    if low == OWNER_ID:
        return True
    if store is not None:
        rec = store.find_by_name(name)
        if rec is not None and rec.person_id == OWNER_ID:
            return True
    return False


def _run_two_stage_enroll(
    *,
    person_id: str,
    name: str,
    role: Role,
    expires_at: float | None,
    session_only: bool,
    modalities: str,
    notes: str,
    player: Any,
    face_svc: Any,
    voice_svc: Any,
    open_voice_cb: Callable[..., Any] | None,
) -> None:
    """Background worker: Stage 1 Face -> Stage 2 Voice overlay trigger."""
    if modalities in ("both", "face"):
        if face_svc is None:
            _log(player, f"SYS: Face Lock is unavailable — cannot enroll face for {name}.")
            return
        try:
            ok, msg = face_svc.enroll_person(
                person_id,
                name,
                role,
                expires_at=expires_at,
                session_only=session_only,
                notes=notes if notes else None,
            )
        except Exception as exc:
            ok, msg = False, f"Face enrollment failed: {exc}"
        if not ok:
            _log(player, f"SYS: Enrollment aborted for {name}: {msg}")
            return
        _log(player, f"SYS: {msg}")

    if modalities in ("both", "voice"):
        voice_ready = bool(speaker_engine.is_ready())
        if voice_svc is not None:
            try:
                voice_ready = bool(voice_svc.status().get("ready", voice_ready))
            except Exception:
                pass
        if not voice_ready:
            _log(
                player,
                f"SYS: Voice Lock model is not installed yet — install it in CONTROLS → VOICE LOCK to enroll {name}'s voice.",
            )
            return
        if callable(open_voice_cb):
            open_voice_cb(
                person_id=person_id,
                name=name,
                role=role.value,
                expires_at=expires_at,
                session_only=session_only,
                notes=notes,
            )
        elif player is not None and hasattr(player, "open_voice_enroll"):
            player.open_voice_enroll(
                person_id,
                name,
                role.value,
                expires_at=expires_at,
                session_only=session_only,
                notes=notes,
            )
        else:
            _log(player, f"SYS: Open CONTROLS → PEOPLE to finish voice enrollment for {name}.")


def _format_list(store: PersonStore) -> str:
    people = store.active_people()
    if not people:
        return "No recognized people are enrolled yet."
    parts: list[str] = []
    for rec in people:
        mods = []
        if rec.face is not None:
            mods.append("face")
        if rec.voice is not None:
            mods.append("voice")
        mod_str = "+".join(mods) if mods else "needs enrollment"
        suffix = " (this session)" if rec.session_only else ""
        if rec.role == Role.GUEST and rec.allowed_tools is not None:
            suffix += f" [{len(rec.allowed_tools)} tools]"
        parts.append(f"{rec.name} ({rec.role.value}, {mod_str}){suffix}")
    return "Recognized people: " + "; ".join(parts) + "."


def run(parameters: dict, player=None, session_memory=None) -> str:
    """Execute an owner-authorized people management action without raising."""
    try:
        params = parameters if isinstance(parameters, dict) else {}
        action = str(params.get("action") or "").strip().lower()
        name = str(params.get("name") or "").strip()
        role_raw = str(params.get("role") or "guest").strip().lower()
        duration = str(params.get("duration") or "permanent").strip().lower()
        raw_modalities = params.get("modalities")
        modalities_omitted = raw_modalities is None or not str(raw_modalities).strip()
        modalities = str(raw_modalities or "both").strip().lower()
        raw_tools = params.get("allowed_tools")
        notes = str(params.get("notes") or "").strip()

        with _CFG_LOCK:
            store = _PERSON_STORE
            face_getter = _FACE_SVC_GETTER
            voice_getter = _VOICE_SVC_GETTER
            open_voice_cb = _OPEN_VOICE_ENROLL_CB

        if store is None:
            return "People management is not ready yet."

        if action == "list":
            return _format_list(store)

        if not name:
            return "Please specify a person's name."

        if action in ("enroll", "remove", "set_role") and _is_owner_target(name, store):
            return "The owner profile cannot be modified or removed through this command."

        if action == "remove":
            rec = store.find_by_name(name)
            if rec is None:
                return f"I could not find anyone named {name}."
            store.remove_person(rec.person_id)
            return f"Removed {rec.name} from recognized people."

        if action == "set_role":
            if role_raw not in ("guest", "trusted"):
                return "Role must be either guest or trusted."
            rec = store.find_by_name(name)
            if rec is None:
                return f"I could not find anyone named {name}."
            new_role = Role.TRUSTED if role_raw == "trusted" else Role.GUEST
            store.set_role(rec.person_id, new_role)
            return f"Updated {rec.name} to {new_role.value}."

        if action == "set_notes":
            rec = store.find_by_name(name)
            if rec is None:
                return f"I could not find anyone named {name}."
            store.set_notes(rec.person_id, notes)
            return f"Saved context notes for {rec.name}."

        if action == "set_tools":
            if _is_owner_target(name, store):
                return "The owner profile always has access to all tools."
            rec = store.find_by_name(name)
            if rec is None:
                return f"I could not find anyone named {name}."
            resolved = resolve_guest_tools(raw_tools)
            store.set_allowed_tools(rec.person_id, resolved)
            if resolved is None:
                return f"Reset {rec.name} to the default guest tools."
            if not resolved:
                return f"Cleared all guest tools for {rec.name}."
            return f"Updated {rec.name}'s allowed tools to: {', '.join(resolved)}."

        if action == "enroll":
            if role_raw not in ("guest", "trusted"):
                role_raw = "guest"
            if modalities not in ("both", "face", "voice"):
                modalities = "both"
            role = Role.TRUSTED if role_raw == "trusted" else Role.GUEST
            expires_at, session_only = _expires_for(duration)
            allowed_tools = resolve_guest_tools(raw_tools) if raw_tools is not None else None

            owner = store.get(OWNER_ID)
            owner_has_face = owner is not None and owner.face is not None
            owner_has_voice = owner is not None and owner.voice is not None
            if modalities_omitted:
                if owner_has_face and owner_has_voice:
                    modalities = "both"
                elif owner_has_face:
                    modalities = "face"
                elif owner_has_voice:
                    modalities = "voice"
                else:
                    return "Please enroll the owner's face in Plugin Settings first before adding another person."
            else:
                if modalities in ("both", "face") and not owner_has_face:
                    return "Please enroll the owner's face in Plugin Settings first before adding another person."
                if modalities in ("both", "voice") and not owner_has_voice:
                    return "Please enroll the owner's voice in CONTROLS → VOICE LOCK first before adding another person."

            existing = store.find_by_name(name)
            person = store.upsert_person(
                name,
                role,
                person_id=existing.person_id if (existing is not None and existing.person_id != OWNER_ID) else None,
                expires_at=expires_at,
                session_only=session_only,
                notes=notes,
                allowed_tools=allowed_tools,
            )

            face_svc = face_getter() if callable(face_getter) else None
            voice_svc = voice_getter() if callable(voice_getter) else None
            threading.Thread(
                target=_run_two_stage_enroll,
                kwargs={
                    "person_id": person.person_id,
                    "name": person.name,
                    "role": role,
                    "expires_at": expires_at,
                    "session_only": session_only,
                    "modalities": modalities,
                    "notes": notes,
                    "player": player,
                    "face_svc": face_svc,
                    "voice_svc": voice_svc,
                    "open_voice_cb": open_voice_cb,
                },
                daemon=True,
                name=f"people-enroll-{person.person_id}",
            ).start()
            if modalities == "voice":
                return f"Starting voice enrollment for {person.name} as a {role.value}."
            return f"Starting enrollment for {person.name} as a {role.value}. Have {person.name} look at the camera first."

        return "Unknown people_access action. Use enroll, list, remove, set_role, set_notes, or set_tools."
    except Exception as exc:
        return f"People access error: {exc}"
