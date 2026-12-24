"""Face Lock plugin — locks JARVIS until the owner's face is seen."""

from __future__ import annotations

import os
import threading

from core import cameras, inputlock, paths
from core.security.face_engine import OpenCvFaceEngine
from core.security.face_lock_service import FaceLockService, FaceLockSettings, _parse_bool
from core.security.identity import IdentityContext
from core.security.idle import combined_idle_seconds
from core.security.lock_adapter import InputLockAdapter
from core.security.person_store import PersonStore, Role
from core.security.ports import MonotonicClock
from core.security.profile_store import ProfileStore
from core.security.speaker_engine import MODEL_ID as VOICE_MODEL_ID
from memory.config_manager import get_plugin_config, save_plugin_config

_SVC_LOCK = threading.Lock()
_SVC: FaceLockService | None = None
_PERSON_STORE: PersonStore | None = None
_IDENTITY_CTX: IdentityContext | None = None
_PIN_PROMPT = None
_VOICE_ACTIVE_GETTER = None

_UNKNOWN_ACTION_MSG = (
    "Face Lock can only lock, report status, or turn auto-lock on by voice. "
    "Other changes are in Plugin Settings."
)


def configure(
    person_store: PersonStore | None = None,
    identity_ctx: IdentityContext | None = None,
    pin_prompt=None,
    voice_lock_active_getter=None,
) -> None:
    """Attach shared multi-person store, identity context, and optional Qt PIN prompt."""
    global _PERSON_STORE, _IDENTITY_CTX, _PIN_PROMPT, _VOICE_ACTIVE_GETTER, _SVC
    with _SVC_LOCK:
        if person_store is not None:
            _PERSON_STORE = person_store
        if identity_ctx is not None:
            _IDENTITY_CTX = identity_ctx
        if pin_prompt is not None:
            _PIN_PROMPT = pin_prompt
        if voice_lock_active_getter is not None:
            _VOICE_ACTIVE_GETTER = voice_lock_active_getter
        if _SVC is not None:
            if _PERSON_STORE is not None:
                _SVC._person_store = _PERSON_STORE
            if _IDENTITY_CTX is not None:
                _SVC._identity_ctx = _IDENTITY_CTX


def _log(message: str) -> None:
    ui = inputlock.interface(0)
    if ui is not None:
        try:
            ui.write_log(message)
            return
        except Exception:
            pass
    print(message, flush=True)


def _speech_idle_seconds() -> float | None:
    try:
        from core.routines import desktop as routines_desktop

        eng = routines_desktop.engine()
        host = getattr(eng, "host", None) if eng is not None else None
        fn = getattr(host, "idle_seconds", None) if host is not None else None
        return fn() if callable(fn) else None
    except Exception:
        return None


def _combined_idle_seconds() -> float | None:
    return combined_idle_seconds(speech_idle_fn=_speech_idle_seconds)


def _service() -> FaceLockService:
    global _SVC, _PERSON_STORE
    with _SVC_LOCK:
        if _SVC is None:
            legacy_face = paths.config_dir() / "owner_face.json"
            legacy_voice = paths.config_dir() / "owner_voice.json"
            store = ProfileStore(
                legacy_face,
                "face",
                OpenCvFaceEngine.MODEL_ID,
                OpenCvFaceEngine.DIM,
            )
            if _PERSON_STORE is None:
                _PERSON_STORE = PersonStore(
                    paths.config_dir() / "security_profiles.json",
                    legacy_face_path=legacy_face,
                    legacy_voice_path=legacy_voice,
                    face_model_id=OpenCvFaceEngine.MODEL_ID,
                    face_dim=OpenCvFaceEngine.DIM,
                    voice_model_id=VOICE_MODEL_ID,
                    voice_dim=256,
                )
            settings = FaceLockSettings.from_plugin_config(get_plugin_config("face_lock"))
            _SVC = FaceLockService(
                engine_factory=OpenCvFaceEngine,
                store=store,
                lock=InputLockAdapter("face_lock", fallback=True),
                clock=MonotonicClock(),
                camera_factory=lambda: cameras.Camera(cameras.chosen()),
                settings=settings,
                log=_log,
                enroll_lock=InputLockAdapter("face_lock_enroll", fallback=False),
                wait_for_ui=lambda: inputlock.interface(timeout=30),
                idle_seconds=_combined_idle_seconds,
                person_store=_PERSON_STORE,
                identity_ctx=_IDENTITY_CTX,
            )
            inputlock.on_wake(_SVC.wake_scan)
        return _SVC


def _needs_pin() -> bool:
    if not inputlock.has_pin():
        return False
    has_non_owner = _PERSON_STORE is not None and _PERSON_STORE.has_non_owner()
    is_non_owner_active = False
    if _IDENTITY_CTX is not None:
        vl_active = bool(_VOICE_ACTIVE_GETTER()) if callable(_VOICE_ACTIVE_GETTER) else False
        is_non_owner_active = _IDENTITY_CTX.effective_identity(vl_active).role != Role.OWNER
    return has_non_owner or is_non_owner_active


def _before_change(values: dict, kind: str) -> tuple[bool, str]:
    """Qt-thread pre-flight PIN guard for security-weakening or enrollment changes."""
    if not _needs_pin():
        return (True, "")
    cfg = values if isinstance(values, dict) else {}
    guarded = (
        kind == "action"
        or _parse_bool(cfg.get("clear_profile"), False)
        or not _parse_bool(cfg.get("lock_on_startup"), True)
        or not _parse_bool(cfg.get("auto_lock_enabled"), True)
    )
    if not guarded:
        return (True, "")
    if callable(_PIN_PROMPT):
        if _PIN_PROMPT():
            return (True, "")
        return (False, "Owner PIN required.")
    return (False, "Owner PIN required to change Face Lock settings.")


def _on_save(values: dict) -> dict | None:
    svc = _service()
    svc.apply_settings(FaceLockSettings.from_plugin_config(values))
    if isinstance(values, dict) and _parse_bool(values.get("clear_profile"), False):
        svc.clear_profile()
        save_plugin_config("face_lock", {"clear_profile": False})
        return {"clear_profile": False}
    return None


def _settings_action(values: dict) -> tuple[bool, str]:
    try:
        svc = _service()
        svc.apply_settings(FaceLockSettings.from_plugin_config(values))
        if isinstance(values, dict) and _parse_bool(values.get("clear_profile"), False):
            svc.clear_profile()
            save_plugin_config("face_lock", {"clear_profile": False})
            return (True, "Saved face deleted.")
        return svc.enroll()
    except Exception as exc:
        return (False, f"Face Lock failed: {exc}")


PLUGIN = {
    "name": "face_lock",
    "description": (
        "Locks JARVIS until the owner's face is seen. Use for 'lock yourself', "
        "'face lock status', or 'turn on auto lock'. Cannot enroll, clear, or "
        "disable face lock — those are only in Plugin Settings."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["lock", "status", "enable_auto_lock"],
                "description": "One of: lock, status, enable_auto_lock.",
            }
        },
        "required": ["action"],
    },
}

PLUGIN_SETTINGS = {
    "namespace": "face_lock",
    "title": "FACE LOCK",
    "fields": [
        {"key": "lock_on_startup", "type": "toggle", "label": "Lock on startup", "default": True},
        {
            "key": "auto_lock_enabled",
            "type": "toggle",
            "label": "Auto-lock when away",
            "default": True,
        },
        {
            "key": "away_timeout",
            "type": "choice",
            "label": "Away timeout (seconds)",
            "options": ["30", "60", "120", "300"],
            "default": "60",
        },
        {
            "key": "sensitivity",
            "type": "choice",
            "label": "Sensitivity",
            "options": ["Standard", "Balanced", "Strict"],
            "default": "Balanced",
        },
        {
            "key": "clear_profile",
            "type": "toggle",
            "label": "Delete saved face (applied on SAVE or ENROLL)",
            "default": False,
        },
    ],
    "action": {"label": "ENROLL / RE-ENROLL FACE", "run": _settings_action},
    "on_save": _on_save,
    "before_change": _before_change,
}


def _format_status(st: dict) -> str:
    if not st.get("enrolled"):
        return "Face Lock is not enrolled yet. Set it up in Plugin Settings."
    lock_state = "locked" if st.get("locked") else "unlocked"
    if not st.get("auto_lock"):
        auto_state = "off"
    elif not st.get("armed"):
        auto_state = "paused until you are seen"
    else:
        auto_state = "on"
    cam_state = st.get("camera", "idle")
    return f"Face Lock is {lock_state}, auto-lock is {auto_state}, camera is {cam_state}."


def run(parameters: dict, player=None, session_memory=None) -> str:
    """Execute a safe voice/LLM Face Lock action and return a short spoken string."""
    try:
        action = str((parameters or {}).get("action") or "").strip().lower()
        if action == "lock":
            result = _service().lock_now("Locked by request")
        elif action == "status":
            result = _format_status(_service().status())
        elif action == "enable_auto_lock":
            save_plugin_config("face_lock", {"auto_lock_enabled": True})
            _service().set_auto_lock(True)
            result = "Auto-lock is now enabled."
        else:
            result = _UNKNOWN_ACTION_MSG
    except Exception as exc:
        result = f"Face Lock error: {exc}"

    if player is not None:
        try:
            player.write_log(f"JARVIS: {result}")
        except Exception:
            pass
    return result


if os.environ.get("JARVIS_NO_AUTOSTART") != "1":
    try:
        threading.Thread(target=_service().start, daemon=True, name="face-lock").start()
    except Exception as _exc:
        print(f"[FaceLock] autostart failed: {_exc}", flush=True)
