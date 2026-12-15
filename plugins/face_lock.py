"""Face Lock plugin — locks JARVIS until the owner's face is seen."""

from __future__ import annotations

import os
import threading

from core import cameras, inputlock, paths
from core.security.face_engine import OpenCvFaceEngine
from core.security.face_lock_service import FaceLockService, FaceLockSettings, _parse_bool
from core.security.lock_adapter import InputLockAdapter
from core.security.ports import MonotonicClock
from core.security.profile_store import ProfileStore
from memory.config_manager import get_plugin_config, save_plugin_config

_SVC_LOCK = threading.Lock()
_SVC: FaceLockService | None = None

_UNKNOWN_ACTION_MSG = (
    "Face Lock can only lock, report status, or turn auto-lock on by voice. "
    "Other changes are in Plugin Settings."
)


def _log(message: str) -> None:
    ui = inputlock.interface(0)
    if ui is not None:
        try:
            ui.write_log(message)
            return
        except Exception:
            pass
    print(message, flush=True)


def _service() -> FaceLockService:
    global _SVC
    with _SVC_LOCK:
        if _SVC is None:
            store = ProfileStore(
                paths.config_dir() / "owner_face.json",
                "face",
                OpenCvFaceEngine.MODEL_ID,
                OpenCvFaceEngine.DIM,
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
            )
        return _SVC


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
