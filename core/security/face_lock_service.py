"""Face Lock service facade coordinating engine, profile store, camera, and lock screen."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np

from core import cameras
from core.security.lock_adapter import InputLockAdapter
from core.security.ports import Clock, FaceEngine, LockPort
from core.security.presence import Decision, Observation, PresenceMonitor
from core.security.profile_store import BiometricProfile, ProfileStore
from core.security.sensitivity import FACE_THRESHOLDS, Sensitivity
from core.security.vectors import best_score

_SCAN_STREAK_REQUIRED = 2
_SCAN_STREAK_WINDOW_S = 1.5
_ENROLL_SAMPLES = 5
_ENROLL_INTERVAL_S = 0.6
_ENROLL_TIMEOUT_S = 30.0
_ERROR_LOG_INTERVAL_S = 60.0
_PREVIEW_MAX_WIDTH = 480
_PREVIEW_JPEG_QUALITY = 70

_ENROLL_PROMPTS: tuple[str, ...] = (
    "Look at the camera — sample 1/5",
    "Turn slightly left — sample 2/5",
    "Turn slightly right — sample 3/5",
    "Look slightly up — sample 4/5",
    "Look straight ahead — sample 5/5",
)


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    return default


def _parse_timeout(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or num <= 0:
        return default
    return num


def _encode_jpeg(frame: np.ndarray) -> bytes:
    """Encode a BGR frame as a resized preview JPEG without importing cv2 at module load."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return b""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if h <= 0 or w <= 0:
        return b""
    try:
        import cv2

        target = frame
        if w > _PREVIEW_MAX_WIDTH:
            new_h = max(1, int(round(h * (_PREVIEW_MAX_WIDTH / w))))
            target = cv2.resize(frame, (_PREVIEW_MAX_WIDTH, new_h))
        ok, buf = cv2.imencode(
            ".jpg",
            target,
            [cv2.IMWRITE_JPEG_QUALITY, _PREVIEW_JPEG_QUALITY],
        )
        return buf.tobytes() if ok else b""
    except Exception:
        return b""


@dataclass
class FaceLockSettings:
    """User-configurable settings for Face Lock."""

    lock_on_startup: bool = True
    auto_lock_enabled: bool = True
    away_timeout: float = 60.0
    sensitivity: Sensitivity = Sensitivity.BALANCED

    @classmethod
    def from_plugin_config(cls, d: dict | None) -> FaceLockSettings:
        """Build settings from persisted plugin config dict, tolerating strings and missing keys."""
        cfg = d if isinstance(d, dict) else {}
        sens_raw = cfg.get("sensitivity")
        sens = sens_raw if isinstance(sens_raw, Sensitivity) else Sensitivity.parse(sens_raw)
        return cls(
            lock_on_startup=_parse_bool(cfg.get("lock_on_startup"), True),
            auto_lock_enabled=_parse_bool(cfg.get("auto_lock_enabled"), True),
            away_timeout=_parse_timeout(cfg.get("away_timeout"), 60.0),
            sensitivity=sens,
        )


class FaceLockService:
    """Thread-safe facade managing startup lock, scan-to-unlock, auto-lock, and enrollment."""

    def __init__(
        self,
        engine_factory: Callable[[], FaceEngine],
        store: ProfileStore,
        lock: LockPort,
        clock: Clock,
        camera_factory: Callable[[], Any],
        settings: FaceLockSettings | None = None,
        log: Callable[[str], None] | None = None,
        enroll_lock: LockPort | None = None,
        wait_for_ui: Callable[[], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._engine_factory = engine_factory
        self._engine: FaceEngine | None = None
        self._engine_lock = threading.Lock()
        self._store = store
        self._lock = lock
        self._enroll_lock = enroll_lock or InputLockAdapter("face_lock_enroll", fallback=False)
        self._clock = clock
        self._camera_factory = camera_factory
        self._settings = settings if settings is not None else FaceLockSettings()
        self._log = log or (lambda _msg: None)
        self._wait_for_ui = wait_for_ui
        self._sleep = sleep

        self._cam_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._enroll_mutex = threading.Lock()
        self._enrolling = threading.Event()
        self._stop_event = threading.Event()

        self._camera: Any = None
        self._camera_unavailable = False
        self._profile: BiometricProfile | None = self._store.load()

        self._owner_streak = 0
        self._first_owner_at: float | None = None
        self._last_loop_error_at: float | None = None
        self._last_loop_error_msg: str | None = None

        self._monitor = PresenceMonitor(
            clock=self._clock,
            can_lock=self._can_auto_lock,
            away_timeout=self._settings.away_timeout,
        )

    def _get_engine(self) -> FaceEngine:
        with self._engine_lock:
            if self._engine is None:
                self._engine = self._engine_factory()
            return self._engine

    def _get_profile(self) -> BiometricProfile | None:
        with self._state_lock:
            if self._profile is None:
                self._profile = self._store.load()
            return self._profile

    def _is_enrolled(self) -> bool:
        return self._get_profile() is not None

    def _auto_lock_enabled(self) -> bool:
        with self._state_lock:
            return self._settings.auto_lock_enabled

    def _can_auto_lock(self) -> bool:
        return (
            self._is_enrolled()
            and self._auto_lock_enabled()
            and self._lock.fallback_available()
            and not self._lock.any_held()
        )

    def _reset_scan_streak(self) -> None:
        with self._state_lock:
            self._owner_streak = 0
            self._first_owner_at = None

    def _release_camera(self) -> None:
        with self._cam_lock:
            cam = self._camera
            self._camera = None
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass

    def _read_camera_frame(self) -> np.ndarray | None:
        with self._cam_lock:
            if self._camera is None:
                self._camera = self._camera_factory()
            cam = self._camera
            if cam is None:
                return None
            return cam.read()

    def start(self, *, run_loop: bool = True) -> None:
        """Apply startup lock policy if eligible, then optionally run the monitor loop."""
        with self._state_lock:
            self._profile = self._store.load()
            enrolled = self._profile is not None
            lock_on_startup = self._settings.lock_on_startup

        if enrolled and lock_on_startup:
            if self._lock.fallback_available():
                self._reset_scan_streak()
                with self._state_lock:
                    self._monitor.reset()
                self._lock.hold("FACE LOCK", "Scanning for owner...")
            else:
                if self._wait_for_ui is not None:
                    try:
                        self._wait_for_ui()
                    except Exception:
                        pass
                self._log(
                    "SYS: Face Lock did not lock at startup — set an UNLOCK PIN in Setup first."
                )

        if run_loop:
            self._run_loop()

    def stop(self) -> None:
        """Signal any running loop to stop and release camera resources."""
        self._stop_event.set()
        self._release_camera()

    def _log_loop_error(self, exc: Exception) -> None:
        now = self._clock.now()
        msg = f"SYS: Face Lock error: {exc}"
        with self._state_lock:
            if (
                self._last_loop_error_at is None
                or self._last_loop_error_msg != msg
                or (now - self._last_loop_error_at) >= _ERROR_LOG_INTERVAL_S
            ):
                self._last_loop_error_at = now
                self._last_loop_error_msg = msg
            else:
                return
        self._log(msg)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._enrolling.is_set():
                    self._stop_event.wait(0.2)
                    continue
                if self._lock.held_by_me():
                    if self._scan_step():
                        self._stop_event.wait(0.1)
                    continue
                self._watch_step()
                if (
                    cameras.camera_reserved()
                    or not self._is_enrolled()
                    or not self._auto_lock_enabled()
                    or not self._lock.fallback_available()
                ):
                    if cameras.camera_reserved():
                        self._release_camera()
                    self._stop_event.wait(0.3)
                else:
                    cameras.yield_requested().wait(0.5)
            except Exception as exc:
                self._log_loop_error(exc)
                self._stop_event.wait(0.5)

    def classify(self, frame: np.ndarray) -> Observation:
        """Classify a BGR camera frame as EMPTY, OWNER, or STRANGER."""
        with self._state_lock:
            if self._profile is None:
                self._profile = self._store.load()
            profile = self._profile
            threshold = FACE_THRESHOLDS[self._settings.sensitivity]

        engine = self._get_engine()
        faces = engine.detect(frame)
        if not faces:
            return Observation.EMPTY
        if profile is None:
            return Observation.STRANGER

        for face in faces:
            emb = engine.embed(frame, face)
            if best_score(emb, profile.samples, profile.centroid) >= threshold:
                return Observation.OWNER
        return Observation.STRANGER

    def _handle_external_unlock(self) -> bool:
        """If the lock is no longer held by us (PIN unlock), disarm and exit scan."""
        if self._lock.held_by_me():
            return False
        self._release_camera()
        self._reset_scan_streak()
        with self._state_lock:
            self._monitor.pause_until_owner()
        return True

    def _scan_step(self) -> bool:
        """Run one iteration of the locked face-scan loop; False means exit scan."""
        if self._handle_external_unlock():
            return False
        if self._enrolling.is_set() or cameras.camera_reserved():
            self._release_camera()
            return True

        frame = self._read_camera_frame()
        if self._handle_external_unlock():
            return False
        if frame is None:
            self._lock.show("Scanning for owner...", "idle")
            return True

        obs = self.classify(frame)
        jpeg = _encode_jpeg(frame)
        if jpeg:
            self._lock.frame(jpeg)

        if self._handle_external_unlock():
            return False

        if obs is Observation.OWNER:
            now = self._clock.now()
            with self._state_lock:
                if (
                    self._owner_streak == 0
                    or self._first_owner_at is None
                    or (now - self._first_owner_at) > _SCAN_STREAK_WINDOW_S
                ):
                    self._owner_streak = 1
                    self._first_owner_at = now
                else:
                    self._owner_streak += 1
                streak = self._owner_streak

            if streak >= _SCAN_STREAK_REQUIRED:
                self._lock.show("Welcome back", "ok")
                self._lock.release()
                self._release_camera()
                self._reset_scan_streak()
                with self._state_lock:
                    self._monitor.reset()
                return False

            self._lock.show("Scanning for owner...", "busy")
            return True

        self._reset_scan_streak()
        if obs is Observation.STRANGER:
            self._lock.show("Face not recognized", "bad")
        else:
            self._lock.show("Scanning for owner...", "idle")
        return True

    def _watch_step(self) -> None:
        """Run one iteration of the unlocked auto-lock presence monitor."""
        if (
            self._lock.held_by_me()
            or self._lock.any_held()
            or self._enrolling.is_set()
            or not self._is_enrolled()
            or not self._auto_lock_enabled()
            or not self._lock.fallback_available()
        ):
            self._release_camera()
            return

        if cameras.camera_reserved():
            self._release_camera()
            with self._state_lock:
                self._camera_unavailable = False
                self._monitor.observe(Observation.RESERVED)
            return

        frame = self._read_camera_frame()
        if cameras.camera_reserved():
            self._release_camera()
            with self._state_lock:
                self._camera_unavailable = False
                self._monitor.observe(Observation.RESERVED)
            return

        obs = Observation.UNAVAILABLE if frame is None else self.classify(frame)
        if cameras.camera_reserved():
            self._release_camera()
            with self._state_lock:
                self._camera_unavailable = False
                self._monitor.observe(Observation.RESERVED)
            return

        if self._enrolling.is_set():
            self._release_camera()
            return

        with self._state_lock:
            self._camera_unavailable = obs is Observation.UNAVAILABLE
            decision = self._monitor.observe(obs)

        if decision is Decision.NOTIFY_CAMERA_PAUSED:
            self._log("SYS: Face Lock — camera unavailable, auto-lock paused.")
        elif decision is Decision.LOCK:
            if self._enrolling.is_set():
                return
            self._reset_scan_streak()
            self._lock.hold("FACE LOCK", "Away — locked")

    def lock_now(self, reason: str = "Locked by request") -> str:
        """Engage Face Lock immediately if a profile is enrolled."""
        if not self._is_enrolled():
            return "No face is enrolled yet. Enroll your face in Plugin Settings first."
        if self._lock.held_by_me():
            return "Face Lock is already locked."
        self._reset_scan_streak()
        with self._state_lock:
            self._monitor.reset()
        self._lock.hold("FACE LOCK", reason or "Locked")
        return "Face Lock engaged."

    def enroll(self) -> tuple[bool, str]:
        """Capture 5 single-face samples spaced 0.6s apart and save the owner profile."""
        if not self._enroll_mutex.acquire(blocking=False):
            return (False, "Enrollment is already in progress.")
        cam = None
        self._enrolling.set()
        try:
            self._enroll_lock.hold("FACE ENROLLMENT", _ENROLL_PROMPTS[0])
            self._release_camera()

            try:
                engine = self._get_engine()
                cam = self._camera_factory()
            except Exception as exc:
                msg = f"Face enrollment failed: {exc}"
                self._enroll_lock.show(msg, "bad")
                return (False, msg)

            if cam is None:
                msg = "No camera available for enrollment."
                self._enroll_lock.show(msg, "bad")
                return (False, msg)

            samples: list[np.ndarray] = []
            last_sample_at: float | None = None
            deadline = self._clock.now() + _ENROLL_TIMEOUT_S
            last_failure = "Timed out waiting for a clear face."

            while len(samples) < _ENROLL_SAMPLES and not self._stop_event.is_set():
                now = self._clock.now()
                if now >= deadline:
                    break

                frame = cam.read()
                if frame is None:
                    last_failure = "Camera unavailable during enrollment."
                    self._enroll_lock.show("Waiting for camera...", "busy")
                    self._sleep(0.1)
                    continue

                jpeg = _encode_jpeg(frame)
                if jpeg:
                    self._enroll_lock.frame(jpeg)

                if last_sample_at is not None and (now - last_sample_at) < _ENROLL_INTERVAL_S:
                    self._sleep(min(0.1, _ENROLL_INTERVAL_S - (now - last_sample_at)))
                    continue

                faces = engine.detect(frame)
                if len(faces) == 0:
                    last_failure = "Timed out — no face detected."
                    self._enroll_lock.show(
                        f"No face detected — sample {len(samples) + 1}/{_ENROLL_SAMPLES}",
                        "bad",
                    )
                    self._sleep(0.1)
                    continue

                if len(faces) > 1:
                    last_failure = "Multiple faces detected — only you should be in view."
                    self._enroll_lock.show(
                        "Multiple faces in view — only you should be visible",
                        "bad",
                    )
                    self._sleep(0.1)
                    continue

                emb = engine.embed(frame, faces[0])
                samples.append(emb)
                last_sample_at = self._clock.now()
                if len(samples) < _ENROLL_SAMPLES:
                    self._enroll_lock.show(_ENROLL_PROMPTS[len(samples)], "busy")

            if len(samples) == _ENROLL_SAMPLES:
                profile = self._store.save(samples)
                with self._state_lock:
                    self._profile = profile
                    self._monitor.reset()
                self._enroll_lock.show("Face enrolled!", "ok")
                return (True, "Face enrolled (5 samples saved).")

            self._enroll_lock.show(last_failure, "bad")
            return (False, last_failure)
        finally:
            if cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass
            self._release_camera()
            self._enrolling.clear()
            self._enroll_lock.release()
            self._enroll_mutex.release()

    def clear_profile(self) -> bool:
        """Delete the stored face profile and update service state."""
        removed = self._store.clear()
        with self._state_lock:
            self._profile = None
            self._monitor.reset()
        if self._lock.held_by_me():
            self._lock.release()
            self._release_camera()
        return removed

    def set_auto_lock(self, enabled: bool) -> None:
        """Enable or disable auto-lock monitoring."""
        with self._state_lock:
            self._settings.auto_lock_enabled = bool(enabled)
            if enabled:
                self._monitor.reset()

    def apply_settings(self, s: FaceLockSettings) -> None:
        """Apply updated settings live."""
        with self._state_lock:
            was_auto = self._settings.auto_lock_enabled
            self._settings = s
            self._monitor.set_away_timeout(s.away_timeout)
            if not was_auto and s.auto_lock_enabled:
                self._monitor.reset()

    def status(self) -> dict:
        """Return a snapshot of Face Lock status fields."""
        with self._state_lock:
            enrolled = self._is_enrolled()
            auto_lock = self._settings.auto_lock_enabled
            armed = self._monitor.armed
            cam_unavailable = self._camera_unavailable

        with self._cam_lock:
            cam_active = self._camera is not None

        if cameras.camera_reserved():
            camera_state = "reserved"
        elif cam_unavailable:
            camera_state = "unavailable"
        elif cam_active or self._enrolling.is_set():
            camera_state = "active"
        else:
            camera_state = "idle"

        return {
            "enrolled": enrolled,
            "locked": self._lock.held_by_me(),
            "auto_lock": auto_lock,
            "armed": armed,
            "camera": camera_state,
        }
