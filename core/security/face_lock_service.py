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
from core.security.identity import (
    ANONYMOUS_GUEST,
    IdentityContext,
    IdentityMatch,
    OWNER_DEFAULT,
)
from core.security.lock_adapter import InputLockAdapter
from core.security.person_store import OWNER_ID, OWNER_NAME, PersonStore, Role
from core.security.ports import Clock, FaceEngine, LockPort
from core.security.presence import Decision, Observation, PresenceMonitor
from core.security.profile_store import BiometricProfile, ProfileStore
from core.security.sensitivity import FACE_THRESHOLDS, Sensitivity
from core.security.vectors import best_score

_SCAN_STREAK_REQUIRED = 2
_SCAN_STREAK_WINDOW_S = 1.5
_SCAN_WINDOW_S = 12.0
_PRE_LOCK_CHECK_S = 2.5
_PRE_LOCK_MAX_READS = 3
_IDLE_POLL_S = 1.0
_PAUSE_RETURN_S = 15.0
_STEP_UP_FRESHNESS_S = 120.0
_TRIGGER_COOLDOWN_S = 8.0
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
        idle_seconds: Callable[[], float | None] | None = None,
        scan_window_s: float = _SCAN_WINDOW_S,
        pause_return_s: float = _PAUSE_RETURN_S,
        step_up_freshness_s: float = _STEP_UP_FRESHNESS_S,
        person_store: PersonStore | None = None,
        identity_ctx: IdentityContext | None = None,
    ) -> None:
        self._engine_factory = engine_factory
        self._engine: FaceEngine | None = None
        self._engine_lock = threading.Lock()
        self._store = store
        self._person_store = person_store
        self._identity_ctx = identity_ctx
        self._lock = lock
        self._enroll_lock = enroll_lock or InputLockAdapter("face_lock_enroll", fallback=False)
        self._clock = clock
        self._camera_factory = camera_factory
        self._settings = settings if settings is not None else FaceLockSettings()
        self._log = log or (lambda _msg: None)
        self._wait_for_ui = wait_for_ui
        self._sleep = sleep
        self._idle_seconds = idle_seconds
        self._scan_window_s = float(scan_window_s)
        self._pause_return_s = float(pause_return_s)
        self._step_up_freshness_s = float(step_up_freshness_s)

        self._cam_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._enroll_mutex = threading.Lock()
        self._verify_inflight = threading.Lock()
        self._enrolling = threading.Event()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._camera: Any = None
        self._camera_unavailable = False
        self._profile: BiometricProfile | None = (
            self._person_face(OWNER_ID) if self._person_store is not None else self._store.load()
        )

        self._owner_streak = 0
        self._streak_person_id: str | None = None
        self._first_owner_at: float | None = None
        self._scan_deadline: float | None = None
        self._scan_paused: bool = False
        self._next_check_at: float = 0.0
        self._peak_idle: float = 0.0
        self._last_verified_at: float | None = None
        self._last_verified_match: IdentityMatch | None = None
        self._last_trigger_at: float | None = None
        self._last_loop_error_at: float | None = None
        self._last_loop_error_msg: str | None = None

        self._monitor = PresenceMonitor(
            clock=self._clock,
            can_lock=self._can_auto_lock,
            away_timeout=self._settings.away_timeout,
        )

    def _person_face(self, person_id: str) -> BiometricProfile | None:
        if self._person_store is None:
            return None
        rec = self._person_store.get(person_id)
        return rec.face if rec is not None else None

    def _get_engine(self) -> FaceEngine:
        with self._engine_lock:
            if self._engine is None:
                self._engine = self._engine_factory()
            return self._engine

    def _get_profile(self) -> BiometricProfile | None:
        if self._person_store is not None:
            return self._person_face(OWNER_ID)
        with self._state_lock:
            if self._profile is None:
                self._profile = self._store.load()
            return self._profile

    def _face_candidates(self) -> list[tuple[str, str, Role, BiometricProfile]]:
        if self._person_store is not None:
            out: list[tuple[str, str, Role, BiometricProfile]] = []
            for rec in self._person_store.active_people():
                if rec.face is not None:
                    out.append((rec.person_id, rec.name, rec.role, rec.face))
            return out
        prof = self._get_profile()
        if prof is None:
            return []
        return [(OWNER_ID, OWNER_NAME, Role.OWNER, prof)]

    def _is_enrolled(self) -> bool:
        return bool(self._face_candidates())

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
            self._streak_person_id = None
            self._first_owner_at = None

    def _clear_identity(self) -> None:
        if self._identity_ctx is not None:
            self._identity_ctx.set_viewer(None)
            self._identity_ctx.clear_speaker()

    def _start_scan_window(self) -> None:
        with self._state_lock:
            self._scan_deadline = self._clock.now() + self._scan_window_s
            self._scan_paused = False
            self._wake_event.clear()

    def wake_scan(self) -> None:
        """Resume locked-screen face scanning for a fresh scan window."""
        if not self._lock.held_by_me():
            return
        with self._state_lock:
            self._scan_paused = False
            self._scan_deadline = self._clock.now() + self._scan_window_s
            self._wake_event.set()
        self._lock.show("Scanning for owner...", "idle")

    def _read_idle_seconds(self) -> float | None:
        if self._idle_seconds is None:
            return None
        try:
            val = self._idle_seconds()
        except Exception:
            return None
        if val is None or isinstance(val, bool):
            return None
        try:
            num = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(num) or num < 0.0:
            return None
        return num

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
            if self._person_store is None:
                self._profile = self._store.load()
            else:
                self._profile = self._person_face(OWNER_ID)
            enrolled = self._is_enrolled()
            lock_on_startup = self._settings.lock_on_startup

        if enrolled and lock_on_startup:
            if self._lock.fallback_available():
                self._reset_scan_streak()
                self._clear_identity()
                with self._state_lock:
                    self._monitor.reset()
                self._start_scan_window()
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
        self._wake_event.set()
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
                        with self._state_lock:
                            paused = self._scan_paused
                        if paused:
                            self._wake_event.wait(0.25)
                        else:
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
                elif self._idle_seconds is not None:
                    self._stop_event.wait(_IDLE_POLL_S)
                else:
                    cameras.yield_requested().wait(0.5)
            except Exception as exc:
                self._log_loop_error(exc)
                self._stop_event.wait(0.5)

    def classify_identity(self, frame: np.ndarray) -> tuple[Observation, IdentityMatch | None]:
        """Classify a BGR frame against all active face profiles, preferring owner if both match."""
        candidates = self._face_candidates()
        with self._state_lock:
            threshold = FACE_THRESHOLDS[self._settings.sensitivity]

        engine = self._get_engine()
        faces = engine.detect(frame)
        if not faces:
            return Observation.EMPTY, None
        if not candidates:
            return Observation.STRANGER, None

        owner_match: IdentityMatch | None = None
        best_non_owner: IdentityMatch | None = None
        for face in faces:
            emb = engine.embed(frame, face)
            best_for_face: IdentityMatch | None = None
            for pid, name, role, profile in candidates:
                score = best_score(emb, profile.samples, profile.centroid)
                if score >= threshold:
                    if best_for_face is None or score > best_for_face.score:
                        best_for_face = IdentityMatch(pid, name, role, float(score))
            if best_for_face is None:
                continue
            if best_for_face.role == Role.OWNER:
                if owner_match is None or best_for_face.score > owner_match.score:
                    owner_match = best_for_face
            elif best_non_owner is None or best_for_face.score > best_non_owner.score:
                best_non_owner = best_for_face

        if owner_match is not None:
            return Observation.OWNER, owner_match
        if best_non_owner is not None:
            return Observation.OWNER, best_non_owner
        return Observation.STRANGER, None

    def classify(self, frame: np.ndarray) -> Observation:
        """Classify a BGR camera frame as EMPTY, OWNER, or STRANGER."""
        obs, _match = self.classify_identity(frame)
        return obs

    def _handle_external_unlock(self) -> bool:
        """If the lock is no longer held by us (PIN unlock), disarm and exit scan."""
        if self._lock.held_by_me():
            return False
        self._release_camera()
        self._reset_scan_streak()
        if self._identity_ctx is not None:
            self._identity_ctx.set_viewer(OWNER_DEFAULT)
        with self._state_lock:
            self._scan_deadline = None
            self._scan_paused = False
            self._wake_event.clear()
            self._last_verified_at = None
            self._last_verified_match = None
            self._peak_idle = 0.0
            self._monitor.pause_until_owner()
        return True

    def _scan_step(self) -> bool:
        """Run one iteration of the locked face-scan loop; False means exit scan."""
        if self._handle_external_unlock():
            return False
        if self._enrolling.is_set() or cameras.camera_reserved():
            self._release_camera()
            return True

        now = self._clock.now()
        with self._state_lock:
            if self._scan_deadline is None:
                self._scan_deadline = now + self._scan_window_s
            paused = self._scan_paused
            deadline = self._scan_deadline

        if paused:
            if self._wake_event.is_set():
                with self._state_lock:
                    self._wake_event.clear()
                    self._scan_paused = False
                    self._scan_deadline = now + self._scan_window_s
                self._lock.show("Scanning for owner...", "idle")
            else:
                return True
        elif now >= deadline:
            self._release_camera()
            self._reset_scan_streak()
            with self._state_lock:
                self._scan_paused = True
                self._wake_event.clear()
            self._lock.frame(b"")
            self._lock.show("Camera paused — click or press any key to scan", "idle")
            return True

        frame = self._read_camera_frame()
        if self._handle_external_unlock():
            return False
        if frame is None:
            self._lock.show("Scanning for owner...", "idle")
            return True

        obs, match = self.classify_identity(frame)
        jpeg = _encode_jpeg(frame)
        if jpeg:
            self._lock.frame(jpeg)

        if self._handle_external_unlock():
            return False

        if obs is Observation.OWNER and match is not None:
            now = self._clock.now()
            with self._state_lock:
                if (
                    self._owner_streak == 0
                    or self._streak_person_id != match.person_id
                    or self._first_owner_at is None
                    or (now - self._first_owner_at) > _SCAN_STREAK_WINDOW_S
                ):
                    self._owner_streak = 1
                    self._streak_person_id = match.person_id
                    self._first_owner_at = now
                else:
                    self._owner_streak += 1
                streak = self._owner_streak

            if streak >= _SCAN_STREAK_REQUIRED:
                if self._identity_ctx is not None:
                    self._identity_ctx.set_viewer(match)
                self._lock.show(f"Welcome back, {match.name}", "ok")
                self._lock.release()
                self._release_camera()
                self._reset_scan_streak()
                with self._state_lock:
                    self._scan_deadline = None
                    self._scan_paused = False
                    self._wake_event.clear()
                    self._next_check_at = 0.0
                    self._peak_idle = 0.0
                    self._last_verified_at = now
                    self._last_verified_match = match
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

    def _pre_lock_check(self) -> tuple[Observation, IdentityMatch | None]:
        """Briefly open the camera, classify a frame, and always release immediately."""
        deadline = self._clock.now() + _PRE_LOCK_CHECK_S
        obs = Observation.UNAVAILABLE
        match: IdentityMatch | None = None
        try:
            for attempt in range(_PRE_LOCK_MAX_READS):
                if cameras.camera_reserved() or self._enrolling.is_set():
                    return Observation.RESERVED, None
                frame = self._read_camera_frame()
                if cameras.camera_reserved() or self._enrolling.is_set():
                    return Observation.RESERVED, None
                if frame is not None:
                    obs, match = self.classify_identity(frame)
                    if cameras.camera_reserved() or self._enrolling.is_set():
                        return Observation.RESERVED, None
                    return obs, match
                if attempt + 1 >= _PRE_LOCK_MAX_READS or self._clock.now() >= deadline:
                    break
                self._sleep(0.1)
            return obs, match
        finally:
            self._release_camera()

    def verify_now(
        self,
        reason: str = "check",
        *,
        lock_on_stranger: bool = True,
        lock_on_empty: bool = False,
    ) -> tuple[Observation, IdentityMatch | None]:
        """Run a brief synchronous camera check and update identity/lock state."""
        if (
            not self._is_enrolled()
            or self._enrolling.is_set()
            or self._lock.held_by_me()
            or self._lock.any_held()
            or cameras.camera_reserved()
        ):
            return Observation.RESERVED, None

        obs, match = self._pre_lock_check()
        if obs is Observation.RESERVED:
            with self._state_lock:
                self._camera_unavailable = False
                self._monitor.observe(Observation.RESERVED)
            return obs, None

        if obs is Observation.OWNER and match is not None:
            with self._state_lock:
                was_armed = self._monitor.armed
                self._camera_unavailable = False
                self._last_verified_at = self._clock.now()
                self._last_verified_match = match
                self._monitor.observe(Observation.OWNER)
            if self._identity_ctx is not None:
                self._identity_ctx.set_viewer(match)
            self._log(
                f"SYS: Face Lock — verified {match.name} ({match.role.value}) [{reason}]."
            )
            if not was_armed:
                self._log("SYS: Face Lock — auto-lock re-armed.")
            return obs, match

        if obs is Observation.UNAVAILABLE:
            with self._state_lock:
                self._camera_unavailable = True
                decision = self._monitor.observe(Observation.UNAVAILABLE)
            if decision is Decision.NOTIFY_CAMERA_PAUSED:
                self._log("SYS: Face Lock — camera unavailable, auto-lock paused.")
            return obs, None

        if obs is Observation.STRANGER:
            with self._state_lock:
                armed = self._monitor.armed
                self._camera_unavailable = False
                self._last_verified_at = None
                self._last_verified_match = None
            if self._identity_ctx is not None:
                self._identity_ctx.set_viewer(ANONYMOUS_GUEST)
            if (
                lock_on_stranger
                and armed
                and self._can_auto_lock()
                and not self._enrolling.is_set()
                and not cameras.camera_reserved()
            ):
                self._log(f"SYS: Face Lock — unrecognized person [{reason}], locking.")
                self._reset_scan_streak()
                self._clear_identity()
                with self._state_lock:
                    self._next_check_at = 0.0
                    self._peak_idle = 0.0
                    self._monitor.reset()
                self._start_scan_window()
                self._lock.hold("FACE LOCK", "Unrecognized person — locked")
            else:
                self._log(f"SYS: Face Lock — unrecognized person [{reason}].")
            return obs, None

        # Observation.EMPTY
        with self._state_lock:
            armed = self._monitor.armed
            self._camera_unavailable = False
            self._last_verified_at = None
            self._last_verified_match = None
        if (
            lock_on_empty
            and armed
            and self._can_auto_lock()
            and not self._enrolling.is_set()
            and not cameras.camera_reserved()
        ):
            self._log(f"SYS: Face Lock — no owner present [{reason}], locking.")
            self._reset_scan_streak()
            self._clear_identity()
            with self._state_lock:
                self._next_check_at = 0.0
                self._peak_idle = 0.0
                self._monitor.reset()
            self._start_scan_window()
            self._lock.hold("FACE LOCK", "Away — locked")
        return obs, None

    def trigger_verification(
        self,
        reason: str = "voice",
        *,
        lock_on_stranger: bool = True,
        lock_on_empty: bool = False,
        cooldown_s: float = _TRIGGER_COOLDOWN_S,
    ) -> bool:
        """Schedule a non-blocking, cooldown-guarded face check on a daemon thread."""
        if (
            not self._is_enrolled()
            or self._lock.held_by_me()
            or self._lock.any_held()
            or self._enrolling.is_set()
        ):
            return False
        now = self._clock.now()
        with self._state_lock:
            if (
                self._last_trigger_at is not None
                and (now - self._last_trigger_at) < cooldown_s
            ):
                return False
        if not self._verify_inflight.acquire(blocking=False):
            return False
        with self._state_lock:
            self._last_trigger_at = now

        def _worker() -> None:
            try:
                self.verify_now(
                    reason,
                    lock_on_stranger=lock_on_stranger,
                    lock_on_empty=lock_on_empty,
                )
            finally:
                self._verify_inflight.release()

        threading.Thread(
            target=_worker,
            daemon=True,
            name="face-lock-verify",
        ).start()
        return True

    def needs_step_up(self, freshness_s: float | None = None) -> bool:
        """Return True if a sensitive tool call needs a fresh face check."""
        if (
            not self._is_enrolled()
            or self._enrolling.is_set()
            or self._lock.held_by_me()
            or self._lock.any_held()
            or cameras.camera_reserved()
        ):
            return False
        window = self._step_up_freshness_s if freshness_s is None else float(freshness_s)
        with self._state_lock:
            last = self._last_verified_at
        if last is None:
            return True
        return (self._clock.now() - last) >= window

    def verify_for_sensitive_tool(
        self,
        tool_name: str,
        *,
        freshness_s: float | None = None,
    ) -> tuple[bool, IdentityMatch | None]:
        """Ensure a fresh face verification before allowing a sensitive tool call."""
        if not self._is_enrolled():
            return True, None
        if not self.needs_step_up(freshness_s):
            with self._state_lock:
                return True, self._last_verified_match
        obs, match = self.verify_now(
            f"tool:{tool_name}",
            lock_on_stranger=True,
            lock_on_empty=True,
        )
        if obs is Observation.OWNER and match is not None:
            return True, match
        if obs in (Observation.UNAVAILABLE, Observation.RESERVED):
            return True, None
        return False, ANONYMOUS_GUEST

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

        idle = self._read_idle_seconds()
        if idle is not None:
            with self._state_lock:
                armed = self._monitor.armed
                away_timeout = self._settings.away_timeout
                next_check_at = self._next_check_at
                peak_idle = self._peak_idle

            if cameras.camera_reserved():
                self._release_camera()
                with self._state_lock:
                    self._camera_unavailable = False
                    self._monitor.observe(Observation.RESERVED)
                return

            if idle < away_timeout:
                if peak_idle >= self._pause_return_s and idle < peak_idle:
                    with self._state_lock:
                        self._peak_idle = idle
                        self._next_check_at = 0.0
                    self.verify_now(
                        "activity_resumed",
                        lock_on_stranger=True,
                        lock_on_empty=False,
                    )
                    return
                with self._state_lock:
                    self._peak_idle = idle if idle < peak_idle else max(peak_idle, idle)
                    self._next_check_at = 0.0
                self._release_camera()
                return

            with self._state_lock:
                self._peak_idle = max(peak_idle, idle)

            now = self._clock.now()
            if now < next_check_at:
                self._release_camera()
                return

            obs, match = self._pre_lock_check()
            if obs is Observation.RESERVED:
                with self._state_lock:
                    self._camera_unavailable = False
                    self._monitor.observe(Observation.RESERVED)
                return

            if obs is Observation.OWNER:
                with self._state_lock:
                    was_armed = self._monitor.armed
                    self._camera_unavailable = False
                    self._next_check_at = self._clock.now() + self._settings.away_timeout
                    if match is not None:
                        self._last_verified_at = self._clock.now()
                        self._last_verified_match = match
                    self._monitor.observe(Observation.OWNER)
                if self._identity_ctx is not None and match is not None:
                    self._identity_ctx.set_viewer(match)
                    self._log(
                        f"SYS: Face Lock — verified {match.name} ({match.role.value}) [away_check]."
                    )
                else:
                    self._log("SYS: Face Lock — verified owner [away_check].")
                if not was_armed:
                    self._log("SYS: Face Lock — auto-lock re-armed.")
                return

            if obs is Observation.UNAVAILABLE:
                with self._state_lock:
                    self._camera_unavailable = True
                    self._next_check_at = self._clock.now() + self._settings.away_timeout
                    decision = self._monitor.observe(Observation.UNAVAILABLE)
                if decision is Decision.NOTIFY_CAMERA_PAUSED:
                    self._log("SYS: Face Lock — camera unavailable, auto-lock paused.")
                return

            if not armed:
                with self._state_lock:
                    self._camera_unavailable = False
                    self._next_check_at = self._clock.now() + self._settings.away_timeout
                return

            if obs is Observation.STRANGER and self._identity_ctx is not None:
                self._identity_ctx.set_viewer(ANONYMOUS_GUEST)

            if self._enrolling.is_set() or cameras.camera_reserved() or not self._can_auto_lock():
                return
            self._reset_scan_streak()
            self._clear_identity()
            with self._state_lock:
                self._camera_unavailable = False
                self._next_check_at = 0.0
                self._peak_idle = 0.0
                self._last_verified_at = None
                self._last_verified_match = None
                self._monitor.reset()
            self._start_scan_window()
            reason = (
                "Stranger detected — locked"
                if obs is Observation.STRANGER
                else "Away — locked"
            )
            self._log(f"SYS: Face Lock — {reason.lower()}.")
            self._lock.hold("FACE LOCK", reason)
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

        if frame is None:
            obs, match = Observation.UNAVAILABLE, None
        else:
            obs, match = self.classify_identity(frame)
        if cameras.camera_reserved():
            self._release_camera()
            with self._state_lock:
                self._camera_unavailable = False
                self._monitor.observe(Observation.RESERVED)
            return

        if self._enrolling.is_set():
            self._release_camera()
            return

        if self._identity_ctx is not None:
            if obs is Observation.OWNER and match is not None:
                self._identity_ctx.set_viewer(match)
            elif obs is Observation.STRANGER:
                self._identity_ctx.set_viewer(ANONYMOUS_GUEST)
            # EMPTY frames never clear/escalate active_viewer back to owner.

        with self._state_lock:
            self._camera_unavailable = obs is Observation.UNAVAILABLE
            decision = self._monitor.observe(obs)

        if decision is Decision.NOTIFY_CAMERA_PAUSED:
            self._log("SYS: Face Lock — camera unavailable, auto-lock paused.")
        elif decision is Decision.LOCK:
            if self._enrolling.is_set():
                return
            self._reset_scan_streak()
            self._clear_identity()
            self._start_scan_window()
            self._lock.hold("FACE LOCK", "Away — locked")

    def lock_now(self, reason: str = "Locked by request") -> str:
        """Engage Face Lock immediately if a profile is enrolled."""
        if not self._is_enrolled():
            return "No face is enrolled yet. Enroll your face in Plugin Settings first."
        if self._lock.held_by_me():
            return "Face Lock is already locked."
        self._reset_scan_streak()
        self._clear_identity()
        with self._state_lock:
            self._monitor.reset()
        self._start_scan_window()
        self._lock.hold("FACE LOCK", reason or "Locked")
        return "Face Lock engaged."

    def enroll(self) -> tuple[bool, str]:
        """Capture 5 single-face samples spaced 0.6s apart and save the owner profile."""
        return self.enroll_person(OWNER_ID, OWNER_NAME, Role.OWNER)

    def enroll_person(
        self,
        person_id: str,
        name: str,
        role: Role = Role.GUEST,
        *,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
    ) -> tuple[bool, str]:
        """Capture 5 single-face samples and save for owner or a non-owner person."""
        pid = str(person_id or OWNER_ID).strip()
        display_name = str(name or OWNER_NAME).strip() or OWNER_NAME
        parsed_role = Role.OWNER if pid == OWNER_ID else Role.parse(role)
        if pid != OWNER_ID:
            if parsed_role == Role.OWNER:
                return (False, "Only the primary owner can have the owner role.")
            if self._person_store is None:
                return (False, "Multi-person store is not configured.")
            owner_face = self._person_face(OWNER_ID)
            if owner_face is None:
                return (False, "Enroll the owner's face in Plugin Settings before adding another person.")

        if not self._enroll_mutex.acquire(blocking=False):
            return (False, "Enrollment is already in progress.")
        cam = None
        self._enrolling.set()
        try:
            label = f"Enrolling {display_name} — sample {{n}}/{_ENROLL_SAMPLES}"
            self._enroll_lock.hold("FACE ENROLLMENT", label.format(n=1))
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
                    last_failure = f"Multiple faces detected — only {display_name} should be in view."
                    self._enroll_lock.show(
                        f"Multiple faces in view — only {display_name} should be visible",
                        "bad",
                    )
                    self._sleep(0.1)
                    continue

                emb = engine.embed(frame, faces[0])
                samples.append(emb)
                last_sample_at = self._clock.now()
                if len(samples) < _ENROLL_SAMPLES:
                    self._enroll_lock.show(label.format(n=len(samples) + 1), "busy")

            if len(samples) == _ENROLL_SAMPLES:
                if self._person_store is not None:
                    rec = self._person_store.set_face(
                        pid,
                        samples,
                        name=display_name,
                        role=parsed_role,
                        expires_at=expires_at,
                        session_only=session_only,
                        notes=notes,
                    )
                    with self._state_lock:
                        if pid == OWNER_ID:
                            self._profile = rec.face
                        self._monitor.reset()
                else:
                    profile = self._store.save(samples)
                    with self._state_lock:
                        self._profile = profile
                        self._monitor.reset()
                self._enroll_lock.show(f"{display_name}'s face enrolled!", "ok")
                return (True, f"Face enrolled for {display_name} (5 samples saved).")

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
        """Delete the stored owner face profile and update service state."""
        if self._person_store is not None:
            removed = self._person_store.clear_modality(OWNER_ID, "face")
            self._store.clear()
        else:
            removed = self._store.clear()
        with self._state_lock:
            self._profile = None
            self._monitor.reset()
        if self._lock.held_by_me() and not self._is_enrolled():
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
            scan_paused = self._scan_paused
            last_verified_at = self._last_verified_at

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
            "scan_paused": scan_paused,
            "last_verified_at": last_verified_at,
        }
