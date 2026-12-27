"""Speaker verification worker service for Voice Lock."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from typing import Any, Callable

import numpy as np

from core.security import speaker_engine
from core.security.audio_prep import measure_clip_quality, preprocess_pcm, trim_boundaries
from core.security.identity import IdentityContext, IdentityMatch
from core.security.person_store import OWNER_ID, OWNER_NAME, PersonStore, Role
from core.security.ports import Clock, MonotonicClock, SpeakerEmbedder
from core.security.profile_store import BiometricProfile, ProfileStore
from core.security.sensitivity import Sensitivity, VOICE_POLICIES
from core.security.speaker_lease import SpeakerLease
from core.security.vad import SileroVad, create_vad
from core.security.vectors import cosine
from core.security.voice_enrollment import ENROLL_PROMPTS, EnrollmentSession
from core.security.voice_gate import (
    Forward,
    GateConfig,
    GateState,
    Rejected,
    Verify,
    VerifyOutcome,
    VoiceGate,
)
from memory import config_manager

__all__ = [
    "ENROLL_PROMPTS",
    "EnrollmentSession",
    "VerificationTelemetry",
    "VoiceLockService",
]

_AUDIO_QUEUE_MAX = 200
_REJECT_LOG_INTERVAL_S = 5.0
_REJECT_VERIFY_COOLDOWN_S = 8.0
_MISSING_LOG_INTERVAL_S = 60.0
_AUDIO_GAP_RESET_S = 1.2
_MAX_EMIT_BYTES = 16384

_ITEM_AUDIO = "audio"
_ITEM_WAKE = "wake"
_ITEM_PTT_RELEASE = "ptt_release"
_ITEM_RESET = "reset"


@dataclass(frozen=True)
class VerificationTelemetry:
    """Structured diagnostic snapshot emitted when voice_lock_debug is enabled."""

    dur_raw_s: float
    dur_trim_s: float
    speech_s: float
    ckpt: int
    final: bool
    snr_db: float
    score: float
    second_best: float | None
    best_sample: int
    thr: float
    lease: bool
    vad: str
    decision: str


def _score_profile(
    emb: np.ndarray,
    profile: BiometricProfile,
) -> tuple[float, int]:
    """Return (max_cosine, best_sample_idx) where -1 means centroid won."""
    best = cosine(emb, profile.centroid) if profile.centroid is not None else -1.0
    best_idx = -1
    for idx, sample in enumerate(profile.samples):
        sim = cosine(emb, sample)
        if sim > best:
            best = sim
            best_idx = idx
    return float(best if best > -1.0 else 0.0), best_idx


class VoiceLockService:
    """Thread-safe speaker verification service gating microphone audio."""

    def __init__(
        self,
        embedder_factory: Callable[[], SpeakerEmbedder],
        store_factory: Callable[[int], ProfileStore],
        log: Callable[[str], None] | None = None,
        clock: Clock | None = None,
        sample_rate: int = 16000,
        mic_stream_factory: Callable[[int, Callable[[np.ndarray], None]], Any] | None = None,
        person_store: PersonStore | None = None,
        identity_ctx: IdentityContext | None = None,
        on_speaker_change: Callable[[IdentityMatch], None] | None = None,
        on_voice_rejected: Callable[[float, float], None] | None = None,
    ) -> None:
        self._embedder_factory = embedder_factory
        self._store_factory = store_factory
        self._person_store = person_store
        self._identity_ctx = identity_ctx
        self._on_speaker_change = on_speaker_change
        self._on_voice_rejected = on_voice_rejected
        self._log = log or (lambda _msg: None)
        self._clock = clock or MonotonicClock()
        self._sample_rate = int(sample_rate)
        self._mic_stream_factory = mic_stream_factory

        self._embedder_lock = threading.Lock()
        self._embedder: SpeakerEmbedder | None = None
        self._store: ProfileStore | None = None

        self._state_lock = threading.RLock()
        self._active: bool = bool(config_manager.get_voice_lock_enabled())
        self._sensitivity: Sensitivity = Sensitivity.parse(
            config_manager.get_voice_lock_sensitivity()
        )
        self._profile: BiometricProfile | None = None
        self._session: EnrollmentSession | None = None
        self._last_speaker_id: str | None = None

        vad = create_vad(self._sample_rate)
        self._vad_kind = "silero" if isinstance(vad, SileroVad) else "energy"
        self._gate = VoiceGate(vad=vad, config=GateConfig(sample_rate=self._sample_rate))
        self._lease = SpeakerLease()

        self._last_emit: Callable[[bytes], None] | None = None
        self._last_audio_at: float | None = None
        self._last_reject_log_at: float | None = None
        self._last_reject_verify_at: float | None = None
        self._last_missing_log_at: float | None = None
        self._last_reject_info: tuple[float, float] | None = None
        self._last_reject_speech_s: float = 0.0

        self._queue: queue.Queue = queue.Queue(maxsize=_AUDIO_QUEUE_MAX)
        self._worker_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._stopped = False

    def _get_embedder(self) -> SpeakerEmbedder:
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            return self._embedder

    def _get_store(self) -> ProfileStore:
        embedder = self._get_embedder()
        with self._embedder_lock:
            if self._store is None:
                dim = int(getattr(embedder, "dim", speaker_engine.SherpaSpeakerEmbedder.DIM))
                self._store = self._store_factory(dim)
            return self._store

    def _person_voice(self, person_id: str) -> BiometricProfile | None:
        if self._person_store is None:
            return None
        rec = self._person_store.get(person_id)
        return rec.voice if rec is not None else None

    def _get_profile(self) -> BiometricProfile | None:
        if self._person_store is not None:
            return self._person_voice(OWNER_ID)
        with self._state_lock:
            if self._profile is None:
                self._profile = self._get_store().load()
            return self._profile

    def _voice_candidates(self) -> list[tuple[str, str, Role, BiometricProfile]]:
        if self._person_store is not None:
            return [
                (rec.person_id, rec.name, rec.role, rec.voice)
                for rec in self._person_store.active_people()
                if rec.voice is not None
            ]
        prof = self._get_profile()
        if prof is None:
            return []
        return [(OWNER_ID, OWNER_NAME, Role.OWNER, prof)]

    def _is_enrolled(self) -> bool:
        return bool(self._voice_candidates())

    @property
    def active(self) -> bool:
        """Whether the Voice Lock config flag is currently enabled."""
        with self._state_lock:
            return self._active

    @property
    def enrolling(self) -> bool:
        """Whether an enrollment session is currently active."""
        with self._state_lock:
            return self._session is not None

    @property
    def enabled(self) -> bool:
        """True iff active AND embedder ready AND a valid voice profile is enrolled."""
        if not self.active:
            return False
        return bool(self._get_embedder().ready() and self._is_enrolled())

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._stopped:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    daemon=True,
                    name="VoiceLockWorker",
                )
                self._worker.start()

    def _enqueue_control(self, kind: str, payload: Any = None, callback: Any = None) -> bool:
        self._ensure_worker()
        with self._worker_lock:
            if self._stopped:
                return False
        item = (kind, payload, callback)
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def reset_gate(self, *, keep_lease: bool = False) -> None:
        """Reset gate/VAD state; revoke conversational lease unless `keep_lease=True`."""
        self._reset_gate(keep_lease=keep_lease)

    def _clear_speaker(self) -> None:
        with self._state_lock:
            self._last_speaker_id = None
        if self._identity_ctx is not None:
            self._identity_ctx.clear_speaker()

    def _set_speaker(self, match: IdentityMatch) -> None:
        changed = False
        with self._state_lock:
            if self._last_speaker_id is not None and self._last_speaker_id != match.person_id:
                self._lease.revoke()
                changed = True
            elif self._last_speaker_id is None:
                changed = True
            self._last_speaker_id = match.person_id
        if self._identity_ctx is not None:
            self._identity_ctx.set_speaker(match)
        if changed and callable(self._on_speaker_change):
            try:
                self._on_speaker_change(match)
            except Exception:
                pass

    def _reset_gate(self, *, keep_lease: bool = False) -> None:
        if not keep_lease:
            self._lease.revoke()
            self._clear_speaker()
        with self._worker_lock:
            worker_alive = self._worker is not None and self._worker.is_alive()
        if worker_alive:
            self._enqueue_control(_ITEM_RESET, payload=keep_lease)
        else:
            self._gate.reset()
            self._last_audio_at = None

    def feed(self, block: np.ndarray, emit: Callable[[bytes], None]) -> None:
        """Accept a live microphone block, copy it, and route to enrollment or gate queue."""
        with self._worker_lock:
            if self._stopped:
                return
        arr = np.asarray(block, dtype=np.int16)
        if arr.ndim > 1:
            arr = arr[:, 0]
        copied = arr.copy()
        if copied.size == 0:
            return

        with self._state_lock:
            session = self._session
        if session is not None:
            session._push_block(copied)
            return

        self._ensure_worker()
        try:
            self._queue.put_nowait((_ITEM_AUDIO, copied, emit))
        except queue.Full:
            pass

    def open_after_wake(self) -> None:
        """Open the gate immediately after owner-verified wake word detection."""
        self._enqueue_control(_ITEM_WAKE)

    def ptt_released(self, on_done: Callable[[bool], None] | None = None) -> None:
        """Flush buffered speech for verification when push-to-talk is released."""
        if not self._enqueue_control(_ITEM_PTT_RELEASE, callback=on_done):
            if callable(on_done):
                try:
                    on_done(False)
                except Exception:
                    pass

    def _score_candidates(
        self, pcm: np.ndarray
    ) -> tuple[IdentityMatch | None, float, float | None, int]:
        """Score a PCM clip against all active profiles, returning top match and margin."""
        embedder = self._get_embedder()
        candidates = self._voice_candidates()
        if not embedder.ready() or not candidates or pcm is None:
            return None, 0.0, None, -1
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return None, 0.0, None, -1

        emb = embedder.embed(arr, self._sample_rate)
        if emb is None:
            return None, 0.0, None, -1

        scored: list[tuple[float, IdentityMatch, int]] = []
        for pid, name, role, profile in candidates:
            score, sample_idx = _score_profile(emb, profile)
            scored.append((score, IdentityMatch(pid, name, role, score), sample_idx))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_val, best_match, best_idx = scored[0]
        second_best: float | None = None
        for score, match, _idx in scored[1:]:
            if match.person_id != best_match.person_id:
                second_best = float(score)
                break
        if best_val < -0.5:
            best_val = 0.0
        return best_match, float(best_val), second_best, best_idx

    def _evaluate_verify(
        self, ev: Verify
    ) -> tuple[VerifyOutcome, IdentityMatch | None, float, float, float | None, int]:
        """Apply progressive verification policy and role-safe speaker lease rules."""
        with self._state_lock:
            policy = VOICE_POLICIES[self._sensitivity]
        now = self._clock.now()
        viewer = self._identity_ctx.viewer() if self._identity_ctx is not None else None
        best_match, score, second_best, best_idx = self._score_candidates(ev.pcm)

        if best_match is not None and score >= policy.accept:
            self._set_speaker(best_match)
            if not self._lease.grant(best_match, now=now, second_best_score=second_best):
                self._lease.revoke()
            with self._state_lock:
                self._last_reject_info = None
                self._last_reject_speech_s = 0.0
            return VerifyOutcome.ACCEPT, best_match, score, policy.accept, second_best, best_idx

        if (
            ev.final
            and best_match is not None
            and self._lease.allows_short_match(
                best_match,
                speech_s=ev.speech_s,
                threshold=policy.lease_short,
                now=now,
                viewer=viewer,
            )
        ):
            self._set_speaker(best_match)
            with self._state_lock:
                self._last_reject_info = None
                self._last_reject_speech_s = 0.0
            return (
                VerifyOutcome.ACCEPT,
                best_match,
                score,
                policy.lease_short,
                second_best,
                best_idx,
            )

        if not ev.final and score >= policy.hard_reject:
            return VerifyOutcome.DEFER, None, score, policy.accept, second_best, best_idx

        self._lease.revoke()
        thr_used = policy.hard_reject if (not ev.final and score < policy.hard_reject) else policy.accept
        with self._state_lock:
            self._last_reject_info = (score, thr_used)
            self._last_reject_speech_s = float(ev.speech_s)
        return VerifyOutcome.REJECT, None, score, thr_used, second_best, best_idx

    def _log_telemetry(
        self,
        ev: Verify,
        score: float,
        second_best: float | None,
        best_sample: int,
        thr: float,
        lease_active: bool,
        decision: VerifyOutcome,
    ) -> None:
        arr = np.asarray(ev.pcm, dtype=np.int16).reshape(-1)
        dur_raw_s = float(arr.size / self._sample_rate) if self._sample_rate > 0 else 0.0
        trimmed = trim_boundaries(
            preprocess_pcm(arr, self._sample_rate), self._sample_rate
        )
        dur_trim_s = float(trimmed.size / self._sample_rate) if self._sample_rate > 0 else 0.0
        snr_db = measure_clip_quality(arr, self._sample_rate).snr_db
        tel = VerificationTelemetry(
            dur_raw_s=dur_raw_s,
            dur_trim_s=dur_trim_s,
            speech_s=float(ev.speech_s),
            ckpt=int(ev.checkpoint_idx),
            final=bool(ev.final),
            snr_db=float(snr_db),
            score=float(score),
            second_best=second_best,
            best_sample=int(best_sample),
            thr=float(thr),
            lease=bool(lease_active),
            vad=self._vad_kind,
            decision=decision.value,
        )
        second_str = "none" if tel.second_best is None else f"{tel.second_best:.2f}"
        self._log(
            f"SYS: Voice telemetry dur_raw={tel.dur_raw_s:.2f}s "
            f"dur_trim={tel.dur_trim_s:.2f}s speech={tel.speech_s:.2f}s "
            f"ckpt={tel.ckpt} final={tel.final} snr={tel.snr_db:.1f}dB "
            f"score={tel.score:.2f} second={second_str} sample={tel.best_sample} "
            f"thr={tel.thr:.2f} lease={tel.lease} vad={tel.vad} decision={tel.decision}"
        )

    def identify_clip(self, pcm: np.ndarray) -> IdentityMatch | None:
        """Synchronously identify an int16 PCM clip against all active voice profiles."""
        with self._state_lock:
            threshold = VOICE_POLICIES[self._sensitivity].accept
        match, score, _second, _idx = self._score_candidates(pcm)
        return match if match is not None and score >= threshold else None

    def verify_clip(self, pcm: np.ndarray) -> bool:
        """Synchronously verify an int16 PCM clip against the accept threshold."""
        with self._state_lock:
            threshold = VOICE_POLICIES[self._sensitivity].accept
        match, score, second_best, _idx = self._score_candidates(pcm)
        if match is None or score < threshold:
            self._lease.revoke()
            with self._state_lock:
                self._last_reject_info = (score, threshold)
            return False
        self._set_speaker(match)
        if not self._lease.grant(match, now=self._clock.now(), second_best_score=second_best):
            self._lease.revoke()
        with self._state_lock:
            self._last_reject_info = None
        return True

    def verify_wake_clip(self, pcm: np.ndarray) -> bool:
        """Score a wake-word clip against `policy.wake`; grant lease only on full accept."""
        with self._state_lock:
            policy = VOICE_POLICIES[self._sensitivity]
        match, score, second_best, _idx = self._score_candidates(pcm)
        if match is None or score < policy.wake:
            with self._state_lock:
                self._last_reject_info = (score, policy.wake)
            return False
        self._set_speaker(match)
        if score >= policy.accept:
            if not self._lease.grant(match, now=self._clock.now(), second_best_score=second_best):
                self._lease.revoke()
        with self._state_lock:
            self._last_reject_info = None
        return True

    def warmup(self) -> None:
        """Pre-load the speaker embedding extractor off-thread when Voice Lock is enabled."""
        if not self.enabled:
            return

        def _load() -> None:
            try:
                loader = getattr(self._get_embedder(), "_load_extractor", None)
                if callable(loader):
                    loader()
            except Exception:
                pass

        threading.Thread(target=_load, daemon=True, name="VoiceLockWarmup").start()

    def begin_enrollment(
        self,
        *,
        person_id: str = OWNER_ID,
        name: str = OWNER_NAME,
        role: Role = Role.OWNER,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
    ) -> EnrollmentSession:
        """Start a new 5-phrase bilingual enrollment session, cancelling any prior one."""
        pid = str(person_id or OWNER_ID).strip() or OWNER_ID
        display_name = str(name or OWNER_NAME).strip() or OWNER_NAME
        parsed_role = Role.OWNER if pid == OWNER_ID else Role.parse(role)
        if pid != OWNER_ID:
            if parsed_role == Role.OWNER:
                raise ValueError("Only the primary owner can have the owner role.")
            if self._person_store is None:
                raise ValueError("Multi-person store is not configured.")
            if self._person_voice(OWNER_ID) is None:
                raise ValueError(
                    "Enroll the owner's voice in CONTROLS → VOICE LOCK before adding another person."
                )

        with self._state_lock:
            old = self._session
        if old is not None:
            old.cancel()
        session = EnrollmentSession(
            self,
            sample_rate=self._sample_rate,
            person_id=pid,
            name=display_name,
            role=parsed_role,
            expires_at=expires_at,
            session_only=session_only,
            notes=notes,
        )
        with self._state_lock:
            self._session = session
        self._reset_gate(keep_lease=False)
        return session

    def _complete_enrollment(
        self, session: EnrollmentSession, samples: list[np.ndarray]
    ) -> None:
        if self._person_store is not None:
            rec = self._person_store.set_voice(
                session.person_id,
                samples,
                dim=self._person_store.voice_dim,
                name=session.name,
                role=session.role,
                expires_at=session.expires_at,
                session_only=session.session_only,
                notes=session.notes,
            )
            profile = rec.voice
        else:
            profile = self._get_store().save(samples)

        is_owner = session.person_id == OWNER_ID
        with self._state_lock:
            if is_owner:
                self._profile = profile
                self._active = True
            if self._session is session:
                self._session = None
        if is_owner:
            config_manager.save_voice_lock_enabled(True)
        self._lease.revoke()
        self._reset_gate(keep_lease=False)

    def _end_enrollment(self, session: EnrollmentSession) -> None:
        with self._state_lock:
            if self._session is session:
                self._session = None

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable Voice Lock and persist the flag."""
        flag = bool(enabled)
        with self._state_lock:
            self._active = flag
        config_manager.save_voice_lock_enabled(flag)
        self._lease.revoke()
        self._reset_gate(keep_lease=False)

    def set_sensitivity(self, sensitivity: Sensitivity | str) -> None:
        """Update verification sensitivity threshold and persist it."""
        sens = (
            sensitivity
            if isinstance(sensitivity, Sensitivity)
            else Sensitivity.parse(sensitivity)
        )
        with self._state_lock:
            self._sensitivity = sens
        config_manager.save_voice_lock_sensitivity(sens.value)

    def clear_profile(self) -> bool:
        """Delete the stored owner voice profile and disable Voice Lock."""
        if self._person_store is not None:
            removed = self._person_store.clear_modality(OWNER_ID, "voice")
            self._get_store().clear()
        else:
            removed = self._get_store().clear()
        with self._state_lock:
            self._profile = None
            self._active = False
        config_manager.save_voice_lock_enabled(False)
        self._lease.revoke()
        self._reset_gate(keep_lease=False)
        return removed

    def status(self) -> dict[str, Any]:
        """Return status fields without importing sherpa_onnx."""
        embedder = self._get_embedder()
        ready = bool(embedder.ready())
        installed = bool(speaker_engine.is_installed() or ready)
        enrolled = self._is_enrolled()
        with self._state_lock:
            active = self._active
            sensitivity = self._sensitivity.value
        return {
            "installed": installed,
            "ready": ready,
            "enrolled": enrolled,
            "enabled": bool(active and ready and enrolled),
            "active": bool(active),
            "sensitivity": sensitivity,
            "vad_ready": bool(speaker_engine.is_vad_ready()),
            "vad_kind": self._vad_kind,
            "needs_model_upgrade": bool(speaker_engine.has_legacy_model()),
        }

    def stop(self) -> None:
        """Shut down the worker thread cleanly and cancel any active enrollment."""
        with self._state_lock:
            session = self._session
        if session is not None:
            session.cancel()
        with self._worker_lock:
            self._stopped = True
            worker = self._worker
        if worker is not None and worker.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass
            worker.join(timeout=1.0)

    def _drain(self) -> None:
        """Wait until all currently queued items have been processed (for tests)."""
        with self._worker_lock:
            worker_alive = self._worker is not None and self._worker.is_alive()
        if worker_alive:
            self._queue.join()
            return
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                if item is not None:
                    self._process_item(item)
            finally:
                self._queue.task_done()

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                self._process_item(item)
            except Exception as exc:
                self._log(f"SYS: Voice Lock error: {exc}")
            finally:
                self._queue.task_done()

    def _log_throttled(self, attr: str, interval_s: float, message: str) -> None:
        now = self._clock.now()
        last = getattr(self, attr)
        if last is None or (now - last) >= interval_s:
            setattr(self, attr, now)
            self._log(message)

    def _handle_ptt_release(self, on_done: Any) -> None:
        accepted = False
        try:
            if not self.active:
                accepted = True
            elif not self._get_embedder().ready() or not self._is_enrolled():
                self._gate.reset()
                accepted = False
            else:
                prev_state = self._gate.state
                events = self._gate.flush_on_release()
                forwarded = self._handle_gate_events(events, self._last_emit)
                if prev_state in (GateState.OPEN, GateState.IDLE):
                    accepted = True
                elif prev_state == GateState.VERIFYING:
                    accepted = forwarded
                else:
                    accepted = False
                self._gate.reset()
                self._last_audio_at = None
        finally:
            if callable(on_done):
                try:
                    on_done(accepted)
                except Exception:
                    pass

    def _process_item(self, item: tuple[str, Any, Any]) -> None:
        kind, payload, emit = item
        if kind == _ITEM_RESET:
            self._gate.reset()
            self._last_audio_at = None
            if not payload:
                self._lease.revoke()
                self._clear_speaker()
            return

        if kind == _ITEM_WAKE:
            self._last_audio_at = self._clock.now()
            if self.active and self._get_embedder().ready() and self._is_enrolled():
                self._gate.open_now()
            return

        if kind == _ITEM_PTT_RELEASE:
            self._handle_ptt_release(emit)
            return

        if kind != _ITEM_AUDIO:
            return

        self._last_emit = emit
        if self.enrolling:
            return

        if not self.active:
            if emit is not None:
                emit(payload.tobytes())
            return

        if not self._get_embedder().ready():
            self._gate.reset()
            self._last_audio_at = None
            self._log_throttled(
                "_last_missing_log_at",
                _MISSING_LOG_INTERVAL_S,
                "SYS: Voice Lock is on but its model is missing — open VOICE LOCK to repair.",
            )
            return

        if not self._is_enrolled():
            self._gate.reset()
            self._last_audio_at = None
            self._log_throttled(
                "_last_missing_log_at",
                _MISSING_LOG_INTERVAL_S,
                "SYS: Voice Lock is on but no voice profile is enrolled — open VOICE LOCK to enroll or turn off.",
            )
            return

        now = self._clock.now()
        if (
            self._last_audio_at is not None
            and (now - self._last_audio_at) >= _AUDIO_GAP_RESET_S
            and self._gate.state != GateState.IDLE
        ):
            self._gate.reset()
        self._last_audio_at = now

        events = self._gate.push(payload)
        self._handle_gate_events(events, emit)

    def _emit_blocks(self, blocks: list[np.ndarray], emit: Callable[[bytes], None]) -> None:
        buf = bytearray()
        for blk in blocks:
            raw = blk.tobytes()
            if buf and len(buf) + len(raw) > _MAX_EMIT_BYTES:
                emit(bytes(buf))
                buf.clear()
            buf.extend(raw)
            while len(buf) >= _MAX_EMIT_BYTES:
                emit(bytes(buf[:_MAX_EMIT_BYTES]))
                del buf[:_MAX_EMIT_BYTES]
        if buf:
            emit(bytes(buf))

    def _handle_rejected(self) -> None:
        with self._state_lock:
            info = self._last_reject_info
            speech_s = self._last_reject_speech_s
        if info is not None:
            score, thr = info
            msg = (
                f"SYS: Voice not recognized (score {score:.2f} < {thr:.2f}, "
                f"{speech_s:.2f}s, {self._vad_kind}) — ignored."
            )
        else:
            score, thr = 0.0, 0.0
            msg = f"SYS: Voice not recognized ({self._vad_kind}) — ignored."
        self._log_throttled("_last_reject_log_at", _REJECT_LOG_INTERVAL_S, msg)
        if callable(self._on_voice_rejected):
            now = self._clock.now()
            if (
                self._last_reject_verify_at is None
                or (now - self._last_reject_verify_at) >= _REJECT_VERIFY_COOLDOWN_S
            ):
                self._last_reject_verify_at = now
                try:
                    self._on_voice_rejected(score, thr)
                except Exception:
                    pass

    def _handle_gate_events(
        self, events: list[Any], emit: Callable[[bytes], None] | None
    ) -> bool:
        forwarded = False
        for ev in events:
            if isinstance(ev, Forward):
                forwarded = True
                if emit is not None:
                    self._emit_blocks(ev.blocks, emit)
            elif isinstance(ev, Verify):
                outcome, _match, score, thr, second_best, best_idx = self._evaluate_verify(ev)
                if config_manager.get_voice_lock_debug():
                    lease_active = self._lease.active_speaker(self._clock.now()) is not None
                    self._log_telemetry(ev, score, second_best, best_idx, thr, lease_active, outcome)
                res_events = self._gate.resolve(outcome)
                if self._handle_gate_events(res_events, emit):
                    forwarded = True
            elif isinstance(ev, Rejected):
                self._handle_rejected()
        return forwarded
