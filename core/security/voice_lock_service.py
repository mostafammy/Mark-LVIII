"""Speaker verification worker service and enrollment session for Voice Lock."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from core.security import speaker_engine
from core.security.identity import IdentityContext, IdentityMatch
from core.security.person_store import OWNER_ID, OWNER_NAME, PersonStore, Role
from core.security.ports import Clock, MonotonicClock, SpeakerEmbedder
from core.security.profile_store import BiometricProfile, ProfileStore
from core.security.sensitivity import Sensitivity, VOICE_THRESHOLDS
from core.security.vectors import best_score, cosine, l2_normalize
from core.security.voice_gate import EnergyVad, Forward, GateState, Rejected, Verify, VoiceGate
from memory import config_manager

ENROLL_PROMPTS: tuple[str, str, str] = (
    "Jarvis, check my schedule and open my workspace.",
    "Jarvis, what is the weather like this afternoon?",
    "Jarvis, remind me to call home at seven tonight.",
)

_ENROLL_SPEECH_S = 2.0
_ENROLL_HANGOVER_S = 0.25
_ENROLL_FALLBACK_WAIT_S = 0.35
_ENROLL_FEED_STALE_S = 0.5
_ENROLL_SILENT_PEAK = 10
_ENROLL_VAD_FLOOR = 400.0
_ENROLL_VAD_RATIO = 2.2
_ENROLL_VAD_MIN_RMS = 200.0
_ENROLL_MIN_COSINE = 0.35
_ENROLL_QUEUE_MAX_BLOCKS = 300
_AUDIO_QUEUE_MAX = 200
_REJECT_LOG_INTERVAL_S = 5.0
_REJECT_VERIFY_COOLDOWN_S = 8.0
_MISSING_LOG_INTERVAL_S = 60.0
_AUDIO_GAP_RESET_S = 1.2
_MAX_EMIT_BYTES = 16384
_RMS_METER_SCALE = 8000.0
_TRIM_FRAME_S = 0.032
_TRIM_MIN_RMS = 150.0
_TRIM_PEAK_RATIO = 0.25
_TRIM_MIN_KEEP_S = 0.35

_ITEM_AUDIO = "audio"
_ITEM_WAKE = "wake"
_ITEM_PTT_RELEASE = "ptt_release"
_ITEM_RESET = "reset"


def _trim_silence_for_embed(arr: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim leading, trailing, and long quiet gaps so embeddings focus on speech."""
    if arr.size == 0 or sample_rate <= 0:
        return arr
    frame_len = max(1, round(_TRIM_FRAME_S * sample_rate))
    n_frames = arr.size // frame_len
    if n_frames < 4:
        return arr
    trimmed = arr[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64, copy=False)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms <= 0.0:
        return arr
    thr = max(_TRIM_MIN_RMS, _TRIM_PEAK_RATIO * peak_rms)
    active = rms >= thr
    if not np.any(active):
        return arr
    # Dilate by 1 frame on each side to preserve consonant onsets and tails.
    dilated = active.copy()
    dilated[1:] |= active[:-1]
    dilated[:-1] |= active[1:]
    chunks = [
        arr[idx * frame_len : (idx + 1) * frame_len]
        for idx, keep in enumerate(dilated)
        if keep
    ]
    if not chunks:
        return arr
    kept = np.concatenate(chunks)
    if kept.size < round(_TRIM_MIN_KEEP_S * sample_rate):
        return arr
    return kept


def _close_stream(stream: Any) -> None:
    """Stop and close an optional microphone stream without raising."""
    if stream is None:
        return
    try:
        stop = getattr(stream, "stop", None)
        if callable(stop):
            stop()
    except Exception:
        pass
    try:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    except Exception:
        pass


class EnrollmentSession:
    """Three-phrase voice enrollment flow driven by UI actions and mic blocks."""

    prompts: tuple[str, str, str] = ENROLL_PROMPTS

    def __init__(
        self,
        service: VoiceLockService,
        sample_rate: int,
        *,
        person_id: str = OWNER_ID,
        name: str = OWNER_NAME,
        role: Role = Role.OWNER,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
    ) -> None:
        self._service = service
        self._sample_rate = int(sample_rate)
        self.person_id = str(person_id or OWNER_ID).strip() or OWNER_ID
        self.name = str(name or OWNER_NAME).strip() or OWNER_NAME
        self.role = Role.OWNER if self.person_id == OWNER_ID else Role.parse(role)
        self.expires_at = expires_at
        self.session_only = bool(session_only)
        self.notes = notes
        self._vad = EnergyVad(
            sample_rate=self._sample_rate,
            floor_init=_ENROLL_VAD_FLOOR,
            ratio=_ENROLL_VAD_RATIO,
            min_rms=_ENROLL_VAD_MIN_RMS,
        )
        self._cond = threading.Condition()
        self._blocks: deque[np.ndarray] = deque(maxlen=_ENROLL_QUEUE_MAX_BLOCKS)
        self._latest_block: np.ndarray | None = None
        self._samples: list[np.ndarray] = []
        self._last_capture_ok = False
        self._last_feed_at: float | None = None
        self._fallback_stream: Any = None
        self._cancelled = False
        self._finished = False

    @property
    def step(self) -> int:
        """Number of voice samples captured so far (0..3)."""
        with self._cond:
            return len(self._samples)

    def _close_fallback_stream(self) -> None:
        with self._cond:
            stream = self._fallback_stream
            self._fallback_stream = None
        _close_stream(stream)

    def _push_block(self, block: np.ndarray, *, from_feed: bool = True) -> None:
        """Accept a copied int16 PCM block without blocking."""
        stream_to_close = None
        with self._cond:
            if self._cancelled or self._finished:
                return
            if from_feed:
                self._last_feed_at = time.monotonic()
                if self._fallback_stream is not None:
                    stream_to_close = self._fallback_stream
                    self._fallback_stream = None
            self._latest_block = block
            self._blocks.append(block)
            self._cond.notify_all()
        if stream_to_close is not None:
            _close_stream(stream_to_close)

    def _push_fallback_block(self, block: Any) -> None:
        """Accept a PCM block from the fallback microphone stream."""
        arr = np.asarray(block, dtype=np.int16)
        if arr.ndim > 1:
            arr = arr[:, 0]
        copied = arr.copy()
        if copied.size == 0:
            return
        with self._cond:
            if (
                self._last_feed_at is not None
                and (time.monotonic() - self._last_feed_at) < _ENROLL_FEED_STALE_S
            ):
                return
        self._push_block(copied, from_feed=False)

    def _ensure_fallback_stream(self, deadline: float) -> tuple[bool, str]:
        """Open a direct mic stream only when live feed() blocks are absent."""
        factory = self._service._mic_stream_factory
        if factory is None:
            return True, ""

        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if self._fallback_stream is not None:
                return True, ""
            feed_fresh = (
                self._last_feed_at is not None
                and (time.monotonic() - self._last_feed_at) <= _ENROLL_FEED_STALE_S
            )
            if self._blocks or feed_fresh:
                return True, ""

            wait_until = min(deadline, time.monotonic() + _ENROLL_FALLBACK_WAIT_S)
            while not self._blocks and not self._cancelled:
                rem = wait_until - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.05))
                if self._last_feed_at is not None and (
                    time.monotonic() - self._last_feed_at
                ) <= _ENROLL_FEED_STALE_S:
                    return True, ""
            if self._cancelled:
                return False, "Enrollment cancelled."
            if self._blocks:
                return True, ""

        try:
            stream = factory(self._sample_rate, self._push_fallback_block)
        except Exception as exc:
            return (
                False,
                f"Microphone unavailable: {exc} — check microphone access and device settings.",
            )

        with self._cond:
            feed_fresh = (
                self._last_feed_at is not None
                and (time.monotonic() - self._last_feed_at) <= _ENROLL_FEED_STALE_S
            )
            if self._cancelled or self._finished or feed_fresh or self._fallback_stream is not None:
                discard = stream
            else:
                self._fallback_stream = stream
                discard = None
        if discard is not None:
            _close_stream(discard)
        return True, ""

    def level(self) -> float:
        """Current microphone input level normalized to [0.0, 1.0]."""
        with self._cond:
            block = self._latest_block
            if self._cancelled or self._finished or block is None or block.size == 0:
                return 0.0
        arr = block.astype(np.float64, copy=False)
        rms = float(np.sqrt(np.mean(arr * arr)))
        return float(min(1.0, max(0.0, rms / _RMS_METER_SCALE)))

    def capture_step(self, timeout_s: float = 10.0) -> tuple[bool, str]:
        """Block until 2.0 s of VAD speech is captured and embedded, or timeout."""
        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if self._finished:
                return False, "Enrollment already finished."
            if len(self._samples) >= 3:
                return True, "All 3 samples already captured."

        embedder = self._service._get_embedder()
        if not embedder.ready():
            return False, "Voice Lock model is not ready."

        self._vad = EnergyVad(
            sample_rate=self._sample_rate,
            floor_init=_ENROLL_VAD_FLOOR,
            ratio=_ENROLL_VAD_RATIO,
            min_rms=_ENROLL_VAD_MIN_RMS,
        )
        target_samples = round(_ENROLL_SPEECH_S * self._sample_rate)
        hangover_samples = round(_ENROLL_HANGOVER_S * self._sample_rate)
        deadline = time.monotonic() + max(0.01, float(timeout_s))

        ok_mic, mic_err = self._ensure_fallback_stream(deadline)
        if not ok_mic:
            with self._cond:
                self._last_capture_ok = False
            return False, mic_err

        speech_blocks: list[np.ndarray] = []
        speech_samples = 0
        hangover_remaining = 0
        blocks_seen = 0
        max_abs = 0

        while speech_samples < target_samples:
            with self._cond:
                if self._cancelled:
                    return False, "Enrollment cancelled."
                while not self._blocks:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=min(remaining, 0.1))
                    if self._cancelled:
                        return False, "Enrollment cancelled."
                if not self._blocks:
                    break
                batch = list(self._blocks)
                self._blocks.clear()

            for block in batch:
                blocks_seen += 1
                if block.size > 0:
                    peak = int(np.abs(block).max())
                    if peak > max_abs:
                        max_abs = peak
                if self._vad.is_speech(block):
                    speech_blocks.append(block)
                    speech_samples += int(block.shape[0])
                    hangover_remaining = hangover_samples
                    if speech_samples >= target_samples:
                        break
                elif speech_blocks and hangover_remaining > 0:
                    speech_blocks.append(block)
                    n_blk = int(block.shape[0])
                    speech_samples += n_blk
                    hangover_remaining = max(0, hangover_remaining - n_blk)
                    if speech_samples >= target_samples:
                        break

        if speech_samples < target_samples:
            with self._cond:
                self._last_capture_ok = False
            if blocks_seen == 0:
                return (
                    False,
                    "No microphone audio received — check microphone access and device settings.",
                )
            if max_abs <= _ENROLL_SILENT_PEAK:
                return (
                    False,
                    "Microphone is delivering silence — check OS microphone permission and mute settings.",
                )
            return False, "Timed out waiting for speech — please speak clearly and closer to the mic."

        pcm = np.concatenate(speech_blocks)
        emb = embedder.embed(pcm, self._sample_rate)
        if emb is None:
            with self._cond:
                self._last_capture_ok = False
            return False, "Could not extract voiceprint — please speak clearly and try again."

        norm_emb = l2_normalize(emb)
        with self._cond:
            self._blocks.clear()
            self._samples.append(norm_emb)
            self._last_capture_ok = True
            count = len(self._samples)
        return True, f"Sample {count}/3 captured."

    def flush_input(self) -> None:
        """Discard buffered pre-record audio blocks before starting a capture step."""
        with self._cond:
            self._blocks.clear()

    def retry_step(self) -> None:
        """Clear buffered audio and undo the most recently captured step if any."""
        with self._cond:
            self._blocks.clear()
            if self._last_capture_ok and self._samples:
                self._samples.pop()
                self._last_capture_ok = False

    def finish(self) -> tuple[bool, str]:
        """Validate 3-sample consistency, save the profile, and enable Voice Lock."""
        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if len(self._samples) < 3:
                return False, "Please record all 3 voice samples first."
            samples = list(self._samples)

        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                if cosine(samples[i], samples[j]) < _ENROLL_MIN_COSINE:
                    with self._cond:
                        self._samples.clear()
                        self._blocks.clear()
                        self._last_capture_ok = False
                    return (
                        False,
                        "Samples were too different — please re-record in a quiet room.",
                    )

        self._service._complete_enrollment(self, samples)
        with self._cond:
            self._finished = True
            self._blocks.clear()
        self._close_fallback_stream()
        if self.person_id == OWNER_ID:
            return True, "Voice Lock enrolled and enabled."
        return True, f"Voice enrolled for {self.name}."

    def cancel(self) -> None:
        """Cancel the enrollment session and release microphone routing."""
        with self._cond:
            self._cancelled = True
            self._blocks.clear()
            self._latest_block = None
            self._cond.notify_all()
        self._close_fallback_stream()
        self._service._end_enrollment(self)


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

        self._gate = VoiceGate(
            vad=EnergyVad(
                sample_rate=self._sample_rate,
                floor_init=_ENROLL_VAD_FLOOR,
                ratio=_ENROLL_VAD_RATIO,
                min_rms=_ENROLL_VAD_MIN_RMS,
            ),
            sample_rate=self._sample_rate,
            onset_s=0.12,
            verify_s=0.65,
            min_s=0.45,
            end_silence_s=0.30,
            open_silence_s=2.5,
            reject_silence_s=0.45,
        )
        self._last_emit: Callable[[bytes], None] | None = None
        self._last_audio_at: float | None = None
        self._last_reject_log_at: float | None = None
        self._last_reject_verify_at: float | None = None
        self._last_missing_log_at: float | None = None
        self._last_reject_info: tuple[float, float] | None = None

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
            out: list[tuple[str, str, Role, BiometricProfile]] = []
            for rec in self._person_store.active_people():
                if rec.voice is not None:
                    out.append((rec.person_id, rec.name, rec.role, rec.voice))
            return out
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

    def _enqueue_control(self, kind: str, callback: Any = None) -> bool:
        self._ensure_worker()
        with self._worker_lock:
            if self._stopped:
                return False
        item = (kind, None, callback)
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

    def reset_gate(self) -> None:
        """Thread-safely reset the verification gate to IDLE."""
        self._reset_gate()

    def _clear_speaker(self) -> None:
        with self._state_lock:
            self._last_speaker_id = None
        if self._identity_ctx is not None:
            self._identity_ctx.clear_speaker()

    def _reset_gate(self) -> None:
        self._clear_speaker()
        with self._worker_lock:
            worker_alive = self._worker is not None and self._worker.is_alive()
        if worker_alive:
            self._enqueue_control(_ITEM_RESET)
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

    def _identify_with_score(self, pcm: np.ndarray) -> tuple[IdentityMatch | None, float, float]:
        """Identify a PCM clip and return (match_or_None, best_score, threshold)."""
        with self._state_lock:
            threshold = VOICE_THRESHOLDS[self._sensitivity]
        embedder = self._get_embedder()
        candidates = self._voice_candidates()
        if not embedder.ready() or not candidates or pcm is None:
            return None, 0.0, threshold
        arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if arr.size == 0:
            return None, 0.0, threshold
        arr = _trim_silence_for_embed(arr, self._sample_rate)

        emb = embedder.embed(arr, self._sample_rate)
        if emb is None:
            return None, 0.0, threshold

        best_match: IdentityMatch | None = None
        highest_score = -1.0
        for pid, name, role, profile in candidates:
            score = best_score(emb, profile.samples, profile.centroid)
            if score > highest_score:
                highest_score = float(score)
            if score >= threshold:
                if best_match is None or score > best_match.score:
                    best_match = IdentityMatch(pid, name, role, float(score))
        if highest_score < -0.5:
            highest_score = 0.0
        return best_match, highest_score, threshold

    def identify_clip(self, pcm: np.ndarray) -> IdentityMatch | None:
        """Synchronously identify an int16 PCM clip against all active voice profiles."""
        match, _score, _thr = self._identify_with_score(pcm)
        return match

    def verify_clip(self, pcm: np.ndarray) -> bool:
        """Synchronously verify an arbitrary int16 PCM clip and update active speaker."""
        match, score, threshold = self._identify_with_score(pcm)
        if match is None:
            with self._state_lock:
                self._last_reject_info = (score, threshold)
            return False
        changed = False
        with self._state_lock:
            self._last_reject_info = None
            if self._last_speaker_id != match.person_id:
                self._last_speaker_id = match.person_id
                changed = True
        if self._identity_ctx is not None:
            self._identity_ctx.set_speaker(match)
        if changed and callable(self._on_speaker_change):
            try:
                self._on_speaker_change(match)
            except Exception:
                pass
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
        """Start a new 3-phrase enrollment session, cancelling any prior one."""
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
        self._reset_gate()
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
        self._reset_gate()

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
        self._reset_gate()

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
        self._reset_gate()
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

    def _process_item(self, item: tuple[str, Any, Any]) -> None:
        kind, payload, emit = item
        if kind == _ITEM_RESET:
            self._gate.reset()
            self._last_audio_at = None
            self._clear_speaker()
            return

        if kind == _ITEM_WAKE:
            self._last_audio_at = self._clock.now()
            if self.active and self._get_embedder().ready() and self._is_enrolled():
                self._gate.open_now()
            return

        if kind == _ITEM_PTT_RELEASE:
            on_done = emit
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

        embedder = self._get_embedder()
        if not embedder.ready():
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

    def _handle_gate_events(
        self, events: list[Any], emit: Callable[[bytes], None] | None
    ) -> bool:
        forwarded = False
        for ev in events:
            if isinstance(ev, Forward):
                forwarded = True
                if emit is not None:
                    buf = bytearray()
                    for b in ev.blocks:
                        raw = b.tobytes()
                        if buf and len(buf) + len(raw) > _MAX_EMIT_BYTES:
                            emit(bytes(buf))
                            buf.clear()
                        buf.extend(raw)
                        while len(buf) >= _MAX_EMIT_BYTES:
                            emit(bytes(buf[:_MAX_EMIT_BYTES]))
                            del buf[:_MAX_EMIT_BYTES]
                    if buf:
                        emit(bytes(buf))
            elif isinstance(ev, Verify):
                accepted = self.verify_clip(ev.pcm)
                res_events = self._gate.resolve(accepted)
                if self._handle_gate_events(res_events, emit):
                    forwarded = True
            elif isinstance(ev, Rejected):
                with self._state_lock:
                    info = self._last_reject_info
                if info is not None:
                    score, thr = info
                    msg = f"SYS: Voice not recognized (score {score:.2f} < {thr:.2f}) — ignored."
                else:
                    score, thr = 0.0, 0.0
                    msg = "SYS: Voice not recognized — ignored."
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
        return forwarded
