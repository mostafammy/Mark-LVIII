"""Quality-gated 5-step bilingual voice enrollment session."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import numpy as np

from core.security.audio_prep import measure_clip_quality
from core.security.person_store import OWNER_ID, OWNER_NAME, Role
from core.security.ports import VadDetector
from core.security.vad import create_vad
from core.security.vectors import centroid, cosine, l2_normalize


@dataclass(frozen=True)
class EnrollmentStepSpec:
    """Configuration for one enrollment prompt step."""

    prompt: str
    target_speech_s: float
    min_consistency: float
    optional_bilingual: bool = False


ENROLL_STEPS: tuple[EnrollmentStepSpec, ...] = (
    EnrollmentStepSpec(
        prompt="Check my calendar for tomorrow and show any morning meetings.",
        target_speech_s=2.0,
        min_consistency=0.0,
        optional_bilingual=False,
    ),
    EnrollmentStepSpec(
        prompt="What is the weather like outside, and do I need a jacket tonight?",
        target_speech_s=2.0,
        min_consistency=0.55,
        optional_bilingual=False,
    ),
    EnrollmentStepSpec(
        prompt="Open the browser, search for nearby coffee shops, and read the top result.",
        target_speech_s=2.0,
        min_consistency=0.55,
        optional_bilingual=False,
    ),
    EnrollmentStepSpec(
        prompt="Hey Jarvis, stop. Jarvis, wake up and listen closely.",
        target_speech_s=1.5,
        min_consistency=0.55,
        optional_bilingual=False,
    ),
    EnrollmentStepSpec(
        prompt=(
            "Speak naturally in Arabic for two seconds "
            "(e.g. «يا جارفيس، إيه الأخبار النهاردة وشوفلي جدول بكره») "
            "— or read: Jarvis, remind me to take a break at five o'clock."
        ),
        target_speech_s=2.0,
        min_consistency=0.42,
        optional_bilingual=True,
    ),
)

ENROLL_PROMPTS: tuple[str, ...] = tuple(s.prompt for s in ENROLL_STEPS)

_ENROLL_HANGOVER_S = 0.25
_ENROLL_HANGOVER_WAIT_S = 0.05
_ENROLL_QUALITY_PREROLL_S = 0.50
_ENROLL_MAX_SPAN_S = 8.0
_ENROLL_FALLBACK_WAIT_S = 0.35
_ENROLL_FEED_STALE_S = 0.5
_ENROLL_SILENT_PEAK = 10
_ENROLL_QUEUE_MAX_BLOCKS = 300
_RMS_METER_SCALE = 8000.0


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
    """Five-phrase bilingual voice enrollment flow driven by UI actions and mic blocks."""

    steps: tuple[EnrollmentStepSpec, ...] = ENROLL_STEPS
    prompts: tuple[str, ...] = ENROLL_PROMPTS

    def __init__(
        self,
        service: Any,
        sample_rate: int,
        *,
        person_id: str = OWNER_ID,
        name: str = OWNER_NAME,
        role: Role = Role.OWNER,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
        vad_factory: Callable[[], VadDetector] | None = None,
    ) -> None:
        self._service = service
        self._sample_rate = int(sample_rate)
        self.person_id = str(person_id or OWNER_ID).strip() or OWNER_ID
        self.name = str(name or OWNER_NAME).strip() or OWNER_NAME
        self.role = Role.OWNER if self.person_id == OWNER_ID else Role.parse(role)
        self.expires_at = expires_at
        self.session_only = bool(session_only)
        self.notes = notes
        self._vad_factory = vad_factory or (lambda: create_vad(self._sample_rate))
        self._vad: VadDetector | None = None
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
        """Number of voice samples captured so far (0..len(steps))."""
        with self._cond:
            return len(self._samples)

    def _get_reset_vad(self) -> VadDetector:
        if self._vad is None:
            self._vad = self._vad_factory()
        else:
            reset = getattr(self._vad, "reset", None)
            if callable(reset):
                reset()
        return self._vad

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

    def _feed_is_fresh(self) -> bool:
        return (
            self._last_feed_at is not None
            and (time.monotonic() - self._last_feed_at) <= _ENROLL_FEED_STALE_S
        )

    def _ensure_fallback_stream(self, deadline: float) -> tuple[bool, str]:
        """Open a direct mic stream only when live feed() blocks are absent."""
        factory = self._service._mic_stream_factory
        if factory is None:
            return True, ""

        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if self._fallback_stream is not None or self._blocks or self._feed_is_fresh():
                return True, ""
            wait_until = min(deadline, time.monotonic() + _ENROLL_FALLBACK_WAIT_S)
            while not self._blocks and not self._cancelled:
                rem = wait_until - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.05))
                if self._feed_is_fresh():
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
            should_discard = (
                self._cancelled
                or self._finished
                or self._feed_is_fresh()
                or self._fallback_stream is not None
            )
            if not should_discard:
                self._fallback_stream = stream
        if should_discard:
            _close_stream(stream)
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

    def _wait_for_batch(self, deadline: float, max_wait_s: float = 0.1) -> tuple[list[np.ndarray], bool]:
        with self._cond:
            if self._cancelled:
                return [], True
            while not self._blocks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return [], False
                self._cond.wait(timeout=min(remaining, max_wait_s))
                if self._cancelled:
                    return [], True
            batch = list(self._blocks)
            self._blocks.clear()
            return batch, False

    def _collect_contiguous_speech(
        self,
        vad: VadDetector,
        target_samples: int,
        deadline: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], int, int, int, bool]:
        """Collect pre-onset noise context plus a contiguous speech span and hangover."""
        hangover_target = round(_ENROLL_HANGOVER_S * self._sample_rate)
        preroll_limit = round(_ENROLL_QUALITY_PREROLL_S * self._sample_rate)
        max_span_samples = round(_ENROLL_MAX_SPAN_S * self._sample_rate)

        preroll: deque[np.ndarray] = deque()
        preroll_samples = 0
        speech_blocks: list[np.ndarray] = []
        span_samples = 0
        vad_speech_samples = 0
        hangover_remaining = 0
        blocks_seen = 0
        max_abs = 0

        while vad_speech_samples < target_samples or hangover_remaining > 0:
            wait_limit = (
                min(deadline, time.monotonic() + _ENROLL_HANGOVER_WAIT_S)
                if vad_speech_samples >= target_samples
                else deadline
            )
            batch, cancelled = self._wait_for_batch(wait_limit)
            if cancelled:
                return [], [], vad_speech_samples, blocks_seen, max_abs, True
            if not batch:
                break

            for block in batch:
                blocks_seen += 1
                n_blk = int(block.shape[0])
                if block.size > 0:
                    peak = int(np.abs(block).max())
                    if peak > max_abs:
                        max_abs = peak
                is_sp = vad.is_speech(block)
                if not speech_blocks:
                    if not is_sp:
                        preroll.append(block)
                        preroll_samples += n_blk
                        while preroll_samples > preroll_limit and preroll:
                            preroll_samples -= int(preroll.popleft().shape[0])
                        continue
                    speech_blocks.append(block)
                    span_samples += n_blk
                    vad_speech_samples += n_blk
                    hangover_remaining = hangover_target
                    continue

                if span_samples < max_span_samples:
                    speech_blocks.append(block)
                    span_samples += n_blk
                if is_sp:
                    vad_speech_samples += n_blk
                    hangover_remaining = hangover_target
                elif vad_speech_samples >= target_samples:
                    hangover_remaining = max(0, hangover_remaining - n_blk)
                if vad_speech_samples >= target_samples and hangover_remaining == 0:
                    break

        return list(preroll), speech_blocks, vad_speech_samples, blocks_seen, max_abs, False

    def _timeout_message(self, blocks_seen: int, max_abs: int) -> str:
        if blocks_seen == 0:
            return "No microphone audio received — check microphone access and device settings."
        if max_abs <= _ENROLL_SILENT_PEAK:
            return (
                "Microphone is delivering silence — check OS microphone permission and mute settings."
            )
        return "Timed out waiting for speech — please speak clearly and closer to the mic."

    def _validate_and_store_sample(
        self,
        step_idx: int,
        step_spec: EnrollmentStepSpec,
        norm_emb: np.ndarray,
    ) -> tuple[bool, str]:
        with self._cond:
            existing = list(self._samples)
        if step_spec.min_consistency > 0.0 and existing:
            sim = cosine(norm_emb, centroid(existing))
            if sim < step_spec.min_consistency:
                with self._cond:
                    self._blocks.clear()
                    self._last_capture_ok = False
                return (
                    False,
                    f"That sample did not match earlier steps closely enough "
                    f"(score {sim:.2f} < {step_spec.min_consistency:.2f}) — "
                    f"please try step {step_idx + 1} again.",
                )

        with self._cond:
            self._blocks.clear()
            self._samples.append(norm_emb)
            self._last_capture_ok = True
            count = len(self._samples)
        return True, f"Sample {count}/{len(self.steps)} captured."

    def capture_step(self, timeout_s: float = 10.0) -> tuple[bool, str]:
        """Capture one contiguous speech span, check quality and consistency, and store."""
        total = len(self.steps)
        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if self._finished:
                return False, "Enrollment already finished."
            step_idx = len(self._samples)
            if step_idx >= total:
                return True, f"All {total} samples already captured."

        embedder = self._service._get_embedder()
        if not embedder.ready():
            return False, "Voice Lock model is not ready."

        step_spec = self.steps[step_idx]
        target_samples = round(step_spec.target_speech_s * self._sample_rate)
        deadline = time.monotonic() + max(0.01, float(timeout_s))

        ok_mic, mic_err = self._ensure_fallback_stream(deadline)
        if not ok_mic:
            with self._cond:
                self._last_capture_ok = False
            return False, mic_err

        vad = self._get_reset_vad()
        preroll, speech_blocks, vad_speech_samples, blocks_seen, max_abs, cancelled = (
            self._collect_contiguous_speech(vad, target_samples, deadline)
        )
        if cancelled:
            return False, "Enrollment cancelled."
        if vad_speech_samples < target_samples:
            with self._cond:
                self._last_capture_ok = False
            return False, self._timeout_message(blocks_seen, max_abs)

        pcm = np.concatenate(speech_blocks)
        quality_pcm = np.concatenate([*preroll, *speech_blocks]) if preroll else pcm
        quality = measure_clip_quality(quality_pcm, self._sample_rate)
        if not quality.ok:
            with self._cond:
                self._blocks.clear()
                self._last_capture_ok = False
            return False, quality.reason

        emb = embedder.embed(pcm, self._sample_rate)
        if emb is None:
            with self._cond:
                self._blocks.clear()
                self._last_capture_ok = False
            return False, "Could not extract voiceprint — please speak clearly and try again."

        return self._validate_and_store_sample(step_idx, step_spec, l2_normalize(emb))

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
        """Require all 5 validated samples, save the profile, and enable Voice Lock for owner."""
        total = len(self.steps)
        with self._cond:
            if self._cancelled:
                return False, "Enrollment cancelled."
            if len(self._samples) < total:
                return False, f"Please record all {total} voice samples first."
            samples = list(self._samples)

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
