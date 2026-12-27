"""Pure per-utterance speaker verification state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Union

import numpy as np

from core.security.ports import VadDetector
from core.security.vad import AdaptiveEnergyVad

EnergyVad = AdaptiveEnergyVad


class GateState(str, Enum):
    """Per-utterance verification state of VoiceGate."""

    IDLE = "idle"
    VERIFYING = "verifying"
    PENDING = "pending"
    OPEN = "open"
    REJECTED = "rejected"


class VerifyOutcome(str, Enum):
    """Decision returned by speaker verification for a Verify event."""

    ACCEPT = "accept"
    DEFER = "defer"
    REJECT = "reject"


@dataclass(frozen=True)
class GateConfig:
    """Timing and buffer limits controlling VoiceGate transitions."""

    sample_rate: int = 16000
    preroll_s: float = 0.32
    onset_s: float = 0.12
    verify_checkpoints_s: tuple[float, ...] = (0.75, 1.35, 2.00)
    min_s: float = 0.45
    end_silence_s: float = 0.35
    open_silence_s: float = 2.5
    reject_silence_s: float = 0.45
    max_buffer_s: float = 4.0


@dataclass(frozen=True)
class Forward:
    """Event requesting downstream forwarding of buffered or live blocks."""

    blocks: list[np.ndarray]


@dataclass(frozen=True)
class Verify:
    """Event requesting async speaker verification on accumulated PCM."""

    pcm: np.ndarray
    speech_s: float = 0.0
    checkpoint_idx: int = 0
    final: bool = True


@dataclass(frozen=True)
class Rejected:
    """Event emitted when speaker verification rejects the current utterance."""


GateEvent = Union[Forward, Verify, Rejected]


def _build_config(
    config: GateConfig | None,
    *,
    sample_rate: int | None,
    preroll_s: float | None,
    onset_s: float | None,
    verify_s: float | None,
    min_s: float | None,
    end_silence_s: float | None,
    open_silence_s: float | None,
    reject_silence_s: float | None,
) -> GateConfig:
    """Build an effective GateConfig from an explicit config or legacy kwargs."""
    if config is not None:
        return config
    defaults = GateConfig()
    return GateConfig(
        sample_rate=defaults.sample_rate if sample_rate is None else int(sample_rate),
        preroll_s=defaults.preroll_s if preroll_s is None else float(preroll_s),
        onset_s=defaults.onset_s if onset_s is None else float(onset_s),
        verify_checkpoints_s=(
            defaults.verify_checkpoints_s if verify_s is None else (float(verify_s),)
        ),
        min_s=defaults.min_s if min_s is None else float(min_s),
        end_silence_s=defaults.end_silence_s if end_silence_s is None else float(end_silence_s),
        open_silence_s=defaults.open_silence_s if open_silence_s is None else float(open_silence_s),
        reject_silence_s=(
            defaults.reject_silence_s if reject_silence_s is None else float(reject_silence_s)
        ),
        max_buffer_s=defaults.max_buffer_s,
    )


class VoiceGate:
    """Sample-count-driven FSM gating microphone blocks per utterance.

    Buffers pre-roll and a contiguous speech span across progressive
    verification checkpoints so accepted owner speech forwards without clipping
    while rejected speech is dropped and blocked until silence returns.
    """

    def __init__(
        self,
        vad: VadDetector,
        sample_rate: int | None = None,
        preroll_s: float | None = None,
        onset_s: float | None = None,
        verify_s: float | None = None,
        min_s: float | None = None,
        end_silence_s: float | None = None,
        open_silence_s: float | None = None,
        reject_silence_s: float | None = None,
        config: GateConfig | None = None,
    ) -> None:
        cfg = _build_config(
            config,
            sample_rate=sample_rate,
            preroll_s=preroll_s,
            onset_s=onset_s,
            verify_s=verify_s,
            min_s=min_s,
            end_silence_s=end_silence_s,
            open_silence_s=open_silence_s,
            reject_silence_s=reject_silence_s,
        )
        if not cfg.verify_checkpoints_s:
            raise ValueError("verify_checkpoints_s must not be empty")

        self._vad = vad
        self._config = cfg
        self._sample_rate = int(cfg.sample_rate)
        self._preroll_samples = round(cfg.preroll_s * self._sample_rate)
        self._onset_samples_threshold = round(cfg.onset_s * self._sample_rate)
        self._checkpoint_samples = tuple(
            round(cp * self._sample_rate) for cp in cfg.verify_checkpoints_s
        )
        self._min_samples = round(cfg.min_s * self._sample_rate)
        self._end_silence_samples = round(cfg.end_silence_s * self._sample_rate)
        self._open_silence_samples_threshold = round(cfg.open_silence_s * self._sample_rate)
        self._reject_silence_samples_threshold = round(cfg.reject_silence_s * self._sample_rate)
        self._max_buffer_samples = round(cfg.max_buffer_s * self._sample_rate)

        self._state = GateState.IDLE
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_sample_count = 0
        self._onset_blocks: list[np.ndarray] = []
        self._onset_samples = 0
        self._buffer: deque[np.ndarray] = deque()
        self._buffer_samples = 0
        self._speech_span: deque[np.ndarray] = deque()
        self._speech_span_samples = 0
        self._pending_gap: deque[np.ndarray] = deque()
        self._pending_gap_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._open_silence_samples = 0
        self._reject_silence_samples = 0
        self._checkpoint_idx = 0
        self._last_verify_final = False

    @property
    def state(self) -> GateState:
        """Current gate state."""
        return self._state

    @property
    def config(self) -> GateConfig:
        """Resolved configuration for this gate."""
        return self._config

    def reset(self) -> None:
        """Reset state, timers, buffers, and VAD state to IDLE."""
        self._state = GateState.IDLE
        self._preroll.clear()
        self._preroll_sample_count = 0
        self._onset_blocks.clear()
        self._onset_samples = 0
        self._clear_utterance_buffers()
        self._open_silence_samples = 0
        self._reject_silence_samples = 0
        vad_reset = getattr(self._vad, "reset", None)
        if callable(vad_reset):
            vad_reset()

    def open_now(self) -> None:
        """Force the gate OPEN immediately (e.g. face-unlock handoff)."""
        self.reset()
        self._state = GateState.OPEN

    def push(self, block: np.ndarray) -> list[GateEvent]:
        """Advance the gate by one PCM block and return any emitted events."""
        n_samples = int(block.shape[0]) if block.ndim > 0 else 0
        if n_samples == 0:
            return []

        if self._state == GateState.IDLE:
            return self._push_idle(block, n_samples)
        if self._state == GateState.VERIFYING:
            return self._push_verifying(block, n_samples)
        if self._state == GateState.PENDING:
            return self._push_pending(block, n_samples)
        if self._state == GateState.OPEN:
            return self._push_open(block, n_samples)
        return self._push_rejected(block, n_samples)

    def resolve(self, outcome: VerifyOutcome | bool) -> list[GateEvent]:
        """Resolve an active PENDING verification as accept, defer, or reject."""
        if self._state != GateState.PENDING:
            return []

        if isinstance(outcome, bool):
            resolved = VerifyOutcome.ACCEPT if outcome else VerifyOutcome.REJECT
        else:
            resolved = outcome

        if resolved == VerifyOutcome.ACCEPT:
            blocks = list(self._buffer)
            self._clear_utterance_buffers()
            self._open_silence_samples = 0
            self._state = GateState.OPEN
            return [Forward(blocks=blocks)] if blocks else []

        if resolved == VerifyOutcome.DEFER:
            if self._last_verify_final or self._is_last_checkpoint():
                return self._resolve_reject()
            self._checkpoint_idx += 1
            self._last_verify_final = False
            self._state = GateState.VERIFYING
            return []

        return self._resolve_reject()

    def flush_on_release(self) -> list[GateEvent]:
        """Flush buffered utterance on push-to-talk release."""
        if self._state != GateState.VERIFYING:
            self.reset()
            return []

        if self._speech_samples >= self._min_samples:
            return [self._enter_pending(final=True)]

        self.reset()
        return []

    def _clear_utterance_buffers(self) -> None:
        self._buffer.clear()
        self._buffer_samples = 0
        self._speech_span.clear()
        self._speech_span_samples = 0
        self._pending_gap.clear()
        self._pending_gap_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._checkpoint_idx = 0
        self._last_verify_final = False

    def _append_bounded(
        self,
        buf: deque[np.ndarray],
        current_samples: int,
        block: np.ndarray,
        limit: int,
    ) -> int:
        buf.append(block)
        current_samples += int(block.shape[0])
        while limit > 0 and current_samples > limit and buf:
            dropped = buf.popleft()
            current_samples -= int(dropped.shape[0])
        return current_samples

    def _append_preroll(self, block: np.ndarray) -> None:
        self._preroll_sample_count = self._append_bounded(
            self._preroll, self._preroll_sample_count, block, self._preroll_samples
        )

    def _record_speech_span(self, block: np.ndarray, n_samples: int, is_speech: bool) -> None:
        if is_speech:
            while self._pending_gap:
                gap_block = self._pending_gap.popleft()
                self._pending_gap_samples -= int(gap_block.shape[0])
                self._speech_span_samples = self._append_bounded(
                    self._speech_span,
                    self._speech_span_samples,
                    gap_block,
                    self._max_buffer_samples,
                )
            self._speech_span_samples = self._append_bounded(
                self._speech_span, self._speech_span_samples, block, self._max_buffer_samples
            )
            self._speech_samples += n_samples
            self._silence_samples = 0
            return

        overflowed = (
            self._max_buffer_samples > 0
            and self._pending_gap_samples + n_samples > self._max_buffer_samples
        )
        self._pending_gap_samples = self._append_bounded(
            self._pending_gap, self._pending_gap_samples, block, self._max_buffer_samples
        )
        if overflowed:
            self._speech_span.clear()
            self._speech_span_samples = 0
        self._silence_samples += n_samples

    def _is_last_checkpoint(self) -> bool:
        return self._checkpoint_idx >= len(self._checkpoint_samples) - 1

    def _checkpoint_due(self) -> bool:
        if self._checkpoint_idx >= len(self._checkpoint_samples):
            return False
        return self._speech_samples >= self._checkpoint_samples[self._checkpoint_idx]

    def _enter_pending(self, *, final: bool) -> Verify:
        source = self._speech_span if self._speech_span else self._buffer
        pcm = np.concatenate(list(source))
        self._state = GateState.PENDING
        self._last_verify_final = final
        return Verify(
            pcm=pcm,
            speech_s=self._speech_samples / self._sample_rate,
            checkpoint_idx=self._checkpoint_idx,
            final=final,
        )

    def _resolve_reject(self) -> list[GateEvent]:
        self._clear_utterance_buffers()
        self._reject_silence_samples = 0
        self._state = GateState.REJECTED
        return [Rejected()]

    def _push_idle(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        if not self._vad.is_speech(block):
            if self._onset_blocks:
                for onset_block in self._onset_blocks:
                    self._append_preroll(onset_block)
                self._onset_blocks.clear()
                self._onset_samples = 0
            self._append_preroll(block)
            return []

        self._onset_blocks.append(block)
        self._onset_samples += n_samples
        if self._onset_samples < self._onset_samples_threshold:
            return []

        self._clear_utterance_buffers()
        for preroll_block in self._preroll:
            self._buffer_samples = self._append_bounded(
                self._buffer, self._buffer_samples, preroll_block, self._max_buffer_samples
            )
        for onset_block in self._onset_blocks:
            self._buffer_samples = self._append_bounded(
                self._buffer, self._buffer_samples, onset_block, self._max_buffer_samples
            )
            self._speech_span_samples = self._append_bounded(
                self._speech_span,
                self._speech_span_samples,
                onset_block,
                self._max_buffer_samples,
            )
        self._preroll.clear()
        self._preroll_sample_count = 0
        self._speech_samples = self._onset_samples
        self._onset_blocks.clear()
        self._onset_samples = 0
        self._state = GateState.VERIFYING

        if self._checkpoint_due():
            return [self._enter_pending(final=self._is_last_checkpoint())]
        return []

    def _push_verifying(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        self._buffer_samples = self._append_bounded(
            self._buffer, self._buffer_samples, block, self._max_buffer_samples
        )
        is_speech = self._vad.is_speech(block)
        self._record_speech_span(block, n_samples, is_speech)

        if is_speech:
            if self._checkpoint_due():
                return [self._enter_pending(final=self._is_last_checkpoint())]
            return []

        if self._silence_samples < self._end_silence_samples:
            return []
        if self._speech_samples >= self._min_samples:
            return [self._enter_pending(final=True)]

        self.reset()
        return []

    def _push_pending(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        self._buffer_samples = self._append_bounded(
            self._buffer, self._buffer_samples, block, self._max_buffer_samples
        )
        self._record_speech_span(block, n_samples, self._vad.is_speech(block))
        return []

    def _push_open(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        if self._vad.is_speech(block):
            self._open_silence_samples = 0
            return [Forward(blocks=[block])]

        self._open_silence_samples += n_samples
        if self._open_silence_samples >= self._open_silence_samples_threshold:
            self.reset()
        return [Forward(blocks=[block])]

    def _push_rejected(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        if self._vad.is_speech(block):
            self._reject_silence_samples = 0
            return []

        self._reject_silence_samples += n_samples
        if self._reject_silence_samples >= self._reject_silence_samples_threshold:
            self.reset()
        return []
