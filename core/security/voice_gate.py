"""Pure per-utterance speaker verification state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Union

import numpy as np


class EnergyVad:
    """Adaptive energy-based voice activity detector on int16 PCM blocks."""

    def __init__(
        self,
        sample_rate: int = 16000,
        floor_init: float = 300.0,
        ratio: float = 3.0,
        min_rms: float = 200.0,
        ema_alpha: float = 0.05,
    ) -> None:
        self._sample_rate = int(sample_rate)
        self._noise_floor = float(floor_init)
        self._ratio = float(ratio)
        self._min_rms = float(min_rms)
        self._ema_alpha = float(ema_alpha)

    @property
    def noise_floor(self) -> float:
        """Current adaptive background RMS estimate."""
        return self._noise_floor

    def is_speech(self, block: np.ndarray) -> bool:
        """Return True if `block` int16 RMS exceeds the adaptive threshold."""
        samples = np.asarray(block, dtype=np.float64)
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples * samples)))
        threshold = max(self._min_rms, self._ratio * self._noise_floor)
        if rms > threshold:
            return True
        self._noise_floor = (
            (1.0 - self._ema_alpha) * self._noise_floor + self._ema_alpha * rms
        )
        return False


class GateState(str, Enum):
    """Per-utterance verification state of VoiceGate."""

    IDLE = "idle"
    VERIFYING = "verifying"
    PENDING = "pending"
    OPEN = "open"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Forward:
    """Event requesting downstream forwarding of buffered or live blocks."""

    blocks: list[np.ndarray]


@dataclass(frozen=True)
class Verify:
    """Event requesting async speaker verification on accumulated PCM."""

    pcm: np.ndarray


@dataclass(frozen=True)
class Rejected:
    """Event emitted when speaker verification rejects the current utterance."""


GateEvent = Union[Forward, Verify, Rejected]


class VoiceGate:
    """Sample-count-driven FSM gating microphone blocks per utterance.

    Buffers pre-roll and speech during verification so accepted owner speech
    forwards without clipping while rejected speech is dropped and blocked
    until silence returns.
    """

    def __init__(
        self,
        vad: EnergyVad,
        sample_rate: int = 16000,
        preroll_s: float = 0.32,
        onset_s: float = 0.16,
        verify_s: float = 1.0,
        min_s: float = 0.5,
        end_silence_s: float = 0.4,
        open_silence_s: float = 1.2,
        reject_silence_s: float = 0.8,
    ) -> None:
        self._vad = vad
        self._sample_rate = int(sample_rate)
        self._preroll_samples = round(preroll_s * self._sample_rate)
        self._onset_samples_threshold = round(onset_s * self._sample_rate)
        self._verify_samples = round(verify_s * self._sample_rate)
        self._min_samples = round(min_s * self._sample_rate)
        self._end_silence_samples = round(end_silence_s * self._sample_rate)
        self._open_silence_samples_threshold = round(open_silence_s * self._sample_rate)
        self._reject_silence_samples_threshold = round(
            reject_silence_s * self._sample_rate
        )

        self._state = GateState.IDLE
        self._preroll: deque[np.ndarray] = deque()
        self._preroll_sample_count = 0
        self._onset_blocks: list[np.ndarray] = []
        self._onset_samples = 0
        self._buffer: list[np.ndarray] = []
        self._verify_blocks: list[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._open_silence_samples = 0
        self._reject_silence_samples = 0

    @property
    def state(self) -> GateState:
        """Current gate state."""
        return self._state

    def reset(self) -> None:
        """Reset state, timers, and all audio buffers to IDLE."""
        self._state = GateState.IDLE
        self._preroll.clear()
        self._preroll_sample_count = 0
        self._onset_blocks.clear()
        self._onset_samples = 0
        self._buffer.clear()
        self._verify_blocks.clear()
        self._speech_samples = 0
        self._silence_samples = 0
        self._open_silence_samples = 0
        self._reject_silence_samples = 0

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
            self._buffer.append(block)
            return []
        if self._state == GateState.OPEN:
            return self._push_open(block, n_samples)
        return self._push_rejected(block, n_samples)

    def resolve(self, accepted: bool) -> list[GateEvent]:
        """Resolve an active PENDING verification as accepted or rejected."""
        if self._state != GateState.PENDING:
            return []

        if accepted:
            blocks = list(self._buffer)
            self._buffer.clear()
            self._verify_blocks.clear()
            self._speech_samples = 0
            self._silence_samples = 0
            self._open_silence_samples = 0
            self._state = GateState.OPEN
            return [Forward(blocks=blocks)] if blocks else []

        self._buffer.clear()
        self._verify_blocks.clear()
        self._speech_samples = 0
        self._silence_samples = 0
        self._reject_silence_samples = 0
        self._state = GateState.REJECTED
        return [Rejected()]

    def flush_on_release(self) -> list[GateEvent]:
        """Flush buffered utterance on push-to-talk release."""
        if self._state != GateState.VERIFYING:
            self.reset()
            return []

        if self._speech_samples >= self._min_samples:
            return [self._enter_pending()]

        self.reset()
        return []

    def _append_preroll(self, block: np.ndarray) -> None:
        self._preroll.append(block)
        self._preroll_sample_count += int(block.shape[0])
        while self._preroll_sample_count > self._preroll_samples and self._preroll:
            dropped = self._preroll.popleft()
            self._preroll_sample_count -= int(dropped.shape[0])

    def _enter_pending(self) -> Verify:
        pcm = np.concatenate(self._verify_blocks if self._verify_blocks else self._buffer)
        self._state = GateState.PENDING
        return Verify(pcm=pcm)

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

        self._buffer = list(self._preroll) + self._onset_blocks
        self._verify_blocks = list(self._onset_blocks)
        self._preroll.clear()
        self._preroll_sample_count = 0
        self._speech_samples = self._onset_samples
        self._onset_blocks.clear()
        self._onset_samples = 0
        self._silence_samples = 0
        self._state = GateState.VERIFYING

        if self._speech_samples >= self._verify_samples:
            return [self._enter_pending()]
        return []

    def _push_verifying(self, block: np.ndarray, n_samples: int) -> list[GateEvent]:
        self._buffer.append(block)
        if self._vad.is_speech(block):
            self._verify_blocks.append(block)
            self._speech_samples += n_samples
            self._silence_samples = 0
            if self._speech_samples >= self._verify_samples:
                return [self._enter_pending()]
            return []

        self._silence_samples += n_samples
        if self._silence_samples < self._end_silence_samples:
            return []

        if self._speech_samples >= self._min_samples:
            return [self._enter_pending()]

        self.reset()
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
