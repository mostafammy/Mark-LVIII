"""Tests for EnergyVad and VoiceGate per-utterance verification state machine."""

from __future__ import annotations

import math
import unittest

import numpy as np

from core.security.voice_gate import (
    EnergyVad,
    Forward,
    GateState,
    Rejected,
    Verify,
    VoiceGate,
)

SAMPLE_RATE = 16000
BLOCK_SIZE = 512


def speech(seconds: float, amplitude: int = 8000) -> list[np.ndarray]:
    """Generate loud 440 Hz int16 512-sample blocks covering at least `seconds`."""
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    total = n_blocks * BLOCK_SIZE
    t = np.arange(total, dtype=np.float64) / SAMPLE_RATE
    samples = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    return [samples[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]


def silence(seconds: float) -> list[np.ndarray]:
    """Generate zero-filled int16 512-sample blocks covering at least `seconds`."""
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    return [np.zeros(BLOCK_SIZE, dtype=np.int16) for _ in range(n_blocks)]


def _feed(gate: VoiceGate, blocks: list[np.ndarray]) -> list[object]:
    events: list[object] = []
    for block in blocks:
        events.extend(gate.push(block))
    return events


class VoiceGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vad = EnergyVad(sample_rate=SAMPLE_RATE)
        self.gate = VoiceGate(vad=self.vad, sample_rate=SAMPLE_RATE)

    def test_silence_produces_no_events(self) -> None:
        events = _feed(self.gate, silence(3.0))
        self.assertEqual(events, [])
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_speech_onset_enters_verifying(self) -> None:
        events = _feed(self.gate, speech(0.2))
        self.assertEqual(events, [])
        self.assertEqual(self.gate.state, GateState.VERIFYING)

    def test_verify_emitted_after_one_second_speech(self) -> None:
        events = _feed(self.gate, speech(1.2))
        verifies = [ev for ev in events if isinstance(ev, Verify)]
        self.assertEqual(len(verifies), 1)
        self.assertGreaterEqual(len(verifies[0].pcm), SAMPLE_RATE)
        self.assertEqual(self.gate.state, GateState.PENDING)

    def test_short_utterance_dropped(self) -> None:
        events = _feed(self.gate, speech(0.4) + silence(0.6))
        self.assertEqual(events, [])
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_half_second_utterance_verified_at_end(self) -> None:
        events = _feed(self.gate, speech(0.6) + silence(0.5))
        verifies = [ev for ev in events if isinstance(ev, Verify)]
        forwards = [ev for ev in events if isinstance(ev, Forward)]
        self.assertEqual(len(verifies), 1)
        self.assertEqual(forwards, [])
        self.assertEqual(self.gate.state, GateState.PENDING)

    def test_accept_forwards_buffer_in_order_then_streams(self) -> None:
        preroll = silence(0.32)
        first_part = speech(1.05)
        tail_while_pending = speech(0.2)

        _feed(self.gate, preroll)
        ev1 = _feed(self.gate, first_part)
        self.assertEqual(len([e for e in ev1 if isinstance(e, Verify)]), 1)
        self.assertEqual(self.gate.state, GateState.PENDING)

        ev_pending = _feed(self.gate, tail_while_pending)
        self.assertEqual(ev_pending, [])

        ev_resolved = self.gate.resolve(True)
        self.assertEqual(self.gate.state, GateState.OPEN)
        self.assertEqual(len(ev_resolved), 1)
        self.assertIsInstance(ev_resolved[0], Forward)
        expected_buffered = preroll + first_part + tail_while_pending
        forwarded_blocks = ev_resolved[0].blocks
        self.assertEqual(len(forwarded_blocks), len(expected_buffered))
        for got, exp in zip(forwarded_blocks, expected_buffered):
            self.assertTrue(np.array_equal(got, exp))

        # Subsequent blocks stream immediately in order.
        next_block = speech(0.032)[0]
        ev_stream = self.gate.push(next_block)
        self.assertEqual(len(ev_stream), 1)
        self.assertIsInstance(ev_stream[0], Forward)
        self.assertEqual(len(ev_stream[0].blocks), 1)
        self.assertTrue(np.array_equal(ev_stream[0].blocks[0], next_block))

    def test_reject_drops_and_blocks_until_silence(self) -> None:
        _feed(self.gate, speech(1.05))
        self.assertEqual(self.gate.state, GateState.PENDING)

        ev_reject = self.gate.resolve(False)
        self.assertEqual(ev_reject, [Rejected()])
        self.assertEqual(self.gate.state, GateState.REJECTED)

        # More speech keeps it rejected and emits nothing.
        self.assertEqual(_feed(self.gate, speech(0.5)), [])
        self.assertEqual(self.gate.state, GateState.REJECTED)

        # Shorter silence than 0.8s is not enough if interrupted by speech.
        self.assertEqual(_feed(self.gate, silence(0.5)), [])
        self.assertEqual(self.gate.state, GateState.REJECTED)
        self.assertEqual(_feed(self.gate, speech(0.1)), [])
        self.assertEqual(self.gate.state, GateState.REJECTED)

        # 0.8s continuous silence returns to IDLE.
        self.assertEqual(_feed(self.gate, silence(0.8)), [])
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_open_closes_after_1_2s_silence(self) -> None:
        _feed(self.gate, speech(1.05))
        self.gate.resolve(True)
        self.assertEqual(self.gate.state, GateState.OPEN)

        _feed(self.gate, silence(1.1))
        self.assertEqual(self.gate.state, GateState.OPEN)

        _feed(self.gate, silence(0.2))
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_pending_buffers_audio_without_forwarding(self) -> None:
        ev1 = _feed(self.gate, speech(1.05))
        self.assertEqual(len([e for e in ev1 if isinstance(e, Verify)]), 1)
        self.assertEqual(self.gate.state, GateState.PENDING)

        ev2 = _feed(self.gate, speech(0.5) + silence(0.5))
        self.assertEqual(ev2, [])
        self.assertEqual(self.gate.state, GateState.PENDING)

    def test_open_now_handoff(self) -> None:
        self.gate.open_now()
        self.assertEqual(self.gate.state, GateState.OPEN)

        blocks = speech(0.3)
        events = _feed(self.gate, blocks)
        forwarded = [b for ev in events if isinstance(ev, Forward) for b in ev.blocks]
        self.assertEqual(len(forwarded), len(blocks))
        for got, exp in zip(forwarded, blocks):
            self.assertTrue(np.array_equal(got, exp))

    def test_ptt_release_short_clip_dropped(self) -> None:
        _feed(self.gate, speech(0.3))
        self.assertEqual(self.gate.state, GateState.VERIFYING)

        events = self.gate.flush_on_release()
        self.assertEqual(events, [])
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_ptt_release_long_clip_verifies(self) -> None:
        _feed(self.gate, speech(0.7))
        self.assertEqual(self.gate.state, GateState.VERIFYING)

        events = self.gate.flush_on_release()
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], Verify)
        self.assertEqual(self.gate.state, GateState.PENDING)

    def test_flush_on_release_closes_open_and_clears_rejected(self) -> None:
        self.gate.open_now()
        self.assertEqual(self.gate.state, GateState.OPEN)
        self.assertEqual(self.gate.flush_on_release(), [])
        self.assertEqual(self.gate.state, GateState.IDLE)

        _feed(self.gate, speech(1.05))
        self.gate.resolve(False)
        self.assertEqual(self.gate.state, GateState.REJECTED)
        self.assertEqual(self.gate.flush_on_release(), [])
        self.assertEqual(self.gate.state, GateState.IDLE)

    def test_verify_pcm_excludes_preroll_and_trailing_silence(self) -> None:
        preroll = silence(0.32)
        spoken = speech(0.6)
        trailing = silence(0.5)

        _feed(self.gate, preroll)
        ev = _feed(self.gate, spoken + trailing)
        verifies = [e for e in ev if isinstance(e, Verify)]
        self.assertEqual(len(verifies), 1)
        expected_speech = np.concatenate(spoken)
        self.assertTrue(np.array_equal(verifies[0].pcm, expected_speech))

        resolved = self.gate.resolve(True)
        self.assertEqual(len(resolved), 1)
        self.assertIsInstance(resolved[0], Forward)
        expected_forward = preroll + spoken + trailing
        self.assertEqual(len(resolved[0].blocks), len(expected_forward))
        for got, exp in zip(resolved[0].blocks, expected_forward):
            self.assertTrue(np.array_equal(got, exp))


if __name__ == "__main__":
    unittest.main()
