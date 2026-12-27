"""Tests for EnergyVad and VoiceGate per-utterance verification state machine."""

from __future__ import annotations

import math
import unittest

import numpy as np

from core.security.voice_gate import (
    EnergyVad,
    Forward,
    GateConfig,
    GateState,
    Rejected,
    Verify,
    VerifyOutcome,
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
        self.gate = VoiceGate(
            vad=self.vad,
            sample_rate=SAMPLE_RATE,
            onset_s=0.16,
            verify_s=1.0,
            min_s=0.5,
            end_silence_s=0.4,
            open_silence_s=1.2,
            reject_silence_s=0.8,
        )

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

    def test_verify_emits_contiguous_speech_span_preserving_short_dips(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.8,),
                end_silence_s=0.35,
            ),
        )
        part1 = speech(0.4)
        dip = silence(0.15)
        part2 = speech(0.45)

        events = _feed(gate, part1 + dip + part2)
        verifies = [e for e in events if isinstance(e, Verify)]
        self.assertEqual(len(verifies), 1)
        expected_min_samples = sum(len(b) for b in part1 + dip)
        self.assertGreater(len(verifies[0].pcm), expected_min_samples)
        # Verify the silent dip is intact in the emitted contiguous PCM span.
        dip_start = sum(len(b) for b in part1)
        dip_len = sum(len(b) for b in dip)
        dip_slice = verifies[0].pcm[dip_start : dip_start + dip_len]
        self.assertEqual(int(np.max(np.abs(dip_slice))), 0)

    def test_progressive_defer_keeps_buffering_until_accept(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.75, 1.35, 2.00),
            ),
        )
        preroll = silence(0.32)
        first = speech(0.8)
        second = speech(0.65)

        _feed(gate, preroll)
        ev0 = _feed(gate, first)
        verifies0 = [e for e in ev0 if isinstance(e, Verify)]
        self.assertEqual(len(verifies0), 1)
        self.assertEqual(verifies0[0].checkpoint_idx, 0)
        self.assertFalse(verifies0[0].final)
        self.assertGreaterEqual(verifies0[0].speech_s, 0.75)
        self.assertEqual(gate.state, GateState.PENDING)

        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [])
        self.assertEqual(gate.state, GateState.VERIFYING)

        ev1 = _feed(gate, second)
        verifies1 = [e for e in ev1 if isinstance(e, Verify)]
        self.assertEqual(len(verifies1), 1)
        self.assertEqual(verifies1[0].checkpoint_idx, 1)
        self.assertFalse(verifies1[0].final)
        self.assertGreater(len(verifies1[0].pcm), len(verifies0[0].pcm))

        resolved = gate.resolve(VerifyOutcome.ACCEPT)
        self.assertEqual(gate.state, GateState.OPEN)
        self.assertEqual(len(resolved), 1)
        self.assertIsInstance(resolved[0], Forward)
        expected_forward = preroll + first + second
        self.assertEqual(len(resolved[0].blocks), len(expected_forward))
        for got, exp in zip(resolved[0].blocks, expected_forward):
            self.assertTrue(np.array_equal(got, exp))

    def test_progressive_defer_on_final_checkpoint_becomes_reject(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.75, 1.35, 2.00),
            ),
        )
        ev0 = _feed(gate, speech(0.8))
        self.assertEqual(len([e for e in ev0 if isinstance(e, Verify)]), 1)
        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [])

        ev1 = _feed(gate, speech(0.65))
        self.assertEqual(len([e for e in ev1 if isinstance(e, Verify)]), 1)
        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [])

        ev2 = _feed(gate, speech(0.7))
        verifies2 = [e for e in ev2 if isinstance(e, Verify)]
        self.assertEqual(len(verifies2), 1)
        self.assertEqual(verifies2[0].checkpoint_idx, 2)
        self.assertTrue(verifies2[0].final)

        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [Rejected()])
        self.assertEqual(gate.state, GateState.REJECTED)

    def test_hard_reject_at_first_checkpoint_drops_immediately(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.75, 1.35, 2.00),
            ),
        )
        ev0 = _feed(gate, speech(0.8))
        verifies0 = [e for e in ev0 if isinstance(e, Verify)]
        self.assertEqual(len(verifies0), 1)
        self.assertEqual(verifies0[0].checkpoint_idx, 0)
        self.assertFalse(verifies0[0].final)

        self.assertEqual(gate.resolve(VerifyOutcome.REJECT), [Rejected()])
        self.assertEqual(gate.state, GateState.REJECTED)
        self.assertEqual(_feed(gate, speech(1.0)), [])
        self.assertEqual(gate.state, GateState.REJECTED)

    def test_end_silence_and_ptt_release_emit_final_verify(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.75, 1.35, 2.00),
                min_s=0.45,
                end_silence_s=0.35,
            ),
        )
        ev_end = _feed(gate, speech(0.55) + silence(0.4))
        verifies_end = [e for e in ev_end if isinstance(e, Verify)]
        self.assertEqual(len(verifies_end), 1)
        self.assertTrue(verifies_end[0].final)
        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [Rejected()])
        self.assertEqual(gate.state, GateState.REJECTED)

        gate.reset()
        _feed(gate, speech(0.55))
        ev_ptt = gate.flush_on_release()
        verifies_ptt = [e for e in ev_ptt if isinstance(e, Verify)]
        self.assertEqual(len(verifies_ptt), 1)
        self.assertTrue(verifies_ptt[0].final)
        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [Rejected()])
        self.assertEqual(gate.state, GateState.REJECTED)

    def test_reset_calls_vad_reset(self) -> None:
        class SpyVad:
            def __init__(self) -> None:
                self.reset_calls = 0

            def is_speech(self, block: np.ndarray) -> bool:
                return False

            def reset(self) -> None:
                self.reset_calls += 1

        spy = SpyVad()
        gate = VoiceGate(vad=spy, sample_rate=SAMPLE_RATE)
        gate.reset()
        self.assertEqual(spy.reset_calls, 1)
        gate.open_now()
        self.assertEqual(spy.reset_calls, 2)

    def test_pending_gap_overflow_clears_speech_span_preserving_contiguity(self) -> None:
        gate = VoiceGate(
            vad=EnergyVad(sample_rate=SAMPLE_RATE),
            config=GateConfig(
                sample_rate=SAMPLE_RATE,
                verify_checkpoints_s=(0.75, 1.35, 2.00),
                max_buffer_s=1.0,
                end_silence_s=0.35,
            ),
        )
        old_speech = speech(0.8, amplitude=9000)
        long_silence = silence(1.2)
        new_speech = speech(0.65, amplitude=5000)

        ev0 = _feed(gate, old_speech)
        self.assertEqual(len([e for e in ev0 if isinstance(e, Verify)]), 1)
        self.assertEqual(gate.state, GateState.PENDING)

        self.assertEqual(_feed(gate, long_silence), [])
        self.assertEqual(gate.resolve(VerifyOutcome.DEFER), [])
        self.assertEqual(gate.state, GateState.VERIFYING)

        ev1 = _feed(gate, new_speech)
        verifies1 = [e for e in ev1 if isinstance(e, Verify)]
        self.assertEqual(len(verifies1), 1)
        pcm = verifies1[0].pcm
        self.assertLessEqual(int(np.max(np.abs(pcm))), 5000)

        full_stream = np.concatenate(old_speech + long_silence + new_speech)
        silence_end = len(old_speech + long_silence) * BLOCK_SIZE
        matches_contiguous_slice = any(
            np.array_equal(pcm, full_stream[end - len(pcm) : end])
            for end in range(silence_end + BLOCK_SIZE, len(full_stream) + 1, BLOCK_SIZE)
        )
        self.assertTrue(
            matches_contiguous_slice,
            "Verify.pcm must be a strictly contiguous slice of the input stream",
        )


if __name__ == "__main__":
    unittest.main()
