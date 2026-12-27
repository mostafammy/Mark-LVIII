"""Tests for speaker_engine, VoiceLockService, config_manager voice-lock flags, and WakeWordDetector verify."""

from __future__ import annotations

import math
import queue
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from core import wake_word
from core.security import speaker_engine
from core.security.profile_store import ProfileStore
from core.security.sensitivity import Sensitivity
from memory import config_manager
from tests.security.fakes import FakeClock

SAMPLE_RATE = 16000
BLOCK_SIZE = 512
EMBED_DIM = 8

OWNER_VEC = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
STRANGER_VEC = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
ORTHO_2_VEC = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
ORTHO_3_VEC = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
COS_050_VEC = np.array(
    [0.50, math.sqrt(1.0 - 0.50 * 0.50), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
COS_038_VEC = np.array(
    [0.38, math.sqrt(1.0 - 0.38 * 0.38), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
COS_043_VEC = np.array(
    [0.43, 0.0, 0.0, math.sqrt(1.0 - 0.43 * 0.43), 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)
COS_040_GUEST_VEC = np.array(
    [0.0, 0.40, math.sqrt(1.0 - 0.40 * 0.40), 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float32,
)


def tone_blocks(seconds: float, freq_hz: float, amplitude: int = 8000) -> list[np.ndarray]:
    """Generate 512-sample int16 PCM blocks with a pure sine wave at `freq_hz`."""
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    total = n_blocks * BLOCK_SIZE
    t = np.arange(total, dtype=np.float64) / SAMPLE_RATE
    samples = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.int16)
    return [samples[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]


def silence_blocks(seconds: float) -> list[np.ndarray]:
    """Generate zero-filled int16 512-sample blocks."""
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    return [np.zeros(BLOCK_SIZE, dtype=np.int16) for _ in range(n_blocks)]


class FakeEmbedder:
    """Deterministic SpeakerEmbedder test double classifying clips by peak frequency."""

    def __init__(self, ready: bool = True, dim: int = EMBED_DIM) -> None:
        self._ready = ready
        self.dim = dim
        self.calls = 0

    def ready(self) -> bool:
        return self._ready

    def embed(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray | None:
        self.calls += 1
        if not self._ready or pcm is None or pcm.size == 0:
            return None
        arr = np.asarray(pcm, dtype=np.float64).reshape(-1)
        spec = np.abs(np.fft.rfft(arr))
        if spec.size <= 1:
            return None
        freqs = np.fft.rfftfreq(arr.size, d=1.0 / sample_rate)
        peak = float(freqs[int(np.argmax(spec[1:]) + 1)])
        if abs(peak - 300.0) < 80.0:
            return OWNER_VEC.copy()
        if abs(peak - 700.0) < 80.0:
            return STRANGER_VEC.copy()
        if abs(peak - 1100.0) < 80.0:
            return ORTHO_2_VEC.copy()
        if abs(peak - 1500.0) < 80.0:
            return ORTHO_3_VEC.copy()
        if abs(peak - 1900.0) < 80.0:
            return COS_050_VEC.copy()
        if abs(peak - 2300.0) < 80.0:
            return COS_038_VEC.copy()
        if abs(peak - 2700.0) < 80.0:
            return COS_043_VEC.copy()
        if abs(peak - 3100.0) < 80.0:
            return COS_040_GUEST_VEC.copy()
        return OWNER_VEC.copy()


class VoiceLockServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.profile_path = Path(self._tmp.name) / "owner_voice.json"
        self.clock = FakeClock(0.0)
        self.logs: list[str] = []
        self.cfg_state: dict = {}

        def fake_load_api_keys() -> dict:
            return dict(self.cfg_state)

        def fake_save_enabled(val: bool) -> None:
            self.cfg_state["voice_lock_enabled"] = bool(val)

        def fake_save_sensitivity(val: str) -> None:
            self.cfg_state["voice_lock_sensitivity"] = Sensitivity.parse(val).value

        self._patches = [
            patch.object(config_manager, "load_api_keys", side_effect=fake_load_api_keys),
            patch.object(config_manager, "save_voice_lock_enabled", side_effect=fake_save_enabled),
            patch.object(
                config_manager, "save_voice_lock_sensitivity", side_effect=fake_save_sensitivity
            ),
            patch.object(speaker_engine, "is_vad_ready", return_value=False),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _make_service(
        self,
        *,
        enrolled: bool = True,
        ready: bool = True,
        enabled: bool = True,
        sensitivity: str = "balanced",
    ):
        from core.security.voice_lock_service import VoiceLockService

        self.cfg_state["voice_lock_enabled"] = enabled
        self.cfg_state["voice_lock_sensitivity"] = sensitivity
        if enrolled:
            store = ProfileStore(self.profile_path, "voice", speaker_engine.MODEL_ID, EMBED_DIM)
            store.save([OWNER_VEC, OWNER_VEC, OWNER_VEC])

        self.embedder = FakeEmbedder(ready=ready)
        svc = VoiceLockService(
            embedder_factory=lambda: self.embedder,
            store_factory=lambda dim: ProfileStore(
                self.profile_path, "voice", speaker_engine.MODEL_ID, dim
            ),
            log=self.logs.append,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
        )
        return svc

    def test_no_top_level_sherpa_onnx_import(self) -> None:
        from core.security import speaker_engine, voice_lock_service

        self.assertNotIn("sherpa_onnx", vars(speaker_engine))
        self.assertNotIn("sherpa_onnx", vars(voice_lock_service))

    def test_owner_speech_is_emitted(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(1.2, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        total_bytes = sum(len(chunk) for chunk in emitted)
        self.assertGreaterEqual(total_bytes, int(1.0 * SAMPLE_RATE) * 2)
        svc.stop()

    def test_stranger_speech_is_never_emitted(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(2.0, 700.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        self.assertTrue(any("Voice not recognized" in msg for msg in self.logs))
        svc.stop()

    def test_short_owner_word_dropped(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(0.4, 300.0) + silence_blocks(0.6):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        svc.stop()

    def test_unready_embedder_fails_closed(self) -> None:
        svc = self._make_service(enrolled=True, ready=False, enabled=True)
        self.assertTrue(svc.active)
        self.assertFalse(svc.enabled)
        emitted: list[bytes] = []
        for b in tone_blocks(1.5, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        repair_logs = [m for m in self.logs if "model is missing" in m]
        self.assertEqual(len(repair_logs), 1)
        svc.stop()

    def test_enrollment_session_suppresses_emit(self) -> None:
        from core.security.voice_lock_service import ENROLL_PROMPTS

        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        self.assertTrue(svc.enrolling)
        self.assertEqual(len(session.prompts), 5)
        self.assertEqual(session.prompts, ENROLL_PROMPTS)
        emitted: list[bytes] = []
        for b in tone_blocks(3.0, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        session.cancel()
        self.assertFalse(svc.enrolling)
        svc.stop()

    def test_enrollment_consistency_check(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        for b in silence_blocks(0.5) + tone_blocks(2.2, 300.0):
            svc.feed(b, lambda _bytes: None)
        ok, msg = session.capture_step(timeout_s=1.0)
        self.assertTrue(ok, msg)
        self.assertEqual(session.step, 1)

        # Outlier on step 2 is rejected immediately without wiping step 1.
        for b in silence_blocks(0.5) + tone_blocks(2.2, 700.0):
            svc.feed(b, lambda _bytes: None)
        ok, msg = session.capture_step(timeout_s=1.0)
        self.assertFalse(ok)
        self.assertIn("match", msg.lower())
        self.assertEqual(session.step, 1)
        self.assertFalse(self.profile_path.exists())
        session.cancel()
        svc.stop()

    def test_enrollment_success_saves_profile(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        for step_idx in range(5):
            self.assertEqual(session.step, step_idx)
            speech_s = 1.7 if step_idx == 3 else 2.2
            for b in silence_blocks(0.5) + tone_blocks(speech_s, 300.0):
                svc.feed(b, lambda _bytes: None)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)
        ok, msg = session.finish()
        self.assertTrue(ok, msg)
        self.assertFalse(svc.enrolling)
        self.assertTrue(svc.active)
        self.assertTrue(svc.enabled)
        store = ProfileStore(self.profile_path, "voice", speaker_engine.MODEL_ID, EMBED_DIM)
        loaded = store.load()
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded.samples), 5)
        svc.stop()

    def test_verify_clip_threshold_by_sensitivity(self) -> None:
        svc = self._make_service(enrolled=True, ready=True, enabled=True, sensitivity="balanced")
        clip = np.concatenate(tone_blocks(1.0, 1900.0))
        self.assertTrue(svc.verify_clip(clip))
        svc.set_sensitivity(Sensitivity.STRICT)
        self.assertFalse(svc.verify_clip(clip))
        svc.stop()

    def test_wake_verify_rejects_stranger(self) -> None:
        detected = []
        logs: list[str] = []
        det = wake_word.WakeWordDetector(
            on_detect=lambda: detected.append(True),
            logger=logs.append,
            verify=lambda _pcm: False,
        )
        stub_model = MagicMock()
        stub_model.predict.return_value = {"hey_jarvis": 0.9}
        det._model = stub_model
        det._running = True
        det._queue.put(np.ones(1280, dtype=np.int16) * 2000)
        det._queue.put(None)
        det._loop()
        self.assertEqual(detected, [])
        self.assertTrue(any("staying asleep" in msg for msg in logs))

    def test_clear_profile_disables_voice_lock(self) -> None:
        svc = self._make_service(enrolled=True, ready=True, enabled=True)
        self.assertTrue(svc.active)
        self.assertTrue(svc.clear_profile())
        self.assertFalse(svc.active)
        self.assertFalse(svc.enabled)
        self.assertFalse(self.profile_path.exists())
        svc.stop()

    def test_status_returns_expected_keys(self) -> None:
        svc = self._make_service(enrolled=True, ready=True, enabled=True)
        st = svc.status()
        self.assertEqual(
            set(st.keys()),
            {
                "installed",
                "ready",
                "enrolled",
                "enabled",
                "active",
                "sensitivity",
                "vad_ready",
                "vad_kind",
                "needs_model_upgrade",
            },
        )
        self.assertTrue(st["ready"])
        self.assertTrue(st["enrolled"])
        self.assertTrue(st["enabled"])
        self.assertTrue(st["active"])
        self.assertEqual(st["sensitivity"], "balanced")
        self.assertIn(st["vad_kind"], ("silero", "energy"))
        svc.stop()

    def test_stranger_log_throttled_at_5s(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(1.2, 700.0) + silence_blocks(1.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("Voice not recognized" in m for m in self.logs), 1)

        self.clock.advance(2.0)
        for b in tone_blocks(1.2, 700.0) + silence_blocks(1.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("Voice not recognized" in m for m in self.logs), 1)

        self.clock.advance(3.5)
        for b in tone_blocks(1.2, 700.0) + silence_blocks(1.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("Voice not recognized" in m for m in self.logs), 2)
        self.assertEqual(emitted, [])
        svc.stop()

    def test_missing_model_log_throttled_at_60s(self) -> None:
        svc = self._make_service(enrolled=True, ready=False, enabled=True)
        emitted: list[bytes] = []
        for b in tone_blocks(0.5, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("model is missing" in m for m in self.logs), 1)

        self.clock.advance(30.0)
        for b in tone_blocks(0.5, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("model is missing" in m for m in self.logs), 1)

        self.clock.advance(31.0)
        for b in tone_blocks(0.5, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(sum("model is missing" in m for m in self.logs), 2)
        self.assertEqual(emitted, [])
        svc.stop()

    def test_open_after_wake_forwards_short_speech(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        svc.open_after_wake()
        for b in tone_blocks(0.3, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertGreater(sum(len(c) for c in emitted), 0)
        svc.stop()

    def test_ptt_released_verifies_short_clip(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(0.6, 300.0):
            svc.feed(b, emitted.append)
        svc.ptt_released()
        svc._drain()
        self.assertGreaterEqual(sum(len(c) for c in emitted), int(0.6 * SAMPLE_RATE) * 2)
        svc.stop()

    def test_feed_copies_caller_buffer(self) -> None:
        svc = self._make_service()
        svc.open_after_wake()
        emitted: list[bytes] = []
        block = tone_blocks(0.04, 300.0)[0]
        expected = block.tobytes()
        svc.feed(block, emitted.append)
        block[:] = 0  # mutate caller's view immediately
        svc._drain()
        self.assertEqual(b"".join(emitted), expected)
        svc.stop()

    def test_wake_verify_accepts_owner(self) -> None:
        svc = self._make_service(enrolled=True, ready=True, enabled=True)
        detected: list[bool] = []
        det = wake_word.WakeWordDetector(
            on_detect=lambda: detected.append(True),
            logger=self.logs.append,
            verify=svc.verify_clip,
        )
        stub_model = MagicMock()
        stub_model.predict.return_value = {"hey_jarvis": 0.9}
        det._model = stub_model
        det._running = True
        for b in tone_blocks(1.0, 300.0):
            det._queue.put(b)
        det._queue.put(None)
        det._loop()
        self.assertEqual(detected, [True])
        svc.stop()

    def test_gap_1_2s_resets_open_gate(self) -> None:
        from core.security.voice_gate import GateState

        svc = self._make_service()
        emitted: list[bytes] = []
        svc.open_after_wake()
        for b in tone_blocks(0.2, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(svc._gate.state, GateState.OPEN)
        before_gap = len(emitted)
        self.assertGreater(before_gap, 0)

        # Short gap (<1.2s) keeps gate OPEN.
        self.clock.advance(0.5)
        for b in tone_blocks(0.1, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertGreater(len(emitted), before_gap)

        # Long gap (>=1.2s) resets OPEN -> IDLE so stranger speech is blocked.
        self.clock.advance(1.2)
        after_short = len(emitted)
        for b in tone_blocks(1.2, 700.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(len(emitted), after_short)
        self.assertEqual(svc._gate.state, GateState.REJECTED)
        svc.stop()

    def test_reset_gate_closes_open_gate(self) -> None:
        from core.security.voice_gate import GateState

        svc = self._make_service()
        svc.open_after_wake()
        svc._drain()
        self.assertEqual(svc._gate.state, GateState.OPEN)

        svc.reset_gate()
        svc._drain()
        self.assertEqual(svc._gate.state, GateState.IDLE)
        svc.stop()

    def test_ptt_released_on_done_callback(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        results: list[bool] = []

        # Owner 0.6s -> accepted=True
        for b in tone_blocks(0.6, 300.0):
            svc.feed(b, emitted.append)
        svc.ptt_released(on_done=results.append)
        svc._drain()
        self.assertEqual(results, [True])
        self.assertGreater(len(emitted), 0)

        # Stranger 0.6s -> accepted=False
        emitted.clear()
        for b in tone_blocks(0.6, 700.0):
            svc.feed(b, emitted.append)
        svc.ptt_released(on_done=results.append)
        svc._drain()
        self.assertEqual(results, [True, False])
        self.assertEqual(emitted, [])

        # Short 0.2s clip -> dropped -> accepted=False
        for b in tone_blocks(0.2, 300.0):
            svc.feed(b, emitted.append)
        svc.ptt_released(on_done=results.append)
        svc._drain()
        self.assertEqual(results, [True, False, False])
        svc.stop()

        # Unready embedder -> accepted=False
        svc_unready = self._make_service(enrolled=True, ready=False, enabled=True)
        unready_results: list[bool] = []
        svc_unready.ptt_released(on_done=unready_results.append)
        svc_unready._drain()
        self.assertEqual(unready_results, [False])
        svc_unready.stop()

    def test_missing_profile_log_differs_from_missing_model(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=True)
        emitted: list[bytes] = []
        for b in tone_blocks(0.5, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        self.assertTrue(any("no voice profile is enrolled" in m for m in self.logs), self.logs)
        self.assertFalse(any("model is missing" in m for m in self.logs), self.logs)
        svc.stop()

    def test_enrollment_flush_input_clears_stale_blocks(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        for b in tone_blocks(3.6, 300.0):
            svc.feed(b, lambda _bytes: None)
        session.flush_input()
        ok, _msg = session.capture_step(timeout_s=0.05)
        self.assertFalse(ok)
        for b in silence_blocks(0.5) + tone_blocks(2.2, 300.0):
            svc.feed(b, lambda _bytes: None)
        ok, _msg = session.capture_step(timeout_s=1.0)
        self.assertTrue(ok)
        session.cancel()
        svc.stop()

    def test_enrollment_uses_fallback_mic_when_feed_absent(self) -> None:
        from core.security.voice_lock_service import VoiceLockService

        self.cfg_state["voice_lock_enabled"] = False
        embedder = FakeEmbedder(ready=True)
        closed = []

        class FakeStream:
            def __init__(self, on_block) -> None:
                self._stop = False
                self._thread = __import__("threading").Thread(
                    target=self._run, args=(on_block,), daemon=True
                )
                self._thread.start()

            def _run(self, on_block) -> None:
                for b in silence_blocks(0.5) + tone_blocks(2.2, 300.0):
                    if self._stop:
                        break
                    on_block(b.reshape(-1, 1))

            def stop(self) -> None:
                self._stop = True

            def close(self) -> None:
                self._stop = True
                closed.append(True)

        opened = []

        def mic_factory(_sr: int, on_block):
            opened.append(True)
            return FakeStream(on_block)

        svc = VoiceLockService(
            embedder_factory=lambda: embedder,
            store_factory=lambda dim: ProfileStore(
                self.profile_path, "voice", speaker_engine.MODEL_ID, dim
            ),
            log=self.logs.append,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
            mic_stream_factory=mic_factory,
        )
        session = svc.begin_enrollment()
        ok, msg = session.capture_step(timeout_s=2.0)
        self.assertTrue(ok, msg)
        self.assertEqual(len(opened), 1)
        session.cancel()
        self.assertEqual(len(closed), 1)
        svc.stop()

    def test_enrollment_skips_fallback_mic_when_feed_active(self) -> None:
        from core.security.voice_lock_service import VoiceLockService

        self.cfg_state["voice_lock_enabled"] = False
        embedder = FakeEmbedder(ready=True)
        opened = []

        def mic_factory(_sr: int, _on_block):
            opened.append(True)
            return MagicMock()

        svc = VoiceLockService(
            embedder_factory=lambda: embedder,
            store_factory=lambda dim: ProfileStore(
                self.profile_path, "voice", speaker_engine.MODEL_ID, dim
            ),
            log=self.logs.append,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
            mic_stream_factory=mic_factory,
        )
        session = svc.begin_enrollment()
        for b in silence_blocks(0.5) + tone_blocks(2.2, 300.0):
            svc.feed(b, lambda _bytes: None)
        ok, msg = session.capture_step(timeout_s=1.0)
        self.assertTrue(ok, msg)
        self.assertEqual(opened, [])
        session.cancel()
        svc.stop()

    def test_enrollment_reports_mic_error_and_silence_distinctly(self) -> None:
        from core.security.voice_lock_service import VoiceLockService

        self.cfg_state["voice_lock_enabled"] = False
        embedder = FakeEmbedder(ready=True)

        # 1. No blocks delivered and no fallback factory -> clear no-audio error
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        ok, msg = session.capture_step(timeout_s=0.05)
        self.assertFalse(ok)
        self.assertIn("No microphone audio", msg)
        session.cancel()
        svc.stop()

        # 2. All-zero blocks delivered -> clear silent-mic permission/mute error
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        for b in silence_blocks(0.5):
            svc.feed(b, lambda _bytes: None)
        ok, msg = session.capture_step(timeout_s=0.1)
        self.assertFalse(ok)
        self.assertIn("silence", msg.lower())
        session.cancel()
        svc.stop()

        # 3. Fallback mic raises -> reports Microphone unavailable
        def failing_mic(_sr: int, _on_block):
            raise RuntimeError("permission denied")

        svc = VoiceLockService(
            embedder_factory=lambda: embedder,
            store_factory=lambda dim: ProfileStore(
                self.profile_path, "voice", speaker_engine.MODEL_ID, dim
            ),
            log=self.logs.append,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
            mic_stream_factory=failing_mic,
        )
        session = svc.begin_enrollment()
        ok, msg = session.capture_step(timeout_s=1.0)
        self.assertFalse(ok)
        self.assertIn("Microphone unavailable", msg)
        self.assertIn("permission denied", msg)
        session.cancel()
        svc.stop()

    def test_enrollment_captures_normal_speech_with_ambient_noise_and_pauses(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        rng = np.random.default_rng(42)
        # 1.5s ambient room noise (~500 RMS) followed by 2.1s of moderate speech
        # (~1500 RMS) with 150ms inter-word pauses.
        for _ in range(int(1.5 * SAMPLE_RATE / BLOCK_SIZE)):
            noise = rng.normal(0.0, 500.0, size=BLOCK_SIZE).astype(np.int16)
            svc.feed(noise, lambda _bytes: None)
        for _ in range(3):
            for b in tone_blocks(0.7, 300.0, amplitude=2100):
                svc.feed(b, lambda _bytes: None)
            for _ in range(int(0.15 * SAMPLE_RATE / BLOCK_SIZE)):
                pause = rng.normal(0.0, 450.0, size=BLOCK_SIZE).astype(np.int16)
                svc.feed(pause, lambda _bytes: None)
        ok, msg = session.capture_step(timeout_s=1.0)
        self.assertTrue(ok, msg)
        session.cancel()
        svc.stop()

    def test_feed_after_stop_is_ignored(self) -> None:
        svc = self._make_service()
        svc.stop()
        emitted: list[bytes] = []
        for b in tone_blocks(0.2, 300.0):
            svc.feed(b, emitted.append)
        self.assertTrue(svc._queue.empty())
        self.assertEqual(emitted, [])

    def test_forward_coalesces_buffered_blocks(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        # 0.85s triggers verification at 0.75s (24+ blocks -> coalesced into 16384-byte chunks).
        for b in tone_blocks(0.85, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        total_bytes = sum(len(c) for c in emitted)
        self.assertGreaterEqual(total_bytes, int(0.75 * SAMPLE_RATE) * 2)
        self.assertEqual(len(emitted[0]), 16384)
        self.assertLessEqual(len(emitted), 5)
        svc.stop()

    def test_reject_log_includes_score_and_threshold(self) -> None:
        svc = self._make_service()
        emitted: list[bytes] = []
        for b in tone_blocks(1.0, 700.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        self.assertTrue(
            any("score " in m and "<" in m for m in self.logs),
            f"Expected score/threshold in reject log, got: {self.logs}",
        )
        svc.stop()

    def test_warmup_loads_extractor_only_when_enabled(self) -> None:
        import time

        svc_off = self._make_service(enabled=False)
        loaded_off = []
        svc_off._get_embedder()._load_extractor = lambda: loaded_off.append(True)  # type: ignore[attr-defined]
        svc_off.warmup()
        time.sleep(0.05)
        self.assertEqual(loaded_off, [])
        svc_off.stop()

        svc_on = self._make_service(enabled=True)
        loaded_on = []
        done = __import__("threading").Event()

        def _fake_load() -> None:
            loaded_on.append(True)
            done.set()

        svc_on._get_embedder()._load_extractor = _fake_load  # type: ignore[attr-defined]
        svc_on.warmup()
        self.assertTrue(done.wait(timeout=1.0))
        self.assertEqual(loaded_on, [True])
        svc_on.stop()

    def test_progressive_defer_then_accept_forwards_full_utterance(self) -> None:
        from core.security.voice_gate import Verify, VerifyOutcome

        svc = self._make_service(sensitivity="balanced")
        # Return borderline score (0.38, between hard_reject=0.26 and accept=0.46) at
        # checkpoint 0, then owner score (1.0) at checkpoint 1.
        scores = [COS_038_VEC, OWNER_VEC]
        svc._get_embedder().embed = lambda _pcm, _sr: scores.pop(0)  # type: ignore[attr-defined]

        emitted: list[bytes] = []
        for b in tone_blocks(1.45, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        total_bytes = sum(len(c) for c in emitted)
        self.assertGreaterEqual(total_bytes, int(1.35 * SAMPLE_RATE) * 2)
        self.assertEqual(scores, [])

        # Confirm direct _evaluate_verify returns DEFER on non-final borderline clip.
        ev = Verify(
            pcm=np.concatenate(tone_blocks(0.75, 300.0)),
            speech_s=0.75,
            checkpoint_idx=0,
            final=False,
        )
        svc._get_embedder().embed = lambda _pcm, _sr: COS_038_VEC  # type: ignore[attr-defined]
        outcome, match, score, _thr, _second, _idx = svc._evaluate_verify(ev)
        self.assertEqual(outcome, VerifyOutcome.DEFER)
        self.assertIsNone(match)
        self.assertAlmostEqual(score, 0.38, places=4)
        svc.stop()

    def test_reset_gate_keep_lease_preserves_short_backchannel_but_sleep_revokes(self) -> None:
        svc = self._make_service(sensitivity="balanced")
        emitted: list[bytes] = []

        # Full owner utterance grants conversational lease.
        for b in tone_blocks(0.9, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertGreater(len(emitted), 0)

        # reset_gate(keep_lease=True) (e.g. JARVIS starts speaking) keeps lease active.
        svc.reset_gate(keep_lease=True)
        svc._drain()
        emitted.clear()

        # Short owner backchannel (0.6 s < 0.85 s, cosine 0.43 >= lease_short 0.39) passes.
        for b in tone_blocks(0.6, 2700.0) + silence_blocks(0.45):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertGreater(len(emitted), 0)

        # Default reset_gate() (sleep/lock) revokes the lease.
        svc.reset_gate()
        svc._drain()
        emitted.clear()

        # Same short backchannel (cosine 0.43 < accept 0.46) is now rejected.
        for b in tone_blocks(0.6, 2700.0) + silence_blocks(0.45):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        svc.stop()

    def test_verify_wake_clip_uses_wake_threshold(self) -> None:
        svc = self._make_service(sensitivity="balanced")
        # BALANCED: wake=0.42, accept=0.46.
        clip_043 = np.concatenate(tone_blocks(0.8, 2700.0))
        clip_038 = np.concatenate(tone_blocks(0.8, 2300.0))

        self.assertTrue(svc.verify_wake_clip(clip_043))
        # Wake pass below accept threshold does not grant a full lease.
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))
        self.assertFalse(svc.verify_wake_clip(clip_038))
        # Full accept score grants lease.
        self.assertTrue(svc.verify_wake_clip(np.concatenate(tone_blocks(0.8, 300.0))))
        self.assertIsNotNone(svc._lease.active_speaker(self.clock.now()))
        svc.stop()

    def test_legacy_model_upgrade_status_and_debug_telemetry(self) -> None:
        svc = self._make_service(enrolled=True, ready=True, enabled=True)
        with (
            patch.object(speaker_engine, "has_legacy_model", return_value=True),
            patch.object(speaker_engine, "is_vad_ready", return_value=False),
        ):
            st = svc.status()
            self.assertTrue(st["needs_model_upgrade"])
            self.assertFalse(st["vad_ready"])
            self.assertEqual(st["vad_kind"], "energy")

        self.cfg_state["voice_lock_debug"] = True
        with patch.object(config_manager, "get_voice_lock_debug", return_value=True):
            emitted: list[bytes] = []
            for b in silence_blocks(0.35) + tone_blocks(0.9, 300.0):
                svc.feed(b, emitted.append)
            svc._drain()
        telemetry_logs = [m for m in self.logs if "telemetry" in m.lower()]
        self.assertEqual(len(telemetry_logs), 1)
        line = telemetry_logs[0]
        for token in (
            "dur_raw=",
            "dur_trim=",
            "speech=",
            "ckpt=",
            "final=",
            "snr=",
            "score=",
            "second=",
            "sample=",
            "thr=",
            "lease=",
            "vad=",
            "decision=",
        ):
            self.assertIn(token, line)
        svc.stop()


class MultiPersonVoiceLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clock = FakeClock(1_700_000_000.0)
        self.person_store = __import__(
            "core.security.person_store", fromlist=["PersonStore"]
        ).PersonStore(
            self.root / "security_profiles.json",
            face_model_id="sface_test",
            face_dim=4,
            voice_model_id=speaker_engine.MODEL_ID,
            voice_dim=EMBED_DIM,
            clock=self.clock,
        )
        from core.security.identity import IdentityContext
        self.identity_ctx = IdentityContext()
        self.cfg_state: dict = {"voice_lock_enabled": False, "voice_lock_sensitivity": "balanced"}
        self.speaker_events: list = []
        self._patches = [
            patch.object(config_manager, "load_api_keys", side_effect=lambda: dict(self.cfg_state)),
            patch.object(config_manager, "save_voice_lock_enabled", side_effect=lambda v: self.cfg_state.__setitem__("voice_lock_enabled", bool(v))),
            patch.object(config_manager, "save_voice_lock_sensitivity", side_effect=lambda v: self.cfg_state.__setitem__("voice_lock_sensitivity", v)),
            patch.object(speaker_engine, "is_vad_ready", return_value=False),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _make(self, *, enabled: bool = False):
        from core.security.voice_lock_service import VoiceLockService
        self.cfg_state["voice_lock_enabled"] = enabled
        return VoiceLockService(
            embedder_factory=lambda: FakeEmbedder(ready=True),
            store_factory=lambda dim: ProfileStore(
                self.root / "owner_voice.json", "voice", speaker_engine.MODEL_ID, dim
            ),
            log=lambda _m: None,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
            person_store=self.person_store,
            identity_ctx=self.identity_ctx,
            on_speaker_change=self.speaker_events.append,
        )

    def test_identify_clip_matches_guest_and_sets_speaker_context(self) -> None:
        from core.security.person_store import Role
        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)
        clip = np.concatenate(tone_blocks(1.0, 700.0))
        self.assertTrue(svc.verify_clip(clip))
        self.assertEqual(self.identity_ctx.speaker().person_id, alex.person_id)
        self.assertEqual(self.speaker_events[-1].name, "Alex")
        svc.stop()

    def test_reset_gate_clears_active_speaker(self) -> None:
        from core.security.person_store import Role
        self.person_store.set_voice("owner", [OWNER_VEC])
        svc = self._make(enabled=True)
        clip = np.concatenate(tone_blocks(1.0, 300.0))
        self.assertTrue(svc.verify_clip(clip))
        self.assertIsNotNone(self.identity_ctx.speaker())
        svc.reset_gate()
        svc._drain()
        self.assertIsNone(self.identity_ctx.speaker())
        svc.stop()

    def test_enroll_guest_voice_requires_owner_voice_first(self) -> None:
        from core.security.person_store import Role
        svc = self._make(enabled=False)
        with self.assertRaises(ValueError):
            svc.begin_enrollment(person_id="alex", name="Alex", role=Role.GUEST)
        svc.stop()

    def test_enroll_guest_voice_does_not_auto_enable_voice_lock(self) -> None:
        from core.security.person_store import Role
        self.person_store.set_voice("owner", [OWNER_VEC])
        svc = self._make(enabled=False)
        session = svc.begin_enrollment(person_id="alex", name="Alex", role=Role.GUEST, notes="Coworker")
        for step_idx in range(5):
            speech_s = 1.7 if step_idx == 3 else 2.2
            for b in silence_blocks(0.5) + tone_blocks(speech_s, 700.0):
                svc.feed(b, lambda _b: None)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)
        ok, msg = session.finish()
        self.assertTrue(ok, msg)
        self.assertFalse(svc.active)
        self.assertFalse(self.cfg_state["voice_lock_enabled"])
        rec = self.person_store.get("alex")
        self.assertIsNotNone(rec.voice)
        self.assertEqual(len(rec.voice.samples), 5)
        self.assertEqual(rec.notes, "Coworker")
        svc.stop()

    def test_lease_rejects_different_speaker_and_revokes_on_stranger_face(self) -> None:
        from core.security.identity import ANONYMOUS_GUEST
        from core.security.person_store import Role

        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)

        # 1. Owner grants lease via full utterance.
        emitted: list[bytes] = []
        for b in tone_blocks(0.9, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertGreater(len(emitted), 0)

        # 2. Guest short utterance with score 0.40 (>= lease_short 0.39, < accept 0.46) is rejected.
        svc.reset_gate(keep_lease=True)
        svc._drain()
        emitted.clear()
        for b in tone_blocks(0.6, 3100.0) + silence_blocks(0.45):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])

        # 3. Re-grant owner lease, then Face Lock reports ANONYMOUS_GUEST.
        for b in tone_blocks(0.9, 300.0):
            svc.feed(b, emitted.append)
        svc._drain()
        svc.reset_gate(keep_lease=True)
        svc._drain()
        self.identity_ctx.set_viewer(ANONYMOUS_GUEST)
        emitted.clear()

        # Owner short utterance (score 0.43 >= lease_short 0.39) is rejected and revokes lease.
        for b in tone_blocks(0.6, 2700.0) + silence_blocks(0.45):
            svc.feed(b, emitted.append)
        svc._drain()
        self.assertEqual(emitted, [])
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))
        svc.stop()

    def test_ambiguous_multi_speaker_full_utterance_revokes_active_lease(self) -> None:
        from core.security.person_store import Role
        from core.security.voice_gate import Verify, VerifyOutcome

        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)

        # Grant active owner lease via unambiguous full utterance.
        clip = np.concatenate(tone_blocks(0.9, 300.0))
        outcome, match, _score, _thr, second_best, _idx = svc._evaluate_verify(
            Verify(pcm=clip, speech_s=0.9, checkpoint_idx=0, final=True)
        )
        self.assertEqual(outcome, VerifyOutcome.ACCEPT)
        self.assertEqual(match.person_id, "owner")
        self.assertIsNotNone(svc._lease.active_speaker(self.clock.now()))
        self.assertLess(second_best, 0.1)

        # Next full utterance sits nearly equidistant between owner and guest (< 0.05 margin).
        # Owner still wins (> accept 0.46), so utterance is accepted, but stale lease is revoked.
        ambiguous_vec = np.array([0.72, 0.69, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        svc._get_embedder().embed = lambda _pcm, _sr: ambiguous_vec  # type: ignore[attr-defined]
        outcome, match, score, _thr, second_best, _idx = svc._evaluate_verify(
            Verify(pcm=clip, speech_s=0.9, checkpoint_idx=0, final=True)
        )
        self.assertEqual(outcome, VerifyOutcome.ACCEPT)
        self.assertEqual(match.person_id, "owner")
        self.assertLess(score - second_best, 0.05)
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))
        svc.stop()

    def test_verify_clip_ambiguous_margin_and_rejection_revoke_active_lease(self) -> None:
        from core.security.person_store import Role

        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)

        clip = np.concatenate(tone_blocks(0.9, 300.0))
        self.assertTrue(svc.verify_clip(clip))
        self.assertIsNotNone(svc._lease.active_speaker(self.clock.now()))

        # Ambiguous margin (< 0.05) still verifies above accept, but revokes the active lease.
        ambiguous_vec = np.array([0.72, 0.69, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        orig_embed = svc._get_embedder().embed  # type: ignore[attr-defined]
        svc._get_embedder().embed = lambda _pcm, _sr: ambiguous_vec  # type: ignore[attr-defined]
        self.assertTrue(svc.verify_clip(clip))
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))

        # Re-grant lease, then verify a rejection revokes it.
        svc._get_embedder().embed = orig_embed  # type: ignore[attr-defined]
        self.assertTrue(svc.verify_clip(clip))
        self.assertIsNotNone(svc._lease.active_speaker(self.clock.now()))

        svc._get_embedder().embed = lambda _pcm, _sr: ORTHO_2_VEC.copy()  # type: ignore[attr-defined]
        self.assertFalse(svc.verify_clip(clip))
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))
        svc.stop()

    def test_verify_wake_clip_ambiguous_margin_revokes_active_lease(self) -> None:
        from core.security.person_store import Role

        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)

        clip = np.concatenate(tone_blocks(0.9, 300.0))
        self.assertTrue(svc.verify_wake_clip(clip))
        self.assertIsNotNone(svc._lease.active_speaker(self.clock.now()))

        ambiguous_vec = np.array([0.72, 0.69, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        svc._get_embedder().embed = lambda _pcm, _sr: ambiguous_vec  # type: ignore[attr-defined]
        self.assertTrue(svc.verify_wake_clip(clip))
        self.assertIsNone(svc._lease.active_speaker(self.clock.now()))
        svc.stop()

    def test_expired_guest_voice_is_rejected(self) -> None:
        from core.security.person_store import Role
        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST, expires_at=self.clock.now() + 10.0)
        self.person_store.set_voice(alex.person_id, [STRANGER_VEC], name="Alex", role=Role.GUEST)
        svc = self._make(enabled=True)
        clip = np.concatenate(tone_blocks(1.0, 700.0))
        self.assertTrue(svc.verify_clip(clip))
        self.clock.advance(11.0)
        self.assertFalse(svc.verify_clip(clip))
        svc.stop()

    def test_face_only_guest_without_voice_is_still_rejected_by_voice_lock(self) -> None:
        from core.security.identity import IdentityMatch
        from core.security.person_store import Role
        self.person_store.set_voice("owner", [OWNER_VEC])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.identity_ctx.set_viewer(IdentityMatch(alex.person_id, "Alex", Role.GUEST, 0.9))
        svc = self._make(enabled=True)
        clip = np.concatenate(tone_blocks(1.0, 700.0))
        self.assertFalse(svc.verify_clip(clip))
        svc.stop()


class ConfigVoiceLockTests(unittest.TestCase):
    def test_config_voice_lock_defaults(self) -> None:
        with patch.object(config_manager, "load_api_keys", return_value={}):
            self.assertFalse(config_manager.get_voice_lock_enabled())
            self.assertEqual(config_manager.get_voice_lock_sensitivity(), "balanced")

    def test_config_sensitivity_normalized_on_save(self) -> None:
        saved: dict = {}

        def capture_save(key: str, val) -> None:
            saved[key] = val

        with patch.object(config_manager, "_save_flag", side_effect=capture_save):
            config_manager.save_voice_lock_sensitivity("STRICT")
            self.assertEqual(saved["voice_lock_sensitivity"], "strict")
            config_manager.save_voice_lock_sensitivity("invalid-value")
            self.assertEqual(saved["voice_lock_sensitivity"], "balanced")


class SpeakerEngineTests(unittest.TestCase):
    def test_sherpa_embedder_converts_int16_and_normalizes(self) -> None:
        from core.security import speaker_engine

        fake_stream = MagicMock()
        fake_extractor = MagicMock()
        fake_extractor.dim = 4
        fake_extractor.create_stream.return_value = fake_stream
        fake_extractor.is_ready.return_value = True
        fake_extractor.compute.return_value = [3.0, 4.0, 0.0, 0.0]

        fake_mod = types.ModuleType("sherpa_onnx")
        fake_mod.SpeakerEmbeddingExtractorConfig = MagicMock(return_value=object())
        fake_mod.SpeakerEmbeddingExtractor = MagicMock(return_value=fake_extractor)

        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "model.onnx"
            model_file.write_bytes(b"0" * 1_100_000)

            with (
                patch.object(speaker_engine, "is_installed", return_value=True),
                patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
            ):
                emb = speaker_engine.SherpaSpeakerEmbedder(model_path=model_file)
                self.assertTrue(emb.ready())
                pcm = np.array([16384, -16384, 0, 32767], dtype=np.int16)
                vec = emb.embed(pcm, 16000)
                self.assertIsNotNone(vec)
                np.testing.assert_allclose(vec, np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32), atol=1e-5)
                _, kwargs = fake_stream.accept_waveform.call_args
                self.assertEqual(kwargs["sample_rate"], 16000)
                self.assertEqual(kwargs["waveform"].dtype, np.float32)
                self.assertAlmostEqual(float(kwargs["waveform"][0]), 0.25, places=4)

    def test_install_and_download_pip_failure_never_raises(self) -> None:
        from core.security import speaker_engine

        logs: list[str] = []
        fake_res = MagicMock(returncode=1, stderr="boom error", stdout="")
        with (
            patch.object(speaker_engine, "is_installed", return_value=False),
            patch.object(speaker_engine.paths, "pip_install_argv", return_value=["pip", "install", "sherpa-onnx"]),
            patch.object(speaker_engine.subprocess, "run", return_value=fake_res),
        ):
            ok, msg = speaker_engine.install_and_download(logger=logs.append)
        self.assertFalse(ok)
        self.assertIn("pip install failed", msg)
        self.assertTrue(any("boom error" in m for m in logs))

    def test_install_and_download_streams_and_trial_loads(self) -> None:
        from core.security import speaker_engine

        fake_extractor = MagicMock()
        fake_mod = types.ModuleType("sherpa_onnx")
        fake_mod.SpeakerEmbeddingExtractorConfig = MagicMock(return_value=object())
        fake_mod.SpeakerEmbeddingExtractor = MagicMock(return_value=fake_extractor)
        fake_mod.SileroVadModelConfig = MagicMock(return_value=object())
        fake_mod.VadModelConfig = MagicMock(return_value=object())
        fake_mod.VoiceActivityDetector = MagicMock(return_value=MagicMock())

        fake_resp = MagicMock()
        fake_resp.__enter__ = MagicMock(return_value=fake_resp)
        fake_resp.__exit__ = MagicMock(return_value=False)
        fake_resp.iter_content.return_value = [b"x" * 600_000, b"y" * 600_000]

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "voice" / "wespeaker.onnx"
            vad_target = Path(tmp) / "models" / "voice" / "silero_vad.onnx"
            with (
                patch.object(speaker_engine, "MODEL_PATH", target),
                patch.object(speaker_engine, "VAD_MODEL_PATH", vad_target),
                patch.object(speaker_engine, "is_installed", return_value=True),
                patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
                patch("requests.get", return_value=fake_resp),
            ):
                ok, msg = speaker_engine.install_and_download(logger=lambda _m: None)
                self.assertTrue(ok, msg)
                self.assertTrue(target.is_file())
                self.assertFalse(target.with_suffix(".onnx.part").exists())
                self.assertTrue(vad_target.is_file())
                self.assertFalse(vad_target.with_suffix(".onnx.part").exists())

    def test_speaker_engine_targets_resnet34_lm_and_silero_vad(self) -> None:
        from core.security import speaker_engine

        self.assertEqual(speaker_engine.MODEL_ID, "wespeaker_en_voxceleb_resnet34_LM")
        self.assertEqual(
            speaker_engine.MODEL_URL,
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
        )
        self.assertEqual(speaker_engine.MODEL_PATH.name, "wespeaker_en_voxceleb_resnet34_LM.onnx")
        self.assertEqual(speaker_engine.LEGACY_MODEL_PATH.name, "wespeaker_en_voxceleb_resnet34.onnx")
        self.assertEqual(
            speaker_engine.VAD_MODEL_URL,
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        )
        self.assertEqual(speaker_engine.VAD_MODEL_PATH.name, "silero_vad.onnx")

        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "wespeaker_en_voxceleb_resnet34.onnx"
            new_model = Path(tmp) / "wespeaker_en_voxceleb_resnet34_LM.onnx"
            with (
                patch.object(speaker_engine, "LEGACY_MODEL_PATH", legacy),
                patch.object(speaker_engine, "MODEL_PATH", new_model),
            ):
                self.assertFalse(speaker_engine.has_legacy_model())
                legacy.write_bytes(b"legacy")
                self.assertTrue(speaker_engine.has_legacy_model())
                new_model.write_bytes(b"new")
                self.assertFalse(speaker_engine.has_legacy_model())

    def test_embed_runs_preprocess_and_trim_boundaries_before_extractor(self) -> None:
        from core.security import speaker_engine

        calls: list[tuple[str, int]] = []
        fake_stream = MagicMock()
        fake_extractor = MagicMock()
        fake_extractor.dim = 4
        fake_extractor.create_stream.return_value = fake_stream
        fake_extractor.is_ready.return_value = True
        fake_extractor.compute.return_value = [1.0, 0.0, 0.0, 0.0]

        fake_mod = types.ModuleType("sherpa_onnx")
        fake_mod.SpeakerEmbeddingExtractorConfig = MagicMock(return_value=object())
        fake_mod.SpeakerEmbeddingExtractor = MagicMock(return_value=fake_extractor)

        def fake_preprocess(pcm, sample_rate=16000):
            calls.append(("preprocess", sample_rate))
            return np.full(64, 0.25, dtype=np.float32)

        def fake_trim(pcm_f32, sample_rate=16000, **kwargs):
            calls.append(("trim", sample_rate))
            return pcm_f32[:32]

        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "model.onnx"
            model_file.write_bytes(b"0" * 1_100_000)
            with (
                patch.object(speaker_engine, "is_installed", return_value=True),
                patch.object(speaker_engine, "preprocess_pcm", side_effect=fake_preprocess),
                patch.object(speaker_engine, "trim_boundaries", side_effect=fake_trim),
                patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
            ):
                emb = speaker_engine.SherpaSpeakerEmbedder(model_path=model_file)
                vec = emb.embed(np.ones(128, dtype=np.int16), 16000)

        self.assertIsNotNone(vec)
        self.assertEqual(calls, [("preprocess", 16000), ("trim", 16000)])
        _, kwargs = fake_stream.accept_waveform.call_args
        self.assertEqual(kwargs["sample_rate"], 16000)
        self.assertEqual(kwargs["waveform"].size, 32)

    def test_install_and_download_fetches_both_speaker_and_vad_models(self) -> None:
        from core.security import speaker_engine

        requested: list[tuple[str, Path, int]] = []

        def fake_download(url, target, min_bytes, label, logger, tell):
            requested.append((url, Path(target), min_bytes))
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_bytes(b"0" * min_bytes)
            return True, ""

        fake_mod = types.ModuleType("sherpa_onnx")
        fake_mod.SpeakerEmbeddingExtractorConfig = MagicMock(return_value=object())
        fake_mod.SpeakerEmbeddingExtractor = MagicMock(return_value=MagicMock())
        fake_mod.SileroVadModelConfig = MagicMock(return_value=object())
        fake_mod.VadModelConfig = MagicMock(return_value=object())
        fake_mod.VoiceActivityDetector = MagicMock(return_value=MagicMock())

        with tempfile.TemporaryDirectory() as tmp:
            speaker_target = Path(tmp) / "wespeaker_en_voxceleb_resnet34_LM.onnx"
            vad_target = Path(tmp) / "silero_vad.onnx"
            with (
                patch.object(speaker_engine, "MODEL_PATH", speaker_target),
                patch.object(speaker_engine, "VAD_MODEL_PATH", vad_target),
                patch.object(speaker_engine, "is_installed", return_value=True),
                patch.object(speaker_engine, "_download_file", side_effect=fake_download),
                patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
            ):
                ok, msg = speaker_engine.install_and_download(logger=lambda _m: None)

        self.assertTrue(ok, msg)
        self.assertEqual(
            [item[1] for item in requested],
            [speaker_target, vad_target],
        )
        self.assertEqual(requested[0][0], speaker_engine.MODEL_URL)
        self.assertEqual(requested[1][0], speaker_engine.VAD_MODEL_URL)
        self.assertEqual(requested[1][2], 200_000)
        fake_mod.SpeakerEmbeddingExtractor.assert_called_once()
        fake_mod.VoiceActivityDetector.assert_called_once()

    def test_pip_install_argv_prefers_pip_when_present(self) -> None:
        from core import paths

        with (
            patch.object(paths, "is_compiled", return_value=False),
            patch("importlib.util.find_spec", return_value=object()),
        ):
            argv = paths.pip_install_argv("sherpa-onnx")
        self.assertEqual(argv, [sys.executable, "-m", "pip", "install", "sherpa-onnx"])

    def test_pip_install_argv_falls_back_to_uv_when_pip_missing(self) -> None:
        from core import paths

        with (
            patch.object(paths, "is_compiled", return_value=False),
            patch("importlib.util.find_spec", return_value=None),
            patch("shutil.which", return_value="/path/to/uv"),
        ):
            argv = paths.pip_install_argv("sherpa-onnx")
        self.assertEqual(
            argv,
            ["/path/to/uv", "pip", "install", "--python", sys.executable, "sherpa-onnx"],
        )


class VoiceRejectedCallbackTests(unittest.TestCase):
    def test_on_voice_rejected_fires_with_cooldown(self) -> None:
        from core.security.voice_gate import Rejected
        from core.security.voice_lock_service import VoiceLockService

        clock = FakeClock(100.0)
        calls: list[tuple[float, float]] = []
        with tempfile.TemporaryDirectory() as tmp:
            svc = VoiceLockService(
                embedder_factory=lambda: FakeEmbedder(ready=True),
                store_factory=lambda dim: ProfileStore(
                    Path(tmp) / "owner_voice.json", "voice", "wespeaker_test", dim
                ),
                log=lambda _m: None,
                clock=clock,
                sample_rate=SAMPLE_RATE,
                on_voice_rejected=lambda s, t: calls.append((s, t)),
            )
            try:
                svc._last_reject_info = (0.21, 0.45)
                svc._handle_gate_events([Rejected()], None)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0], (0.21, 0.45))

                # Within 8s cooldown -> suppressed.
                clock.advance(3.0)
                svc._handle_gate_events([Rejected()], None)
                self.assertEqual(len(calls), 1)

                # After 8s cooldown -> fires again.
                clock.advance(6.0)
                svc._handle_gate_events([Rejected()], None)
                self.assertEqual(len(calls), 2)
            finally:
                svc.stop()


if __name__ == "__main__":
    unittest.main()
