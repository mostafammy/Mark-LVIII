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
COS_058_VEC = np.array(
    [0.58, math.sqrt(1.0 - 0.58 * 0.58), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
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
            return COS_058_VEC.copy()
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
            store = ProfileStore(self.profile_path, "voice", "wespeaker_en_voxceleb_resnet34", EMBED_DIM)
            store.save([OWNER_VEC, OWNER_VEC, OWNER_VEC])

        self.embedder = FakeEmbedder(ready=ready)
        svc = VoiceLockService(
            embedder_factory=lambda: self.embedder,
            store_factory=lambda dim: ProfileStore(
                self.profile_path, "voice", "wespeaker_en_voxceleb_resnet34", dim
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
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        self.assertTrue(svc.enrolling)
        self.assertEqual(
            session.prompts,
            (
                "Jarvis, check my schedule and open my workspace.",
                "Jarvis, what is the weather like this afternoon?",
                "Jarvis, remind me to call home at seven tonight.",
            ),
        )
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
        for freq in (300.0, 700.0, 1100.0):
            for b in tone_blocks(3.6, freq):
                svc.feed(b, lambda _bytes: None)
            ok, _msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok)
        ok, msg = session.finish()
        self.assertFalse(ok)
        self.assertIn("Samples were too different", msg)
        self.assertFalse(self.profile_path.exists())
        session.cancel()
        svc.stop()

    def test_enrollment_success_saves_profile(self) -> None:
        svc = self._make_service(enrolled=False, ready=True, enabled=False)
        session = svc.begin_enrollment()
        for step_idx in range(3):
            self.assertEqual(session.step, step_idx)
            for b in tone_blocks(3.6, 300.0):
                svc.feed(b, lambda _bytes: None)
            ok, _msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok)
        ok, _msg = session.finish()
        self.assertTrue(ok)
        self.assertFalse(svc.enrolling)
        self.assertTrue(svc.active)
        self.assertTrue(svc.enabled)
        store = ProfileStore(self.profile_path, "voice", "wespeaker_en_voxceleb_resnet34", EMBED_DIM)
        loaded = store.load()
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded.samples), 3)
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
            {"installed", "ready", "enrolled", "enabled", "active", "sensitivity"},
        )
        self.assertTrue(st["ready"])
        self.assertTrue(st["enrolled"])
        self.assertTrue(st["enabled"])
        self.assertTrue(st["active"])
        self.assertEqual(st["sensitivity"], "balanced")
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
        for b in tone_blocks(3.6, 300.0):
            svc.feed(b, lambda _bytes: None)
        ok, _msg = session.capture_step(timeout_s=1.0)
        self.assertTrue(ok)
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
                self.assertAlmostEqual(float(kwargs["waveform"][0]), 0.5, places=4)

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

        fake_resp = MagicMock()
        fake_resp.__enter__ = MagicMock(return_value=fake_resp)
        fake_resp.__exit__ = MagicMock(return_value=False)
        fake_resp.iter_content.return_value = [b"x" * 600_000, b"y" * 600_000]

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "models" / "voice" / "wespeaker.onnx"
            with (
                patch.object(speaker_engine, "MODEL_PATH", target),
                patch.object(speaker_engine, "is_installed", return_value=True),
                patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
                patch("requests.get", return_value=fake_resp),
            ):
                ok, msg = speaker_engine.install_and_download(logger=lambda _m: None)
                self.assertTrue(ok, msg)
                self.assertTrue(target.is_file())
                self.assertFalse(target.with_suffix(".onnx.part").exists())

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


if __name__ == "__main__":
    unittest.main()
