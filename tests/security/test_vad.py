"""Tests for VadDetector port, SileroVad, AdaptiveEnergyVad, and create_vad."""

from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.security import speaker_engine
from core.security.ports import VadDetector
from core.security.vad import AdaptiveEnergyVad, SileroVad, create_vad
from core.security.voice_gate import EnergyVad

SAMPLE_RATE = 16000


def _sine_block(n_samples: int, rms_target: float, freq_hz: float = 440.0) -> np.ndarray:
    """Generate an int16 sine wave block with the requested RMS amplitude."""
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    amp = rms_target * math.sqrt(2.0)
    return np.round(amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.int16)


class _FakeSherpaVad:
    """Minimal stateful stand-in for sherpa_onnx.VoiceActivityDetector."""

    def __init__(self, config: object, buffer_size_in_seconds: float = 60.0) -> None:
        self.config = config
        self.buffer_size_in_seconds = buffer_size_in_seconds
        self.accepted_chunks: list[np.ndarray] = []
        self.speech_sequence: list[bool] = []
        self.segments: list[int] = []
        self.pop_count = 0
        self.reset_count = 0
        self._speech_detected = False

    def accept_waveform(self, samples: np.ndarray) -> None:
        self.accepted_chunks.append(np.array(samples, copy=True))
        if self.speech_sequence:
            self._speech_detected = bool(self.speech_sequence.pop(0))

    def is_speech_detected(self) -> bool:
        return self._speech_detected

    def empty(self) -> bool:
        return len(self.segments) == 0

    def pop(self) -> None:
        if not self.segments:
            raise RuntimeError("pop() called on empty VAD queue")
        self.segments.pop(0)
        self.pop_count += 1

    def reset(self) -> None:
        self._speech_detected = False
        self.segments.clear()
        self.reset_count += 1


def _make_fake_sherpa_module() -> tuple[ModuleType, list[_FakeSherpaVad]]:
    created: list[_FakeSherpaVad] = []
    mod = ModuleType("sherpa_onnx")

    def _silero_cfg(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    def _vad_cfg(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(**kwargs)

    def _make_vad(config: object, buffer_size_in_seconds: float = 60.0) -> _FakeSherpaVad:
        inst = _FakeSherpaVad(config, buffer_size_in_seconds=buffer_size_in_seconds)
        created.append(inst)
        return inst

    mod.SileroVadModelConfig = _silero_cfg  # type: ignore[attr-defined]
    mod.VadModelConfig = _vad_cfg  # type: ignore[attr-defined]
    mod.VoiceActivityDetector = _make_vad  # type: ignore[attr-defined]
    return mod, created


class VadTests(unittest.TestCase):
    def test_silero_vad_chunks_1024_blocks_into_512_windows_and_drains(self) -> None:
        fake_mod, created = _make_fake_sherpa_module()
        with patch.dict(sys.modules, {"sherpa_onnx": fake_mod}):
            vad = SileroVad("/tmp/silero_vad.onnx", sample_rate=SAMPLE_RATE)

        self.assertIsInstance(vad, VadDetector)
        self.assertEqual(len(created), 1)
        backend = created[0]
        backend.speech_sequence = [True, False]
        backend.segments = [1, 2]

        block = _sine_block(1024, rms_target=1000.0)
        self.assertTrue(vad.is_speech(block))
        self.assertEqual(len(backend.accepted_chunks), 2)
        for chunk in backend.accepted_chunks:
            self.assertEqual(len(chunk), 512)
            self.assertEqual(chunk.dtype, np.float32)
        self.assertTrue(backend.empty())
        self.assertEqual(backend.pop_count, 2)

        # Partial window stays buffered until reset clears it.
        self.assertFalse(vad.is_speech(_sine_block(256, rms_target=1000.0)))
        self.assertEqual(len(backend.accepted_chunks), 2)

        vad.reset()
        self.assertEqual(backend.reset_count, 1)
        self.assertFalse(vad.is_speech(_sine_block(256, rms_target=1000.0)))
        self.assertEqual(len(backend.accepted_chunks), 2)

    def test_adaptive_energy_vad_soft_speech_does_not_poison_floor(self) -> None:
        vad = AdaptiveEnergyVad(sample_rate=SAMPLE_RATE)
        self.assertIsInstance(vad, VadDetector)
        initial_floor = vad.noise_floor

        soft_block = _sine_block(512, rms_target=450.0)
        for _ in range(20):
            vad.is_speech(soft_block)
            self.assertLessEqual(vad.noise_floor, vad.max_floor)

        self.assertLess(vad.noise_floor - initial_floor, 60.0)

        # Soft conversational speech above the unpoisoned threshold still detects cleanly.
        conv_soft = _sine_block(512, rms_target=720.0)
        self.assertTrue(vad.is_speech(conv_soft))

        # High-energy sub-threshold noise cannot push noise_floor past max_floor (900.0).
        high_vad = AdaptiveEnergyVad(sample_rate=SAMPLE_RATE, floor_init=850.0, alpha_up=0.5)
        loud_sub = _sine_block(512, rms_target=1500.0)
        for _ in range(20):
            high_vad.is_speech(loud_sub)
        self.assertLessEqual(high_vad.noise_floor, 900.0)

    def test_adaptive_energy_vad_removes_dc_offset_and_resets(self) -> None:
        vad = AdaptiveEnergyVad(sample_rate=SAMPLE_RATE)
        dc_block = np.full(512, 5000, dtype=np.int16)
        self.assertFalse(vad.is_speech(dc_block))

        # Lower floor with silence, then verify reset restores floor_init.
        silent = np.zeros(512, dtype=np.int16)
        for _ in range(10):
            vad.is_speech(silent)
        self.assertLess(vad.noise_floor, 220.0)

        vad.reset()
        self.assertEqual(vad.noise_floor, 220.0)

    def test_create_vad_falls_back_to_adaptive_energy_when_model_missing(self) -> None:
        with patch.object(speaker_engine, "is_vad_ready", return_value=False, create=True):
            vad = create_vad(sample_rate=SAMPLE_RATE, model_path="/tmp/missing.onnx")
        self.assertIsInstance(vad, AdaptiveEnergyVad)

    def test_create_vad_returns_silero_when_ready(self) -> None:
        fake_mod, created = _make_fake_sherpa_module()
        with (
            patch.dict(sys.modules, {"sherpa_onnx": fake_mod}),
            patch.object(speaker_engine, "is_vad_ready", return_value=True, create=True),
            patch.object(speaker_engine, "VAD_MODEL_PATH", "/tmp/silero_vad.onnx", create=True),
        ):
            vad = create_vad(sample_rate=SAMPLE_RATE)
        self.assertIsInstance(vad, SileroVad)
        self.assertEqual(len(created), 1)

    def test_create_vad_falls_back_when_silero_init_raises(self) -> None:
        with (
            patch.object(speaker_engine, "is_vad_ready", return_value=True, create=True),
            patch.object(speaker_engine, "VAD_MODEL_PATH", "/tmp/corrupt.onnx", create=True),
            patch("core.security.vad.SileroVad", side_effect=RuntimeError("bad onnx")),
            patch("builtins.print") as mock_print,
        ):
            vad = create_vad(sample_rate=SAMPLE_RATE)
        self.assertIsInstance(vad, AdaptiveEnergyVad)
        mock_print.assert_called_once()
        msg = str(mock_print.call_args[0][0])
        self.assertIn("[Security]", msg)
        self.assertIn("AdaptiveEnergyVad", msg)
        self.assertIn("bad onnx", msg)

    def test_energy_vad_alias_supports_legacy_ema_alpha(self) -> None:
        self.assertIs(EnergyVad, AdaptiveEnergyVad)
        vad = EnergyVad(sample_rate=SAMPLE_RATE, floor_init=300.0, ratio=3.0, min_rms=200.0, ema_alpha=0.05)
        self.assertIsInstance(vad, VadDetector)
        self.assertFalse(vad.is_speech(np.zeros(512, dtype=np.int16)))
        self.assertAlmostEqual(vad.noise_floor, 285.0)


if __name__ == "__main__":
    unittest.main()
