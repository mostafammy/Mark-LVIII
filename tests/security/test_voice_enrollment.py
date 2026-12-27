"""Tests for 5-step bilingual voice enrollment specs and EnrollmentSession."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.security.profile_store import ProfileStore
from core.security.speaker_engine import MODEL_ID
from core.security.vad import AdaptiveEnergyVad
from core.security.voice_lock_service import VoiceLockService
from tests.security.fakes import FakeClock

SAMPLE_RATE = 16000
BLOCK_SIZE = 512
EMBED_DIM = 8

BASE_VEC = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _vec_with_cosine(cos_val: float) -> np.ndarray:
    """Return a unit vector with exact cosine similarity `cos_val` to `BASE_VEC`."""
    sin_val = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
    return np.array([cos_val, sin_val, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _silence_blocks(seconds: float) -> list[np.ndarray]:
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    return [np.zeros(BLOCK_SIZE, dtype=np.int16) for _ in range(n_blocks)]


def _tone_blocks(seconds: float, freq_hz: float = 300.0, amplitude: int = 8000) -> list[np.ndarray]:
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    total = n_blocks * BLOCK_SIZE
    t = np.arange(total, dtype=np.float64) / SAMPLE_RATE
    samples = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.int16)
    return [samples[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]


def _noise_blocks(seconds: float, sigma: float = 4000.0, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    n_blocks = max(1, math.ceil(seconds * SAMPLE_RATE / BLOCK_SIZE))
    out: list[np.ndarray] = []
    for _ in range(n_blocks):
        blk = np.clip(rng.normal(0.0, sigma, size=BLOCK_SIZE), -32767, 32767).astype(np.int16)
        out.append(blk)
    return out


class _ScriptedEmbedder:
    """SpeakerEmbedder returning pre-queued vectors for deterministic consistency tests."""

    def __init__(self, vectors: list[np.ndarray | None], dim: int = EMBED_DIM) -> None:
        self._vectors = list(vectors)
        self.dim = dim
        self.calls = 0

    def ready(self) -> bool:
        return True

    def embed(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray | None:
        self.calls += 1
        if not self._vectors:
            return BASE_VEC.copy()
        vec = self._vectors.pop(0)
        return None if vec is None else vec.copy()


def _energy_vad_factory() -> AdaptiveEnergyVad:
    return AdaptiveEnergyVad(
        sample_rate=SAMPLE_RATE,
        floor_init=220.0,
        ratio=2.6,
        min_rms=180.0,
    )


class VoiceEnrollmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.profile_path = Path(self._tmp.name) / "owner_voice.json"
        self.clock = FakeClock(0.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_service(self, embedder: _ScriptedEmbedder) -> VoiceLockService:
        return VoiceLockService(
            embedder_factory=lambda: embedder,
            store_factory=lambda dim: ProfileStore(self.profile_path, "voice", MODEL_ID, dim),
            log=lambda _m: None,
            clock=self.clock,
            sample_rate=SAMPLE_RATE,
        )

    def _feed_valid_speech(self, svc: VoiceLockService, speech_s: float = 2.2) -> None:
        for blk in _silence_blocks(0.5) + _tone_blocks(speech_s, 300.0, amplitude=8000):
            svc.feed(blk, lambda _b: None)

    def test_enroll_steps_has_five_prompts_with_short_and_bilingual_specs(self) -> None:
        from core.security.voice_enrollment import ENROLL_PROMPTS, ENROLL_STEPS

        self.assertEqual(len(ENROLL_STEPS), 5)
        self.assertEqual(ENROLL_PROMPTS, tuple(s.prompt for s in ENROLL_STEPS))
        self.assertEqual(
            ENROLL_PROMPTS,
            (
                "Check my calendar for tomorrow and show any morning meetings.",
                "What is the weather like outside, and do I need a jacket tonight?",
                "Open the browser, search for nearby coffee shops, and read the top result.",
                "Hey Jarvis, stop. Jarvis, wake up and listen closely.",
                "Speak naturally in Arabic for two seconds (e.g. «يا جارفيس، إيه الأخبار النهاردة وشوفلي جدول بكره») — or read: Jarvis, remind me to take a break at five o'clock.",
            ),
        )
        self.assertEqual(ENROLL_STEPS[0].min_consistency, 0.0)
        self.assertEqual(ENROLL_STEPS[1].min_consistency, 0.55)
        self.assertEqual(ENROLL_STEPS[2].min_consistency, 0.55)
        self.assertEqual(ENROLL_STEPS[3].min_consistency, 0.55)
        self.assertEqual(ENROLL_STEPS[3].target_speech_s, 1.5)
        self.assertEqual(ENROLL_STEPS[4].min_consistency, 0.42)
        self.assertTrue(ENROLL_STEPS[4].optional_bilingual)
        self.assertFalse(any(s.optional_bilingual for s in ENROLL_STEPS[:4]))

    def test_capture_step_rejects_poor_quality_without_losing_prior_steps(self) -> None:
        from core.security.voice_enrollment import EnrollmentSession

        embedder = _ScriptedEmbedder([BASE_VEC, BASE_VEC])
        svc = self._make_service(embedder)
        try:
            session = EnrollmentSession(
                svc, SAMPLE_RATE, vad_factory=_energy_vad_factory
            )
            svc._session = session

            # Step 1 succeeds.
            self._feed_valid_speech(svc)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)
            self.assertEqual(session.step, 1)
            calls_after_step1 = embedder.calls

            # Clipped audio fails quality gate before embedding and keeps step 1.
            for blk in _silence_blocks(0.5) + _tone_blocks(2.2, 300.0, amplitude=32767):
                svc.feed(blk, lambda _b: None)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertFalse(ok)
            self.assertIn("clip", msg.lower())
            self.assertEqual(session.step, 1)
            self.assertEqual(embedder.calls, calls_after_step1)

            # Continuous loud noise without quieter floor fails SNR gate and keeps step 1.
            for blk in _noise_blocks(2.3, sigma=3000.0):
                svc.feed(blk, lambda _b: None)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertFalse(ok)
            self.assertIn("noise", msg.lower())
            self.assertEqual(session.step, 1)
            self.assertEqual(embedder.calls, calls_after_step1)
            session.cancel()
        finally:
            svc.stop()

    def test_capture_step_enforces_055_english_and_042_bilingual_consistency(self) -> None:
        from core.security.voice_enrollment import EnrollmentSession

        embedder = _ScriptedEmbedder(
            [
                BASE_VEC,                # Step 1 accepted
                _vec_with_cosine(0.45),  # Step 2 rejected (< 0.55)
                BASE_VEC,                # Step 2 retry accepted
                BASE_VEC,                # Step 3 accepted
                BASE_VEC,                # Step 4 accepted
                _vec_with_cosine(0.25),  # Step 5 rejected (< 0.42)
                _vec_with_cosine(0.45),  # Step 5 retry accepted (>= 0.42)
            ]
        )
        svc = self._make_service(embedder)
        try:
            session = EnrollmentSession(
                svc, SAMPLE_RATE, vad_factory=_energy_vad_factory
            )
            svc._session = session

            # Step 1 passes.
            self._feed_valid_speech(svc)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)
            self.assertEqual(session.step, 1)

            # Step 2 rejects cosine 0.45 while preserving step 1.
            self._feed_valid_speech(svc)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertFalse(ok)
            self.assertIn("0.45", msg)
            self.assertIn("0.55", msg)
            self.assertEqual(session.step, 1)

            # Steps 2, 3, 4 succeed (step 4 targets 1.5 s).
            for target_s in (2.2, 2.2, 1.7):
                self._feed_valid_speech(svc, speech_s=target_s)
                ok, msg = session.capture_step(timeout_s=1.0)
                self.assertTrue(ok, msg)
            self.assertEqual(session.step, 4)

            # Step 5 rejects imposter cosine 0.25 while preserving steps 1-4.
            self._feed_valid_speech(svc)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertFalse(ok)
            self.assertIn("0.25", msg)
            self.assertIn("0.42", msg)
            self.assertEqual(session.step, 4)

            # Step 5 accepts Arabic phonetic shift cosine 0.45.
            self._feed_valid_speech(svc)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)
            self.assertEqual(session.step, 5)
            session.cancel()
        finally:
            svc.stop()

    def test_finish_requires_all_five_samples(self) -> None:
        from core.security.voice_enrollment import EnrollmentSession

        embedder = _ScriptedEmbedder([BASE_VEC] * 5)
        svc = self._make_service(embedder)
        try:
            session = EnrollmentSession(
                svc, SAMPLE_RATE, vad_factory=_energy_vad_factory
            )
            svc._session = session

            for target_s in (2.2, 2.2, 2.2, 1.7):
                self._feed_valid_speech(svc, speech_s=target_s)
                ok, msg = session.capture_step(timeout_s=1.0)
                self.assertTrue(ok, msg)

            self.assertEqual(session.step, 4)
            ok, msg = session.finish()
            self.assertFalse(ok)
            self.assertIn("5", msg)
            self.assertFalse(self.profile_path.exists())

            self._feed_valid_speech(svc, speech_s=2.2)
            ok, msg = session.capture_step(timeout_s=1.0)
            self.assertTrue(ok, msg)

            ok, msg = session.finish()
            self.assertTrue(ok, msg)
            loaded = ProfileStore(self.profile_path, "voice", MODEL_ID, EMBED_DIM).load()
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded.samples), 5)
        finally:
            svc.stop()


if __name__ == "__main__":
    unittest.main()
