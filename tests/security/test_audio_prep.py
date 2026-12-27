"""Tests for pure numpy DSP audio preprocessing and clip quality gates."""

from __future__ import annotations

import unittest

import numpy as np

from core.security.audio_prep import (
    ClipQuality,
    measure_clip_quality,
    preprocess_pcm,
    trim_boundaries,
)

_SR = 16000


def _sine(freq_hz: float, duration_s: float, amp: float, sample_rate: int = _SR) -> np.ndarray:
    t = np.arange(round(duration_s * sample_rate), dtype=np.float64) / float(sample_rate)
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


def _tone_mag(samples: np.ndarray, freq_hz: float, sample_rate: int = _SR) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64)))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / float(sample_rate))
    idx = int(np.argmin(np.abs(freqs - freq_hz)))
    return float(spectrum[idx])


class AudioPrepTests(unittest.TestCase):
    def test_preprocess_removes_dc_and_attenuates_low_frequency_rumble(self) -> None:
        dc = 0.25 * 32768.0
        rumble = _sine(50.0, 1.0, 0.35 * 32768.0)
        speech = _sine(500.0, 1.0, 0.25 * 32768.0)
        pcm_i16 = np.round(dc + rumble + speech).astype(np.int16)

        out = preprocess_pcm(pcm_i16, sample_rate=_SR)

        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.size, pcm_i16.size)
        self.assertTrue(np.all(out >= -1.0) and np.all(out <= 1.0))
        self.assertLess(abs(float(np.mean(out))), 1e-4)

        in_f32 = pcm_i16.astype(np.float64) / 32768.0
        in_50 = _tone_mag(in_f32, 50.0)
        out_50 = _tone_mag(out, 50.0)
        attenuation_db = 20.0 * np.log10(in_50 / max(out_50, 1e-12))
        self.assertGreater(attenuation_db, 15.0)

        in_500 = _tone_mag(in_f32, 500.0)
        out_500 = _tone_mag(out, 500.0)
        speech_delta_db = abs(20.0 * np.log10(max(out_500, 1e-12) / in_500))
        self.assertLess(speech_delta_db, 1.0)

    def test_trim_boundaries_strips_leading_and_trailing_silence(self) -> None:
        silence = np.zeros(round(0.5 * _SR), dtype=np.float32)
        tone = _sine(440.0, 0.8, 0.3).astype(np.float32)
        clip = np.concatenate([silence, tone, silence])

        trimmed = trim_boundaries(clip, sample_rate=_SR)
        kept_s = trimmed.size / float(_SR)

        self.assertGreaterEqual(kept_s, 0.84)
        self.assertLessEqual(kept_s, 0.92)
        self.assertGreater(float(np.sqrt(np.mean(trimmed * trimmed))), 0.15)

    def test_plosive_spike_does_not_wipe_speech_or_slice_interior(self) -> None:
        lead_sil = np.zeros(round(0.2 * _SR), dtype=np.float32)
        tone_a = _sine(440.0, 0.4, 0.15).astype(np.float32)
        dip = _sine(440.0, 0.1, 0.001).astype(np.float32)
        spike = _sine(200.0, 0.02, 1.0).astype(np.float32)
        tone_b = _sine(440.0, 0.4, 0.15).astype(np.float32)
        trail_sil = np.zeros(round(0.2 * _SR), dtype=np.float32)
        clip = np.concatenate([lead_sil, tone_a, dip, spike, tone_b, trail_sil])

        trimmed = trim_boundaries(clip, sample_rate=_SR)
        kept_s = trimmed.size / float(_SR)

        self.assertGreaterEqual(kept_s, 0.9)
        # The interior quiet dip must remain intact as part of one contiguous slice.
        dip_start_in_trimmed = (lead_sil.size + tone_a.size) - (
            round(0.2 * _SR) - round(0.04 * _SR)
        )
        expected_dip = trimmed[dip_start_in_trimmed : dip_start_in_trimmed + dip.size]
        self.assertEqual(expected_dip.size, dip.size)
        self.assertTrue(np.allclose(expected_dip, dip, atol=1e-6))

    def test_trim_boundaries_keeps_short_clip_above_min_keep_floor(self) -> None:
        short_tone = _sine(440.0, 0.25, 0.2).astype(np.float32)
        kept_short = trim_boundaries(short_tone, sample_rate=_SR, min_keep_s=0.35)
        self.assertEqual(kept_short.size, short_tone.size)

        # Longer clip whose active core + pads would be < 0.35 s must not be truncated below floor.
        sil = np.zeros(round(0.45 * _SR), dtype=np.float32)
        chirp = _sine(440.0, 0.12, 0.25).astype(np.float32)
        padded = np.concatenate([sil, chirp, sil])
        kept_padded = trim_boundaries(padded, sample_rate=_SR, min_keep_s=0.35)
        self.assertGreaterEqual(kept_padded.size, round(0.35 * _SR))
        self.assertEqual(kept_padded.size, padded.size)

    def test_measure_clip_quality_rejects_quiet_clipped_and_noisy_clips(self) -> None:
        silence = np.zeros(round(0.4 * _SR), dtype=np.int16)

        quiet = np.concatenate([silence, np.round(_sine(440.0, 1.2, 100.0)).astype(np.int16)])
        q_quiet = measure_clip_quality(quiet, sample_rate=_SR)
        self.assertIsInstance(q_quiet, ClipQuality)
        self.assertFalse(q_quiet.ok)
        self.assertLess(q_quiet.speech_rms, 250.0)
        self.assertTrue(len(q_quiet.reason) > 0)

        clipped_tone = np.clip(np.round(_sine(440.0, 1.2, 60000.0)), -32768, 32767).astype(
            np.int16
        )
        clipped = np.concatenate([silence, clipped_tone])
        q_clipped = measure_clip_quality(clipped, sample_rate=_SR)
        self.assertFalse(q_clipped.ok)
        self.assertGreater(q_clipped.clipped_ratio, 0.01)
        self.assertIn("clip", q_clipped.reason.lower())

        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1200.0, size=round(1.6 * _SR))
        speech = np.concatenate([np.zeros(round(0.4 * _SR)), _sine(440.0, 1.2, 2200.0)])
        noisy = np.clip(np.round(noise + speech), -32768, 32767).astype(np.int16)
        q_noisy = measure_clip_quality(noisy, sample_rate=_SR)
        self.assertFalse(q_noisy.ok)
        self.assertLess(q_noisy.snr_db, 8.0)
        self.assertIn("noise", q_noisy.reason.lower())

    def test_measure_clip_quality_accepts_clean_speech(self) -> None:
        rng = np.random.default_rng(7)
        bg = rng.normal(0.0, 30.0, size=round(2.0 * _SR))
        speech = np.concatenate(
            [
                np.zeros(round(0.4 * _SR)),
                _sine(440.0, 1.3, 4000.0),
                np.zeros(round(0.3 * _SR)),
            ]
        )
        clean = np.clip(np.round(bg + speech), -32768, 32767).astype(np.int16)

        q = measure_clip_quality(clean, sample_rate=_SR)

        self.assertTrue(q.ok)
        self.assertEqual(q.reason, "")
        self.assertAlmostEqual(q.duration_s, 2.0, places=2)
        self.assertGreaterEqual(q.speech_rms, 250.0)
        self.assertLessEqual(q.clipped_ratio, 0.01)
        self.assertGreaterEqual(q.snr_db, 8.0)

    def test_handles_empty_and_2d_mono_inputs(self) -> None:
        empty = np.array([], dtype=np.int16)
        self.assertEqual(preprocess_pcm(empty, _SR).size, 0)
        self.assertEqual(trim_boundaries(empty.astype(np.float32), _SR).size, 0)
        q_empty = measure_clip_quality(empty, _SR)
        self.assertFalse(q_empty.ok)
        self.assertEqual(q_empty.duration_s, 0.0)

        mono_2d = np.round(_sine(440.0, 0.5, 3000.0)).astype(np.int16).reshape(-1, 1)
        pre_2d = preprocess_pcm(mono_2d, _SR)
        self.assertEqual(pre_2d.ndim, 1)
        self.assertEqual(pre_2d.size, mono_2d.shape[0])
        trim_2d = trim_boundaries(pre_2d.reshape(-1, 1), _SR)
        self.assertEqual(trim_2d.ndim, 1)


if __name__ == "__main__":
    unittest.main()
