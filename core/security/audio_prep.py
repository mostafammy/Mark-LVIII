"""Pure numpy DSP audio preprocessing, boundary trimming, and clip quality gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_DEFAULT_SAMPLE_RATE = 16000
_INT16_SCALE = 32768.0
_MS_PER_SECOND = 1000.0

_HPF_LOW_HZ = 60.0
_HPF_HIGH_HZ = 90.0

_TRIM_MIN_THR = 0.004
_TRIM_PCT_Q = 85
_TRIM_PCT_MULT = 0.18

_QUALITY_FRAME_MS = 20.0
_QUALITY_SPEECH_Q = 85
_QUALITY_NOISE_Q = 15
_MIN_NOISE_FLOOR_RMS = 1.0
_MIN_SPEECH_RMS = 250.0
_MAX_CLIPPED_RATIO = 0.01
_CLIP_LEVEL = 32700
_MIN_SNR_DB = 8.0


@dataclass(frozen=True)
class ClipQuality:
    """Signal quality metrics and acceptance decision for a captured PCM clip."""

    duration_s: float
    speech_rms: float
    noise_floor_rms: float
    snr_db: float
    clipped_ratio: float
    ok: bool
    reason: str


def _to_mono_1d(pcm: np.ndarray | None) -> np.ndarray:
    """Return a 1-D mono view of `pcm`, handling None, empty, and 2-D inputs."""
    if pcm is None:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(pcm)
    if arr.size == 0:
        return np.empty(0, dtype=arr.dtype)
    if arr.ndim > 1:
        if arr.ndim == 2 and arr.shape[0] == 1 and arr.shape[1] > 1:
            arr = arr[0, :]
        else:
            arr = arr[:, 0]
    return arr.reshape(-1)


def _to_float64_unit(arr: np.ndarray) -> np.ndarray:
    """Scale integer PCM by 32768.0 or cast floating PCM to float64."""
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / _INT16_SCALE
    return arr.astype(np.float64, copy=False)


def _highpass_rfft(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply a zero-phase cosine-tapered high-pass filter between 60 Hz and 90 Hz."""
    n = samples.size
    if n < 2 or sample_rate <= 0:
        return samples
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    gain = np.ones(freqs.shape, dtype=np.float64)
    gain[freqs <= _HPF_LOW_HZ] = 0.0
    taper = (freqs > _HPF_LOW_HZ) & (freqs < _HPF_HIGH_HZ)
    if np.any(taper):
        phase = (freqs[taper] - _HPF_LOW_HZ) / (_HPF_HIGH_HZ - _HPF_LOW_HZ)
        gain[taper] = 0.5 * (1.0 - np.cos(np.pi * phase))
    return np.fft.irfft(np.fft.rfft(samples) * gain, n=n)


def preprocess_pcm(pcm: np.ndarray, sample_rate: int = _DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Return 1-D float32 PCM in [-1.0, 1.0] with DC removed and 60-90 Hz HPF applied."""
    arr = _to_mono_1d(pcm)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    samples = _to_float64_unit(arr)
    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = samples - float(np.mean(samples))
    filtered = _highpass_rfft(samples, sample_rate)
    return np.clip(filtered, -1.0, 1.0).astype(np.float32, copy=False)


def _frame_rms(samples: np.ndarray, frame_len: int) -> np.ndarray:
    """Compute RMS over non-overlapping frames of length `frame_len`."""
    n_frames = samples.size // frame_len
    if n_frames <= 0:
        return np.empty(0, dtype=np.float64)
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len).astype(
        np.float64, copy=False
    )
    return np.sqrt(np.mean(frames * frames, axis=1))


def trim_boundaries(
    pcm_f32: np.ndarray,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    *,
    frame_ms: float = 20.0,
    pad_frames: int = 2,
    min_keep_s: float = 0.35,
) -> np.ndarray:
    """Trim leading and trailing silence only, preserving interior dips as one slice."""
    arr = _to_mono_1d(pcm_f32).astype(np.float32, copy=False)
    if arr.size == 0 or sample_rate <= 0 or frame_ms <= 0.0:
        return arr
    frame_len = max(1, round(frame_ms * sample_rate / _MS_PER_SECOND))
    rms = _frame_rms(arr, frame_len)
    if rms.size < 2:
        return arr
    thr = max(_TRIM_MIN_THR, _TRIM_PCT_MULT * float(np.percentile(rms, _TRIM_PCT_Q)))
    active = np.flatnonzero(rms >= thr)
    if active.size == 0:
        return arr
    pad = max(0, int(pad_frames))
    start_frame = max(0, int(active[0]) - pad)
    end_frame = min(int(rms.size), int(active[-1]) + 1 + pad)
    start_sample = start_frame * frame_len
    end_sample = arr.size if end_frame >= rms.size else end_frame * frame_len
    if (end_sample - start_sample) < round(min_keep_s * sample_rate):
        return arr
    return arr[start_sample:end_sample]


def _quality_rejection_reason(speech_rms: float, clipped_ratio: float, snr_db: float) -> str:
    """Return a user-facing rejection reason, or empty string when all gates pass."""
    if speech_rms < _MIN_SPEECH_RMS:
        return "Clip was too quiet; please speak a little louder or closer to the mic."
    if clipped_ratio > _MAX_CLIPPED_RATIO:
        return "Audio clipped; please step back slightly or lower mic gain."
    if snr_db < _MIN_SNR_DB:
        return "Too much background noise; please try again in a quieter spot."
    return ""


def measure_clip_quality(
    pcm_i16: np.ndarray, sample_rate: int = _DEFAULT_SAMPLE_RATE
) -> ClipQuality:
    """Evaluate loudness, clipping, and SNR quality gates on int16-scale PCM."""
    arr = _to_mono_1d(pcm_i16)
    if arr.size == 0 or sample_rate <= 0:
        return ClipQuality(
            duration_s=0.0,
            speech_rms=0.0,
            noise_floor_rms=_MIN_NOISE_FLOOR_RMS,
            snr_db=0.0,
            clipped_ratio=0.0,
            ok=False,
            reason="No audio captured; please speak into the microphone.",
        )
    raw = arr.astype(np.float64, copy=False)
    clipped_ratio = float(np.mean(np.abs(raw) >= _CLIP_LEVEL))
    centered = raw - float(np.mean(raw))
    frame_len = max(1, round(_QUALITY_FRAME_MS * sample_rate / _MS_PER_SECOND))
    rms = _frame_rms(centered, frame_len)
    if rms.size == 0:
        rms = np.array([float(np.sqrt(np.mean(centered * centered)))], dtype=np.float64)
    speech_rms = float(np.percentile(rms, _QUALITY_SPEECH_Q))
    noise_floor_rms = max(_MIN_NOISE_FLOOR_RMS, float(np.percentile(rms, _QUALITY_NOISE_Q)))
    snr_db = float(20.0 * np.log10(max(speech_rms, _MIN_NOISE_FLOOR_RMS) / noise_floor_rms))
    reason = _quality_rejection_reason(speech_rms, clipped_ratio, snr_db)
    return ClipQuality(
        duration_s=float(raw.size / float(sample_rate)),
        speech_rms=speech_rms,
        noise_floor_rms=noise_floor_rms,
        snr_db=snr_db,
        clipped_ratio=clipped_ratio,
        ok=(reason == ""),
        reason=reason,
    )
