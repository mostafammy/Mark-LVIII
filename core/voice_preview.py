"""Synthesize and play short sample clips when auditioning Assistant Voices."""
from __future__ import annotations

import io
import re
import threading
import wave
from typing import Callable

import numpy as np
import sounddevice as sd

from core import audio_devices, gemini
from memory.config_manager import get_output_device

_MAX_CACHE = 20
_CHUNK_FRAMES = 2400  # ~100 ms at 24 kHz so cancellation responds promptly
_RATE_RE = re.compile(r"rate=(\d+)", re.I)

_lock = threading.Lock()
_gen = 0
_active_stop: threading.Event | None = None
_cache: dict[tuple[str, str], tuple[np.ndarray, int]] = {}


def sample_text(voice: str, assistant_name: str = "") -> str:
    """Short audition line for `voice`, using `assistant_name` when provided."""
    name = (assistant_name or "").strip()
    if name:
        return f"Hello. I am {name}, testing the {voice} voice."
    return f"Hello. This is {voice}, ready when you are."


def decode_audio(data: bytes, mime_type: str = "audio/wav") -> tuple[np.ndarray, int]:
    """Decode WAV, raw L16/PCM, or compressed audio bytes to mono float32 PCM."""
    low = (mime_type or "").lower()
    if "wav" in low or data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if width == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        return arr, rate

    if "l16" in low or "pcm" in low:
        m = _RATE_RE.search(low)
        rate = int(m.group(1)) if m else 24000
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        return arr, rate

    import miniaudio

    decoded = miniaudio.decode(
        data,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
    )
    return np.array(decoded.samples, dtype=np.float32), int(decoded.sample_rate)


def stop_preview() -> None:
    """Cancel any in-flight voice preview synthesis or playback."""
    global _gen, _active_stop
    with _lock:
        _gen += 1
        if _active_stop is not None:
            _active_stop.set()
            _active_stop = None


def _is_current(gen: int, stop_ev: threading.Event) -> bool:
    if stop_ev.is_set():
        return False
    with _lock:
        return _gen == gen


def _open_output_stream(rate: int):
    spk_name = get_output_device()
    spk_dev = audio_devices.resolve(spk_name, "output") if spk_name else None
    try:
        st = sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=spk_dev,
        )
        st.start()
        return st
    except Exception:
        if spk_dev is None:
            raise
        st = sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=None,
        )
        st.start()
        return st


def _play_samples(
    samples: np.ndarray,
    rate: int,
    gen: int,
    stop_ev: threading.Event,
) -> None:
    if not _is_current(gen, stop_ev) or len(samples) == 0:
        return
    stream = _open_output_stream(rate)
    try:
        for i in range(0, len(samples), _CHUNK_FRAMES):
            if not _is_current(gen, stop_ev):
                break
            stream.write(samples[i : i + _CHUNK_FRAMES])
    finally:
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass


def preview_voice(
    voice: str,
    assistant_name: str = "",
    on_error: Callable[[str], None] | None = None,
) -> int:
    """Synthesize (if uncached) and play a sample clip for `voice` asynchronously.

    Supersedes any active preview so rapid clicks never overlap.
    """
    global _gen, _active_stop
    text = sample_text(voice, assistant_name)
    stop_ev = threading.Event()
    with _lock:
        _gen += 1
        gen = _gen
        if _active_stop is not None:
            _active_stop.set()
        _active_stop = stop_ev
        cached = _cache.get((voice, text))

    def _worker() -> None:
        try:
            item = cached
            if item is None:
                raw = gemini.tts_audio(text, voice)
                if not _is_current(gen, stop_ev):
                    return
                if raw is None:
                    if on_error:
                        on_error(f"Could not preview voice '{voice}' (no TTS audio available).")
                    return
                item = decode_audio(raw[0], raw[1])
                with _lock:
                    if len(_cache) >= _MAX_CACHE:
                        _cache.pop(next(iter(_cache)))
                    _cache[(voice, text)] = item
            samples, rate = item
            _play_samples(samples, rate, gen, stop_ev)
        except Exception as e:
            if _is_current(gen, stop_ev) and on_error:
                on_error(f"Voice preview failed for '{voice}': {e}")

    threading.Thread(
        target=_worker,
        daemon=True,
        name=f"voice-preview-{voice.lower()}",
    ).start()
    return gen
