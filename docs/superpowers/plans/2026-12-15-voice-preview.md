# Voice Preview Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Play a short spoken sample in the clicked voice when selecting a voice pill in `CustomizeOverlay`, using Gemini REST TTS with in-memory caching and clean cancellation.

**Architecture:** Add a `TTS_MODELS` ladder and `tts_audio(text, voice)` helper in `core/gemini.py` reusing existing cooldown and error-classification primitives. Add a small `core/voice_preview.py` module managing `(voice, text)` audio decoding/caching, generation-guarded `sounddevice.OutputStream` chunked playback, and `stop_preview()`. Wire `CustomizeOverlay` (`gui/overlays.py`) and `MainWindow._open_customize()` (`gui/window.py`) so clicking a voice pill starts a preview and cancelling/saving/hiding stops it.

**Tech Stack:** Python 3.11, `google-genai`, `numpy`, `sounddevice`, `wave` / `miniaudio`, PyQt6, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-15-voice-preview-design.md`

## Global Constraints

- Follow `AGENTS.md`: never create or mutate Qt widgets from worker threads; route worker errors to the UI via `MainWindow._log_sig`.
- Never write `voice_name` to `config/api_keys.json` or call `on_voice_change()` during preview; only **APPLY CHANGES** persists and reconnects.
- Use only libraries already in `requirements.txt` (`google-genai`, `numpy`, `sounddevice`, `miniaudio`, stdlib `wave`, `threading`, `io`).
- Do not call global `sd.stop()`; stop preview playback via per-stream chunk checks so `main.py`'s Live audio stream is untouched.

## Review Focus

- Rapidly clicking multiple voice pills back-to-back: only the most recently clicked voice plays, and superseded synthesis results are discarded without playing.
- Closing, cancelling, saving, or replacing `CustomizeOverlay` while synthesis or playback is in progress: playback stops within ~100 ms and does not resume after the dialog closes.
- Missing Gemini API key or all TTS rungs failing/cooling: logs a concise `SYS:` message via `on_error` without raising or touching Qt from the worker thread.
- Non-WAV response payloads (`audio/L16;rate=24000` or `audio/pcm` vs `audio/wav`): decoded cleanly to `float32` mono numpy array at the right sample rate.
- Configured output device unavailable: falls back to system default output device (`device=None`) instead of failing silently.

---

### Task 1: Gemini REST TTS Helper in `core/gemini.py`

**Files:**
- Modify: `core/gemini.py`
- Test: `tests/test_voice_preview.py` (or project unittest module — verify with `.venv/bin/python -m unittest`)

**Interfaces:**
- Consumes: `core.gemini.api_key`, `core.gemini.client`, `core.gemini.usable_rungs`, `core.gemini._cool`, `core.gemini.is_key_error`, `core.gemini.is_quota_error`, `core.gemini.is_unavailable_error`, `core.gemini.is_gone_error`
- Produces:
  - `TTS_MODELS: tuple[str, ...]` in `core/gemini.py`
  - `tts_audio(text: str, voice: str, timeout_ms: int = DEFAULT_TIMEOUT_MS, key: str = "") -> tuple[bytes, str] | None` returning `(raw_audio_bytes, mime_type)` or `None` when no key or all rungs fail.

- [ ] **Step 1: Write the failing tests for `tts_audio` ladder, fallback, and error cooldowns**

Create `tests/test_voice_preview.py` with tests:
- `test_tts_audio_uses_speech_config_and_returns_bytes_and_mime`: mocks `gemini.client()`, asserts `generate_content` receives `response_modalities=["AUDIO"]` and `prebuilt_voice_config.voice_name == voice`, returns `(b"wavdata", "audio/wav")`.
- `test_tts_audio_falls_back_on_quota_and_cools_rung`: first rung raises `429 RESOURCE_EXHAUSTED`, second rung succeeds; asserts first rung cooled and second rung returned.
- `test_tts_audio_returns_none_without_key`: mocks `gemini.api_key()` to `""`, asserts `tts_audio(...) is None`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_voice_preview -v`
Expected: FAIL with `AttributeError: module 'core.gemini' has no attribute 'tts_audio'`

- [ ] **Step 3: Implement `TTS_MODELS` and `tts_audio` in `core/gemini.py`**

Add `TTS_MODELS`:
```python
TTS_MODELS = (
    "models/gemini-3.8-flash-lite-tts",
    "models/gemini-3.8-flash-tts",
    "models/gemini-3.1-flash-tts-preview",
    "models/gemini-2.5-flash-preview-tts",
    "models/gemini-2.5-pro-preview-tts",
)
```
Implement `tts_audio(text: str, voice: str, timeout_ms: int = DEFAULT_TIMEOUT_MS, key: str = "") -> tuple[bytes, str] | None` walking `usable_rungs(TTS_MODELS)`, passing `GenerateContentConfig(response_modalities=["AUDIO"], speech_config=SpeechConfig(voice_config=VoiceConfig(prebuilt_voice_config=PrebuiltVoiceConfig(voice_name=voice))))`, extracting the first part with `inline_data.data`, and recording errors with the same `is_key_error` / `is_quota_error` / `is_gone_error` / `is_unavailable_error` cooldown logic used by `call()` (extract a small shared `_record_model_error(model, err)` helper so `call()` and `tts_audio()` do not duplicate error classification!).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_voice_preview -v`
Expected: PASS

---

### Task 2: Voice Preview Cache & Playback Controller in `core/voice_preview.py`

**Files:**
- Create: `core/voice_preview.py`
- Modify: `tests/test_voice_preview.py`

**Interfaces:**
- Consumes: `core.gemini.tts_audio`, `core.audio_devices.resolve`, `memory.config_manager.get_output_device`
- Produces:
  - `sample_text(voice: str, assistant_name: str = "") -> str`
  - `decode_audio(data: bytes, mime_type: str) -> tuple[np.ndarray, int]`
  - `preview_voice(voice: str, assistant_name: str = "", on_error: Callable[[str], None] | None = None) -> int`
  - `stop_preview() -> None`

- [ ] **Step 1: Write failing tests for decoding, caching, superseding, and error reporting**

Add tests to `tests/test_voice_preview.py`:
- `test_decode_audio_wav_and_pcm`: builds an in-memory 24 kHz mono PCM WAV via `wave`, verifies `decode_audio(wav, "audio/wav")` returns `(float32_array, 24000)`; verifies `decode_audio(pcm_bytes, "audio/L16;rate=24000")` returns `(float32_array, 24000)`.
- `test_preview_voice_caches_synthesis`: calls `preview_voice("Charon", "JARVIS")` twice with mocked `tts_audio` and mocked output stream; verifies `tts_audio` is called once while playback runs twice.
- `test_preview_voice_supersedes_previous_and_stop_halts_playback`: starts a slow/multi-chunk playback, calls `preview_voice("Puck", "JARVIS")` or `stop_preview()`, verifies earlier generation exits without completing remaining chunks and only the latest voice finishes.
- `test_preview_voice_reports_error_when_tts_returns_none`: mocks `tts_audio` returning `None`, verifies `on_error` receives a readable message.
- `test_preview_voice_device_fallback`: mocks `sd.OutputStream` raising on named device then succeeding on `device=None`, verifies fallback works.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_voice_preview -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.voice_preview'`

- [ ] **Step 3: Implement `core/voice_preview.py`**

Implement:
- `sample_text(voice: str, assistant_name: str = "") -> str`: returns `f"Hello. I am {name}, testing the {voice} voice."` when `assistant_name.strip()` is non-empty, else `f"Hello. This is {voice}, ready when you are."`.
- `decode_audio(data: bytes, mime_type: str) -> tuple[np.ndarray, int]`: parses WAV via `wave`, `audio/L16` / `audio/pcm` via `rate=` parameter (default `24000`) as little-endian `int16` normalized to `float32`, or falls back to `miniaudio.decode(..., SampleFormat.FLOAT32, nchannels=1)`.
- `VoicePreviewPlayer` / module-level `preview_voice(...)` and `stop_preview()`:
  - Thread-safe `_lock`, `_gen: int`, `_stop_event: threading.Event`, and bounded `_cache: dict[tuple[str, str], tuple[np.ndarray, int]]` (cap e.g. 20 entries).
  - Daemon worker thread synthesizes on cache miss, re-checks `_gen` before caching/playing, opens `sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=dev)` (falling back to `device=None` if `dev is not None` fails), writes ~2400-sample chunks while `gen == current_gen and not stop_event.is_set()`, and closes the stream in `finally`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m unittest tests.test_voice_preview -v`
Expected: PASS

---

### Task 3: Wire `CustomizeOverlay` and `MainWindow` (`gui/overlays.py`, `gui/window.py`)

**Files:**
- Modify: `gui/overlays.py:385-501`
- Modify: `gui/window.py:2942-2967`
- Modify: `tests/test_voice_preview.py`

**Interfaces:**
- Consumes: `core.voice_preview.preview_voice`, `core.voice_preview.stop_preview`
- Produces:
  - `CustomizeOverlay.on_voice_preview: Callable[[str, str], None] | None`
  - `CustomizeOverlay.on_voice_preview_stop: Callable[[], None] | None`

- [ ] **Step 1: Write failing UI tests (headless Qt `QApplication`)**

Add tests to `tests/test_voice_preview.py`:
- `test_customize_overlay_voice_pick_triggers_preview_not_save`: instantiates `CustomizeOverlay("Friday", "", "#00d4ff", "Charon")` with `on_voice_preview` and `on_voice_preview_stop` spies, clicks the `"Puck"` button, asserts `on_voice_preview` called with `("Puck", "Friday")`, `saved` not emitted, and `get_voice()` not modified.
- `test_customize_overlay_cancel_save_and_hide_stop_preview`: verifies `_cancel()`, `_save()`, and `hide()` invoke `on_voice_preview_stop`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.test_voice_preview -v`
Expected: FAIL (`CustomizeOverlay` has no `on_voice_preview` / callback not called)

- [ ] **Step 3: Update `gui/overlays.py` and `gui/window.py`**

- In `CustomizeOverlay.__init__`: initialize `self.on_voice_preview = None` and `self.on_voice_preview_stop = None`.
- In `CustomizeOverlay._on_voice_pick(self, name: str)`: update selection and buttons, then if `self.on_voice_preview`, call `self.on_voice_preview(name, self._name_input.text().strip())`.
- In `CustomizeOverlay._cancel`, `_save`, and `hideEvent`: invoke `self.on_voice_preview_stop()` if set.
- In `MainWindow._open_customize` (`gui/window.py`): wire:
  ```python
  from core import voice_preview as _voice_preview
  ov.on_voice_preview = lambda v, a: _voice_preview.preview_voice(
      v, a, on_error=lambda msg: self._log_sig.emit(f"SYS: {msg}")
  )
  ov.on_voice_preview_stop = _voice_preview.stop_preview
  ```

- [ ] **Step 4: Run all tests and syntax checks**

Run:
- `.venv/bin/python -m py_compile core/gemini.py core/voice_preview.py gui/overlays.py gui/window.py`
- `.venv/bin/python -m unittest tests.test_voice_preview -v`
- `.venv/bin/python -m providers._tests`
Expected: all compile cleanly and all tests PASS.
