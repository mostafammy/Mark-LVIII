# Voice Preview in Customize Overlay — Design

**Status:** Approved (Approach 1)
**Date:** 2026-12-15

## Intent

When the user clicks one of the voice pills (`Charon`, `Puck`, `Kore`, `Fenrir`, `Aoede`) inside `CustomizeOverlay` (`gui/overlays.py`), JARVIS should immediately speak a short sample line in that voice so the user can audition voices before clicking **APPLY CHANGES**.

## Design & Constraints

- **Synthesis path (Approach 1 — Gemini REST TTS):** Synthesize audio via `google.genai` `generate_content` with `response_modalities=["AUDIO"]` and `SpeechConfig(prebuilt_voice_config=...)` across a dedicated TTS ladder (`gemini-3.8-flash-lite-tts`, `gemini-3.8-flash-tts`, `gemini-3.1-flash-tts-preview`, `gemini-2.5-flash-preview-tts`, `gemini-2.5-pro-preview-tts`), reusing `core/gemini.py`'s cooldown/error classification (`usable_rungs`, `_cool`, `is_*_error`).
  - *Why not Live or bundled clips:* Throwaway Live sessions share the Live quota pool and fail when Live is rate-limited; bundled WAV clips add binary assets and cannot speak the configured assistant name.
- **Caching:** Cache decoded `(samples, sample_rate)` in memory keyed by `(voice, text)` so repeat clicks on the same voice are instant and consume no extra quota.
- **Playback & isolation:** Play on a daemon worker thread via `sounddevice.OutputStream` targeting `audio_devices.resolve(get_output_device(), "output")` (falling back to default device `None`), writing ~100 ms chunks so playback stops cleanly on cancel without calling global `sd.stop()` (which could disturb `main.py`'s Live output stream).
- **Cancellation / rapid switching:** A monotonic generation counter supersedes any in-flight synthesis or active playback when another voice pill is clicked, or when `CustomizeOverlay` is cancelled, saved, or hidden (`hideEvent`).
- **Config & threading rules (`AGENTS.md`):** Clicking a voice pill never writes `voice_name` to `config/api_keys.json` and never triggers `on_voice_change()`. Worker threads never touch Qt widgets; user-facing errors route through `MainWindow._log_sig`.
