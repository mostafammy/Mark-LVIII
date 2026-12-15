"""Tests for Gemini REST TTS and CustomizeOverlay voice preview."""
from __future__ import annotations

import io
import sys
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import gemini


def _fake_audio_response(data: bytes, mime_type: str = "audio/wav"):
    part = SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))
    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(candidates=[cand])


class GeminiTtsTests(unittest.TestCase):
    def setUp(self) -> None:
        with gemini._cool_lock:
            gemini._cooldown.clear()
            gemini._gone.clear()

    def test_tts_audio_uses_speech_config_and_returns_bytes_and_mime(self) -> None:
        calls: list[tuple[str, object, object]] = []

        class FakeModels:
            def generate_content(self, *, model, contents, config):
                calls.append((model, contents, config))
                return _fake_audio_response(b"wavdata", "audio/wav")

        fake_client = SimpleNamespace(models=FakeModels())
        with patch.object(gemini, "api_key", return_value="test-key"), \
             patch.object(gemini, "client", return_value=fake_client):
            result = gemini.tts_audio("Hello there", "Charon")

        self.assertEqual(result, (b"wavdata", "audio/wav"))
        self.assertEqual(len(calls), 1)
        model, contents, cfg = calls[0]
        self.assertEqual(model, gemini.TTS_MODELS[0])
        self.assertEqual(contents, "Hello there")
        self.assertEqual(cfg.response_modalities, ["AUDIO"])
        self.assertEqual(
            cfg.speech_config.voice_config.prebuilt_voice_config.voice_name,
            "Charon",
        )

    def test_tts_audio_falls_back_on_quota_and_cools_rung(self) -> None:
        attempted: list[str] = []

        class FakeModels:
            def generate_content(self, *, model, contents, config):
                attempted.append(model)
                if len(attempted) == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                return _fake_audio_response(b"ok", "audio/wav")

        fake_client = SimpleNamespace(models=FakeModels())
        with patch.object(gemini, "api_key", return_value="test-key"), \
             patch.object(gemini, "client", return_value=fake_client):
            result = gemini.tts_audio("Hello there", "Puck")

        self.assertEqual(result, (b"ok", "audio/wav"))
        self.assertEqual(attempted, list(gemini.TTS_MODELS[:2]))
        self.assertIn(gemini.TTS_MODELS[0], gemini._cooldown)

    def test_tts_audio_returns_none_without_key(self) -> None:
        with patch.object(gemini, "api_key", return_value=""), \
             patch.object(gemini, "client") as client_mock:
            result = gemini.tts_audio("Hello", "Charon")

        self.assertIsNone(result)
        client_mock.assert_not_called()


def _make_wav_bytes(samples_i16: np.ndarray, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples_i16.astype("<i2").tobytes())
    return buf.getvalue()


class VoicePreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        from core import voice_preview
        voice_preview.stop_preview()
        with voice_preview._lock:
            voice_preview._cache.clear()

    def tearDown(self) -> None:
        from core import voice_preview
        voice_preview.stop_preview()

    def test_decode_audio_wav_and_pcm(self) -> None:
        from core import voice_preview

        pcm = np.array([0, 16384, -16384, 32767], dtype=np.int16)
        wav_bytes = _make_wav_bytes(pcm, sample_rate=24000)

        samples_wav, rate_wav = voice_preview.decode_audio(wav_bytes, "audio/wav")
        self.assertEqual(rate_wav, 24000)
        self.assertEqual(samples_wav.dtype, np.float32)
        self.assertEqual(len(samples_wav), 4)
        self.assertAlmostEqual(float(samples_wav[1]), 16384 / 32768.0, places=4)

        samples_pcm, rate_pcm = voice_preview.decode_audio(
            pcm.astype("<i2").tobytes(), "audio/L16;rate=24000"
        )
        self.assertEqual(rate_pcm, 24000)
        self.assertEqual(samples_pcm.dtype, np.float32)
        self.assertTrue(np.allclose(samples_wav, samples_pcm, atol=1e-5))

    def test_preview_voice_caches_synthesis(self) -> None:
        from core import voice_preview

        wav = _make_wav_bytes(np.zeros(4800, dtype=np.int16), 24000)
        tts_calls: list[tuple[str, str]] = []
        played_chunks = 0
        done = threading.Event()

        class FakeStream:
            def __init__(self, **kwargs):
                pass
            def start(self):
                pass
            def write(self, data):
                nonlocal played_chunks
                played_chunks += len(data)
            def stop(self):
                pass
            def close(self):
                done.set()

        def fake_tts(text: str, voice: str):
            tts_calls.append((text, voice))
            return wav, "audio/wav"

        with patch.object(voice_preview.gemini, "tts_audio", side_effect=fake_tts), \
             patch.object(voice_preview.audio_devices, "resolve", return_value=None), \
             patch.object(voice_preview, "get_output_device", return_value=""), \
             patch.object(voice_preview.sd, "OutputStream", FakeStream):
            voice_preview.preview_voice("Charon", "JARVIS")
            self.assertTrue(done.wait(2.0))
            done.clear()
            voice_preview.preview_voice("Charon", "JARVIS")
            self.assertTrue(done.wait(2.0))

        self.assertEqual(len(tts_calls), 1)
        self.assertEqual(played_chunks, 9600)

    def test_preview_voice_supersedes_previous_and_stop_halts_playback(self) -> None:
        from core import voice_preview

        wav = _make_wav_bytes(np.zeros(24000, dtype=np.int16), 24000)
        first_chunk_started = threading.Event()
        first_closed = threading.Event()
        second_closed = threading.Event()
        writes_per_stream: list[int] = []

        class FakeStream:
            def __init__(self, **kwargs):
                self.idx = len(writes_per_stream)
                writes_per_stream.append(0)
            def start(self):
                pass
            def write(self, data):
                writes_per_stream[self.idx] += 1
                if self.idx == 0 and writes_per_stream[self.idx] == 1:
                    first_chunk_started.set()
                    # Wait briefly until superseded so chunk loop observes cancellation
                    first_closed.wait(0.2)
            def stop(self):
                pass
            def close(self):
                if self.idx == 0:
                    first_closed.set()
                else:
                    second_closed.set()

        with patch.object(voice_preview.gemini, "tts_audio", return_value=(wav, "audio/wav")), \
             patch.object(voice_preview.audio_devices, "resolve", return_value=None), \
             patch.object(voice_preview, "get_output_device", return_value=""), \
             patch.object(voice_preview.sd, "OutputStream", FakeStream):
            voice_preview.preview_voice("Charon", "JARVIS")
            self.assertTrue(first_chunk_started.wait(2.0))
            voice_preview.preview_voice("Puck", "JARVIS")
            self.assertTrue(first_closed.wait(2.0))
            self.assertTrue(second_closed.wait(2.0))

        # First stream wrote far fewer than all 10 chunks; second stream completed all 10
        self.assertLess(writes_per_stream[0], 10)
        self.assertEqual(writes_per_stream[1], 10)

        # Now verify stop_preview cancels mid-stream as well
        writes_per_stream.clear()
        third_started = threading.Event()
        third_closed = threading.Event()

        class StopFakeStream:
            def __init__(self, **kwargs):
                self.count = 0
            def start(self):
                pass
            def write(self, data):
                self.count += 1
                if self.count == 1:
                    third_started.set()
                    third_closed.wait(0.2)
            def stop(self):
                pass
            def close(self):
                writes_per_stream.append(self.count)
                third_closed.set()

        with patch.object(voice_preview.gemini, "tts_audio", return_value=(wav, "audio/wav")), \
             patch.object(voice_preview.audio_devices, "resolve", return_value=None), \
             patch.object(voice_preview, "get_output_device", return_value=""), \
             patch.object(voice_preview.sd, "OutputStream", StopFakeStream):
            voice_preview.preview_voice("Kore", "JARVIS")
            self.assertTrue(third_started.wait(2.0))
            voice_preview.stop_preview()
            self.assertTrue(third_closed.wait(2.0))

        self.assertLess(writes_per_stream[0], 10)

    def test_preview_voice_reports_error_when_tts_returns_none(self) -> None:
        from core import voice_preview

        errors: list[str] = []
        done = threading.Event()

        def on_err(msg: str) -> None:
            errors.append(msg)
            done.set()

        with patch.object(voice_preview.gemini, "tts_audio", return_value=None):
            voice_preview.preview_voice("Charon", "JARVIS", on_error=on_err)
            self.assertTrue(done.wait(2.0))

        self.assertEqual(len(errors), 1)
        self.assertIn("Charon", errors[0])

    def test_preview_voice_device_fallback(self) -> None:
        from core import voice_preview

        wav = _make_wav_bytes(np.zeros(2400, dtype=np.int16), 24000)
        opened_devices: list[object] = []
        done = threading.Event()

        class FakeStream:
            def __init__(self, **kwargs):
                dev = kwargs.get("device")
                opened_devices.append(dev)
                if dev == 7:
                    raise RuntimeError("device busy")
            def start(self):
                pass
            def write(self, data):
                pass
            def stop(self):
                pass
            def close(self):
                done.set()

        with patch.object(voice_preview.gemini, "tts_audio", return_value=(wav, "audio/wav")), \
             patch.object(voice_preview.audio_devices, "resolve", return_value=7), \
             patch.object(voice_preview, "get_output_device", return_value="Headphones"), \
             patch.object(voice_preview.sd, "OutputStream", FakeStream):
            voice_preview.preview_voice("Fenrir", "JARVIS")
            self.assertTrue(done.wait(2.0))

        self.assertEqual(opened_devices, [7, None])


class CustomizeOverlayVoicePreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication
        cls._app = QApplication.instance() or QApplication([])

    def test_customize_overlay_voice_pick_triggers_preview_not_save(self) -> None:
        from gui.overlays import CustomizeOverlay
        from memory import config_manager

        before_voice = config_manager.get_voice()
        ov = CustomizeOverlay("Friday", "", "#00d4ff", "Charon")
        previews: list[tuple[str, str]] = []
        stops: list[bool] = []
        saved_emits: list[tuple[str, str, str, str]] = []

        ov.on_voice_preview = lambda v, a: previews.append((v, a))
        ov.on_voice_preview_stop = lambda: stops.append(True)
        ov.saved.connect(lambda *args: saved_emits.append(args))

        ov._voice_btns["Puck"].click()

        self.assertEqual(previews, [("Puck", "Friday")])
        self.assertEqual(stops, [])
        self.assertEqual(saved_emits, [])
        self.assertEqual(config_manager.get_voice(), before_voice)
        ov.deleteLater()

    def test_customize_overlay_cancel_save_and_hide_stop_preview(self) -> None:
        from gui.overlays import CustomizeOverlay

        ov = CustomizeOverlay("JARVIS", "", "#00d4ff", "Charon")
        stops: list[bool] = []
        ov.on_voice_preview_stop = lambda: stops.append(True)

        ov.show()
        ov._cancel()
        self.assertGreaterEqual(len(stops), 1)

        stops.clear()
        ov.show()
        ov._save()
        self.assertGreaterEqual(len(stops), 1)

        stops.clear()
        ov.show()
        ov.hide()
        self.assertGreaterEqual(len(stops), 1)
        ov.deleteLater()

    def test_main_window_open_customize_wires_voice_preview(self) -> None:
        from gui import window as gui_window
        from core import voice_preview

        fake_win = gui_window.MainWindow.__new__(gui_window.MainWindow)
        fake_win._customize_overlay = None
        fake_win.centralWidget = lambda: None
        fake_win._preview_ui_color = lambda hx: None
        fake_win._apply_name_update = lambda *a: None
        fake_win._show_popup = lambda ov, w, h: None
        emitted_logs: list[str] = []
        fake_win._log_sig = SimpleNamespace(emit=emitted_logs.append)

        with patch.object(gui_window, "_read_full_config", return_value={}):
            fake_win._open_customize()

        ov = fake_win._customize_overlay
        self.assertIsNotNone(ov.on_voice_preview)
        self.assertIs(ov.on_voice_preview_stop, voice_preview.stop_preview)

        with patch.object(voice_preview, "preview_voice") as preview_mock:
            ov._name_input.setText("Friday")
            ov._voice_btns["Aoede"].click()

        preview_mock.assert_called_once()
        args, kwargs = preview_mock.call_args
        self.assertEqual(args, ("Aoede", "Friday"))
        kwargs["on_error"]("TTS unavailable")
        self.assertEqual(emitted_logs, ["SYS: TTS unavailable"])
        ov.deleteLater()


if __name__ == "__main__":
    unittest.main(verbosity=2)
