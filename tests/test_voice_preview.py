"""Tests for Gemini REST TTS and CustomizeOverlay voice preview."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
