"""Source-level wiring checks for Voice Lock integration in main.py."""

from __future__ import annotations

from pathlib import Path
import unittest

SRC = (Path(__file__).resolve().parents[2] / "main.py").read_text(encoding="utf-8")


class MainVoiceLockWiringTests(unittest.TestCase):
    def test_voice_lock_constructed(self) -> None:
        self.assertIn("VoiceLockService(", SRC, "VoiceLockService( not constructed in main.py")
        self.assertIn(
            "self.ui.voice_lock = self._voice_lock",
            SRC,
            "self.ui.voice_lock assignment missing in main.py",
        )

    def test_mic_routes_through_voice_lock(self) -> None:
        self.assertIn(
            "self._voice_lock.feed(indata, emit)",
            SRC,
            "mic callback does not feed self._voice_lock",
        )

    def test_wake_detector_gets_verify(self) -> None:
        self.assertRegex(SRC, r"WakeWordDetector\((?:.|\n)*?verify=")
        self.assertIn("self._voice_lock.open_after_wake()", SRC)

    def test_ptt_release_flushes_voice_lock(self) -> None:
        self.assertIn("self._voice_lock.ptt_released()", SRC)

    def test_stop_engines_stops_voice_lock(self) -> None:
        body = SRC.split("def _stop_engines")[1].split("def finish")[0]
        self.assertIn("self._voice_lock.stop()", body)

    def test_phone_relay_respects_lock(self) -> None:
        body = SRC.split("async def _relay_phone_audio")[1].split("def _on_phone_connected")[0]
        self.assertIn("inputlock.held()", body)


if __name__ == "__main__":
    unittest.main()
