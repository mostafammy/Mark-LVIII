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
        self.assertIn("self._voice_lock.ptt_released(", SRC)

    def test_sleep_resets_voice_lock_gate(self) -> None:
        body = SRC.split("def sleep(self")[1].split("async def _run_sleep_watch")[0]
        self.assertIn("reset_gate()", body)

    def test_mic_callback_routes_enrolling_before_wake_and_ptt(self) -> None:
        cb = SRC.split("def callback(indata")[1].split("def _open_mic")[0]
        idx_lock = cb.index("if inputlock.held():")
        idx_enroll = cb.index("if self._voice_lock.enrolling:")
        idx_wake = cb.index("if self._wake_enabled and not self._awake:")
        idx_ptt = cb.index("if self._ptt_enabled and not self._ptt_held:")
        self.assertLess(idx_lock, idx_enroll)
        self.assertLess(idx_enroll, idx_wake)
        self.assertLess(idx_enroll, idx_ptt)

    def test_ptt_release_uses_on_done_callback_for_engine_flush(self) -> None:
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock
        from main import JarvisLive

        async def _run() -> tuple[int, int]:
            out_q: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()
            flush_mock = AsyncMock(return_value="")
            captured_cb = []

            fake_vl = SimpleNamespace(
                active=True,
                ptt_released=lambda on_done=None: captured_cb.append(on_done),
            )
            fake_self = SimpleNamespace(
                _ptt_held=True,
                _wake_enabled=False,
                _awake=True,
                _voice_lock=fake_vl,
                _engine=SimpleNamespace(flush_microphone=flush_mock),
                _loop=loop,
                out_queue=out_q,
                ui=MagicMock(),
                _flush_ptt_after_out_queue=lambda: JarvisLive._flush_ptt_after_out_queue(fake_self),
            )

            # Release PTT -> flush_microphone must NOT have been called yet.
            JarvisLive._on_ptt(fake_self, False)
            await asyncio.sleep(0.02)
            before_cb = flush_mock.await_count

            # Rejected callback -> still must NOT flush.
            self.assertEqual(len(captured_cb), 1)
            self.assertIsNotNone(captured_cb[0])
            captured_cb[0](False)
            await asyncio.sleep(0.02)
            after_reject = flush_mock.await_count

            # Accepted callback -> flushes after out_queue drains.
            await out_q.put({"data": b"abc", "mime_type": "audio/pcm"})
            captured_cb[0](True)
            await asyncio.sleep(0.02)
            self.assertEqual(flush_mock.await_count, after_reject)
            out_q.get_nowait()
            await asyncio.sleep(0.03)
            return before_cb, flush_mock.await_count

        before_cb, after_accept = asyncio.run(_run())
        self.assertEqual(before_cb, 0)
        self.assertEqual(after_accept, 1)

    def test_stop_engines_stops_voice_lock(self) -> None:
        body = SRC.split("def _stop_engines")[1].split("def finish")[0]
        self.assertIn("self._voice_lock.stop()", body)

    def test_phone_relay_respects_lock(self) -> None:
        body = SRC.split("async def _relay_phone_audio")[1].split("def _on_phone_connected")[0]
        self.assertIn("inputlock.held()", body)


if __name__ == "__main__":
    unittest.main()
