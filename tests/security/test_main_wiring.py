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
        enroll_block = cb[idx_enroll:idx_wake]
        self.assertLess(enroll_block.index("self._voice_lock.feed("), enroll_block.index("self.ui.muted"))

    def test_voice_lock_service_receives_mic_stream_factory(self) -> None:
        self.assertIn("mic_stream_factory=", SRC)

    def test_open_voice_lock_mic_falls_back_to_default_device(self) -> None:
        from unittest.mock import MagicMock, patch
        import main

        calls = []
        fake_stream = MagicMock()

        def fake_input_stream(**kwargs):
            calls.append(kwargs.get("device"))
            if kwargs.get("device") == 7:
                raise RuntimeError("device busy")
            return fake_stream

        blocks = []
        with (
            patch.object(main, "get_input_device", return_value="Headset"),
            patch.object(main.audio_devices, "resolve", return_value=7),
            patch.object(main.sd, "InputStream", side_effect=fake_input_stream),
        ):
            st = main.JarvisLive._open_voice_lock_mic(16000, blocks.append)

        self.assertIs(st, fake_stream)
        self.assertEqual(calls, [7, None])
        fake_stream.start.assert_called_once()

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

    def test_execute_tool_checks_policy_before_save_memory(self) -> None:
        body = SRC.split("async def _execute_tool")[1].split("if name == \"recall_memory\":")[0]
        idx_policy = body.index("self._access_policy.check(")
        idx_save = body.index('if name == "save_memory":')
        self.assertLess(idx_policy, idx_save)

    def test_main_wires_person_store_and_identity_context(self) -> None:
        self.assertIn("self._person_store = PersonStore(", SRC)
        self.assertIn("self._identity_ctx = IdentityContext()", SRC)
        self.assertIn("self._access_policy = ToolAccessPolicy()", SRC)
        self.assertIn("person_store=self._person_store", SRC)
        self.assertIn("identity_ctx=self._identity_ctx", SRC)
        self.assertIn("on_speaker_change=self._on_speaker_change", SRC)
        self.assertIn("[ACTIVE_SPEAKER]", SRC)
        self.assertIn("[RECOGNIZED PEOPLE", SRC)

    def test_main_sets_input_sources_for_phone_hud_and_routines(self) -> None:
        self.assertIn("InputSource.MIC", SRC)
        self.assertIn("InputSource.HUD_TEXT", SRC)
        self.assertIn("InputSource.PHONE", SRC)
        self.assertIn("InputSource.ROUTINE", SRC)

    def test_main_wires_voice_face_cross_check_step_up_and_guest_tools(self) -> None:
        self.assertIn("on_voice_rejected=self._on_voice_rejected", SRC)
        self.assertIn("trigger_verification(", SRC)
        self.assertIn("verify_for_sensitive_tool", SRC)
        self.assertIn("allowed_tools=", SRC)

    def test_set_speaking_resets_gate_preserving_lease(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from main import JarvisLive

        fake_vl = MagicMock()
        fake_ui = MagicMock()
        fake_ui.muted = False
        fake_self = SimpleNamespace(
            _speaking_lock=threading.Lock(),
            _is_speaking=False,
            _tail_until=999.0,
            _tail_user_blocks=[b"stale"],
            _out_latency=0.2,
            _out_level=0.5,
            _voice_lock=fake_vl,
            ui=fake_ui,
        )

        JarvisLive.set_speaking(fake_self, True)

        fake_vl.reset_gate.assert_called_once_with(keep_lease=True)
        self.assertEqual(fake_self._tail_until, 0.0)
        self.assertEqual(fake_self._tail_user_blocks, [])

        # A second set_speaking(True) while already speaking must NOT reset the gate again.
        fake_vl.reset_gate.reset_mock()
        fake_self._tail_until = 555.0
        fake_self._tail_user_blocks = [b"stale-2"]
        JarvisLive.set_speaking(fake_self, True)
        fake_vl.reset_gate.assert_not_called()
        self.assertEqual(fake_self._tail_until, 0.0)
        self.assertEqual(fake_self._tail_user_blocks, [])

        fake_vl.reset_gate.reset_mock()
        JarvisLive.set_speaking(fake_self, False)
        fake_vl.reset_gate.assert_not_called()

    def test_echo_tail_requires_consecutive_user_blocks(self) -> None:
        import asyncio
        import threading
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import numpy as np
        import main

        class _StopListen(RuntimeError):
            pass

        captured: dict = {}

        def fake_input_stream(**kwargs):
            captured["cb"] = kwargs["callback"]
            raise _StopListen("captured")

        fake_echo = MagicMock()
        fake_echo._hist = [1]
        speech_results = iter([True, True, False, True, True, True])
        fake_echo.is_user_speech.side_effect = lambda *_a, **_kw: next(speech_results)

        fed_blocks: list[np.ndarray] = []
        fake_vl = SimpleNamespace(
            active=True,
            enrolling=False,
            feed=lambda blk, emit: (fed_blocks.append(blk.copy()), emit(blk.tobytes())),
        )
        fake_ui = MagicMock()
        fake_ui.muted = False
        fake_self = SimpleNamespace(
            _voice_lock=fake_vl,
            _wake_enabled=False,
            _awake=True,
            _wake_detector=None,
            _speaking_lock=threading.Lock(),
            _is_speaking=False,
            _echo=fake_echo,
            _tail_until=float("inf"),
            _tail_active=lambda: fake_self._tail_until > 0.0,
            _tail_user_blocks=[],
            _ptt_enabled=False,
            _ptt_held=False,
            _phone_active=False,
            _identity_ctx=MagicMock(),
            out_queue=asyncio.Queue(),
            ui=fake_ui,
        )

        async def _run() -> None:
            with (
                patch.object(main.inputlock, "held", return_value=False),
                patch.object(main, "get_input_device", return_value=None),
                patch.object(main.audio_devices, "resolve", return_value=None),
                patch.object(main.sd, "InputStream", side_effect=fake_input_stream),
            ):
                with self.assertRaises(_StopListen):
                    await main.JarvisLive._listen_audio(fake_self)

            cb = captured["cb"]
            b = [np.full((4, 1), i, dtype=np.int16) for i in range(1, 8)]

            # 2 True blocks -> still in tail, nothing fed yet.
            cb(b[0], 4, None, None)
            cb(b[1], 4, None, None)
            self.assertGreater(fake_self._tail_until, 0.0)
            self.assertEqual(len(fake_self._tail_user_blocks), 2)
            self.assertEqual(fed_blocks, [])

            # False resets consecutive counter / buffer.
            cb(b[2], 4, None, None)
            self.assertGreater(fake_self._tail_until, 0.0)
            self.assertEqual(fake_self._tail_user_blocks, [])
            self.assertEqual(fed_blocks, [])

            # 3 consecutive True blocks exit tail and flush b[3], b[4], b[5] in order.
            cb(b[3], 4, None, None)
            cb(b[4], 4, None, None)
            self.assertGreater(fake_self._tail_until, 0.0)
            self.assertEqual(fed_blocks, [])
            cb(b[5], 4, None, None)
            self.assertEqual(fake_self._tail_until, 0.0)
            self.assertEqual(fake_self._tail_user_blocks, [])
            self.assertEqual([int(x[0, 0]) for x in fed_blocks], [4, 5, 6])

            # Next block bypasses tail and forwards immediately.
            cb(b[6], 4, None, None)
            self.assertEqual([int(x[0, 0]) for x in fed_blocks], [4, 5, 6, 7])
            fake_echo.reset.assert_called_once()

        asyncio.run(_run())

    def test_on_voice_rejected_contains_borderline_blast_radius(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import main

        face_svc = MagicMock()
        fake_self = SimpleNamespace(
            _face_svc_getter=lambda: face_svc,
            _hard_reject_times=[],
        )

        # Balanced policy has hard_reject=0.26.
        with (
            patch.object(main, "get_voice_lock_sensitivity", return_value="balanced"),
            patch.object(main.time, "monotonic", side_effect=[100.0, 110.0, 140.0]),
        ):
            # Borderline score (0.35 >= 0.26) -> lock_on_empty=False.
            main.JarvisLive._on_voice_rejected(fake_self, 0.35, 0.46)
            # Single hard reject (0.10 < 0.26) at t=100.0 -> lock_on_empty=False.
            main.JarvisLive._on_voice_rejected(fake_self, 0.10, 0.46)
            # Second hard reject (0.12 < 0.26) at t=110.0 (within 20 s) -> lock_on_empty=True.
            main.JarvisLive._on_voice_rejected(fake_self, 0.12, 0.46)
            # Third hard reject at t=140.0 (> 20 s after prior rejects) -> lock_on_empty=False.
            main.JarvisLive._on_voice_rejected(fake_self, 0.11, 0.46)

        calls = face_svc.trigger_verification.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            [c.kwargs["lock_on_empty"] for c in calls],
            [False, False, True, False],
        )
        self.assertTrue(all(c.kwargs["lock_on_stranger"] is True for c in calls))

    def test_wake_detector_uses_verify_wake_clip(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import numpy as np
        import main

        captured: dict = {}

        def fake_detector(**kwargs):
            captured["verify"] = kwargs["verify"]
            det = MagicMock()
            det.ready = False
            det.start.return_value = True
            return det

        fake_vl = MagicMock()
        fake_vl.active = True
        fake_vl.verify_wake_clip.return_value = True
        fake_self = SimpleNamespace(
            _wake_detector=None,
            _on_wake_detected=lambda: None,
            _voice_lock=fake_vl,
            ui=MagicMock(),
        )

        with patch.object(main, "WakeWordDetector", side_effect=fake_detector):
            ok = main.JarvisLive._ensure_wake_detector(fake_self)

        self.assertTrue(ok)
        pcm = np.zeros(160, dtype=np.int16)
        self.assertTrue(captured["verify"](pcm))
        fake_vl.verify_wake_clip.assert_called_once_with(pcm)
        fake_vl.verify_clip.assert_not_called()

        fake_vl.verify_wake_clip.reset_mock()
        fake_vl.active = False
        self.assertTrue(captured["verify"](pcm))
        fake_vl.verify_wake_clip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
