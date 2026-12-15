"""Tests for camera reservation and yield signaling in core.cameras."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from core import cameras


class CameraReservationTests(unittest.TestCase):
    def test_reserve_camera_signals_yield(self) -> None:
        self.assertFalse(cameras.camera_reserved())
        self.assertFalse(cameras.yield_requested().is_set())
        with cameras.reserve_camera("vision"):
            self.assertTrue(cameras.camera_reserved())
            self.assertTrue(cameras.yield_requested().is_set())
        self.assertFalse(cameras.camera_reserved())
        self.assertFalse(cameras.yield_requested().is_set())

    def test_nested_reservations_count(self) -> None:
        with cameras.reserve_camera("a"):
            with cameras.reserve_camera("b"):
                self.assertTrue(cameras.camera_reserved())
                self.assertTrue(cameras.yield_requested().is_set())
            self.assertTrue(cameras.camera_reserved())
            self.assertTrue(cameras.yield_requested().is_set())
        self.assertFalse(cameras.camera_reserved())
        self.assertFalse(cameras.yield_requested().is_set())

    def test_reservation_released_on_exception(self) -> None:
        with self.assertRaises(RuntimeError):
            with cameras.reserve_camera("x"):
                raise RuntimeError("boom")
        self.assertFalse(cameras.camera_reserved())
        self.assertFalse(cameras.yield_requested().is_set())

    def test_yield_requested_returns_same_event_instance(self) -> None:
        evt1 = cameras.yield_requested()
        evt2 = cameras.yield_requested()
        self.assertIsInstance(evt1, threading.Event)
        self.assertIs(evt1, evt2)

    def test_reserve_camera_not_blocked_by_probe_lock(self) -> None:
        acquired = threading.Event()
        release_probe = threading.Event()
        reserved_done = threading.Event()

        def hold_probe_lock() -> None:
            with cameras._lock:
                acquired.set()
                release_probe.wait(timeout=2.0)

        def probe_reserved() -> None:
            with cameras.reserve_camera("vision"):
                assert cameras.camera_reserved()
            reserved_done.set()

        t = threading.Thread(target=hold_probe_lock, daemon=True)
        t.start()
        self.assertTrue(acquired.wait(timeout=1.0))
        try:
            rt = threading.Thread(target=probe_reserved, daemon=True)
            rt.start()
            self.assertTrue(reserved_done.wait(timeout=0.3))
            self.assertFalse(cameras.camera_reserved())
        finally:
            release_probe.set()
            t.join(timeout=1.0)

    def test_capture_camera_reserves_and_settles_before_open(self) -> None:
        from actions import screen_processor

        events: list[tuple[str, bool]] = []
        frame = np.zeros((4, 4, 3), dtype=np.uint8)

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, frame)
        fake_cap.release.side_effect = lambda: events.append(("release", cameras.camera_reserved()))

        fake_cv2 = MagicMock()
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.IMWRITE_JPEG_QUALITY = 1
        fake_cv2.cvtColor.return_value = frame
        fake_cv2.imencode.return_value = (True, np.frombuffer(b"jpg", dtype=np.uint8))

        def open_cap(*_args, **_kwargs):
            events.append(("open", cameras.camera_reserved()))
            return fake_cap

        fake_cv2.VideoCapture.side_effect = open_cap

        def fake_sleep(secs: float) -> None:
            events.append((f"sleep:{secs}", cameras.camera_reserved()))

        with (
            patch.object(screen_processor, "_CV2", True),
            patch.object(screen_processor, "cv2", fake_cv2),
            patch.object(screen_processor, "_get_camera_index", return_value=0),
            patch.object(screen_processor, "_cv2_backend", return_value=0),
            patch("time.sleep", side_effect=fake_sleep),
        ):
            data, mime = screen_processor._capture_camera()

        self.assertEqual(mime, "image/jpeg")
        self.assertTrue(len(data) > 0)
        self.assertEqual(
            events,
            [("sleep:0.3", True), ("open", True), ("release", True)],
        )
        self.assertFalse(cameras.camera_reserved())

    def test_capture_camera_releases_reservation_when_open_fails(self) -> None:
        from actions import screen_processor

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False
        fake_cv2 = MagicMock()
        fake_cv2.VideoCapture.return_value = fake_cap

        with (
            patch.object(screen_processor, "_CV2", True),
            patch.object(screen_processor, "cv2", fake_cv2),
            patch.object(screen_processor, "_get_camera_index", return_value=0),
            patch.object(screen_processor, "_cv2_backend", return_value=0),
            patch("time.sleep"),
        ):
            with self.assertRaises(RuntimeError):
                screen_processor._capture_camera()

        fake_cap.release.assert_called_once()
        self.assertFalse(cameras.camera_reserved())

    def test_hud_cam_loop_reserves_and_settles_before_open(self) -> None:
        from gui.window import MainWindow

        events: list[tuple[str, bool]] = []
        frame = np.zeros((4, 4, 3), dtype=np.uint8)

        stop_evt = threading.Event()

        class FakeStop:
            def is_set(self) -> bool:
                return stop_evt.is_set()

            def wait(self, _timeout: float) -> bool:
                return stop_evt.is_set()

        fake_frame_sig = MagicMock()
        fake_frame_sig.emit.side_effect = lambda _b: stop_evt.set()
        fake_stream_sig = MagicMock()
        fake_self = SimpleNamespace(
            _cam_stop=FakeStop(),
            _cam_frame_sig=fake_frame_sig,
            _cam_stream_sig=fake_stream_sig,
        )

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, frame)
        fake_cap.release.side_effect = lambda: events.append(("release", cameras.camera_reserved()))

        def open_cap(*_args, **_kwargs):
            events.append(("open", cameras.camera_reserved()))
            return fake_cap

        def fake_sleep(secs: float) -> None:
            events.append((f"sleep:{secs}", cameras.camera_reserved()))

        with (
            patch("cv2.VideoCapture", side_effect=open_cap),
            patch("cv2.imencode", return_value=(True, np.frombuffer(b"jpg", dtype=np.uint8))),
            patch("gui.window.time.sleep", side_effect=fake_sleep),
        ):
            MainWindow._cam_loop(fake_self)

        self.assertEqual(
            events,
            [("sleep:0.3", True), ("open", True), ("release", True)],
        )
        self.assertFalse(cameras.camera_reserved())
        fake_stream_sig.emit.assert_called_with(False)


if __name__ == "__main__":
    unittest.main()
