"""Tests for InputLockAdapter, FaceLockSettings, and FaceLockService."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from core import cameras, inputlock
from core.security.ports import Face, LockPort
from core.security.presence import Observation
from core.security.profile_store import ProfileStore
from core.security.sensitivity import Sensitivity
from tests.security.fakes import FakeClock, FakeLock


def _unit(idx: int, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[idx] = 1.0
    return vec


def _vec_with_cos(cos_sim: float, dim: int = 128) -> np.ndarray:
    """Return a unit vector whose dot product with _unit(0) equals cos_sim."""
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = float(cos_sim)
    vec[1] = float(np.sqrt(max(0.0, 1.0 - cos_sim * cos_sim)))
    return vec


class FakeEngine:
    """Configurable FaceEngine test double returning scripted detections/embeddings."""

    def __init__(self, script: list[list[tuple[Face, np.ndarray]]] | None = None) -> None:
        self._script = list(script or [])
        self._last: list[tuple[Face, np.ndarray]] = []

    def detect(self, frame: np.ndarray) -> list[Face]:
        if self._script:
            self._last = self._script.pop(0)
        return [face for face, _emb in self._last]

    def embed(self, frame: np.ndarray, face: Face) -> np.ndarray:
        for f, emb in self._last:
            if f is face or f == face:
                return emb
        return _unit(1)


class FakeCamera:
    """Configurable camera test double returning scripted frames or None."""

    def __init__(self, frames: list[np.ndarray | None] | None = None) -> None:
        self._frames = list(frames if frames is not None else [])
        self.released = False
        self.reads = 0

    def read(self) -> np.ndarray | None:
        self.reads += 1
        if self._frames:
            return self._frames.pop(0)
        return None

    def release(self) -> None:
        self.released = True


class InputLockAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        inputlock._reset_for_tests()

    def tearDown(self) -> None:
        inputlock._reset_for_tests()

    def test_adapter_implements_lock_port_and_respects_fallback_flag(self) -> None:
        from core.security.lock_adapter import InputLockAdapter

        main_lock = InputLockAdapter("face_lock", fallback=True)
        enroll_lock = InputLockAdapter("face_lock_enroll", fallback=False)

        self.assertIsInstance(main_lock, LockPort)
        self.assertIsInstance(enroll_lock, LockPort)

        enroll_lock.hold("FACE ENROLLMENT", "Look at camera")
        self.assertTrue(enroll_lock.held_by_me())
        self.assertTrue(enroll_lock.any_held())
        self.assertFalse(main_lock.held_by_me())
        state = inputlock._state()
        self.assertIsNotNone(state)
        self.assertFalse(state["fallback"])

        enroll_lock.show("Sample 2/5", "busy")
        state = inputlock._state()
        self.assertEqual(state["line"], "Sample 2/5")
        self.assertEqual(state["tone"], "busy")

        enroll_lock.release()
        self.assertFalse(enroll_lock.held_by_me())
        self.assertFalse(enroll_lock.any_held())


class FaceLockServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = ProfileStore(
            Path(self._tmp.name) / "owner_face.json",
            kind="face",
            model_id="sface_2021dec_int8",
            dim=128,
        )
        self.clock = FakeClock(100.0)
        self.logs: list[str] = []
        self.frame = np.zeros((16, 16, 3), dtype=np.uint8)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _enroll_owner(self) -> None:
        self.store.save([_unit(0) for _ in range(5)])

    def _make_service(
        self,
        engine: FakeEngine | None = None,
        lock: FakeLock | None = None,
        enroll_lock: FakeLock | None = None,
        camera: FakeCamera | None = None,
        camera_factory=None,
        settings=None,
        sleep=None,
    ):
        from core.security.face_lock_service import FaceLockService, FaceLockSettings

        eng = engine or FakeEngine()
        lk = lock or FakeLock(fallback=True)
        elk = enroll_lock or FakeLock(fallback=False)
        cam = camera or FakeCamera([self.frame])
        fac = camera_factory or (lambda: cam)
        return (
            FaceLockService(
                engine_factory=lambda: eng,
                store=self.store,
                lock=lk,
                clock=self.clock,
                camera_factory=fac,
                settings=settings or FaceLockSettings(),
                log=self.logs.append,
                enroll_lock=elk,
                sleep=sleep or (lambda _dt: None),
            ),
            lk,
            elk,
            cam,
        )

    def test_startup_without_pin_does_not_hold(self) -> None:
        self._enroll_owner()
        lock = FakeLock(fallback=False)
        svc, _, _, _ = self._make_service(lock=lock)

        svc.start(run_loop=False)

        self.assertFalse(lock.held_by_me())
        self.assertTrue(any("set an UNLOCK PIN" in m for m in self.logs), self.logs)

    def test_startup_with_pin_holds(self) -> None:
        self._enroll_owner()
        lock = FakeLock(fallback=True)
        svc, _, _, _ = self._make_service(lock=lock)

        svc.start(run_loop=False)

        self.assertTrue(lock.held_by_me())

    def test_startup_not_enrolled_does_not_hold(self) -> None:
        lock = FakeLock(fallback=True)
        svc, _, _, _ = self._make_service(lock=lock)

        svc.start(run_loop=False)

        self.assertFalse(lock.held_by_me())
        self.assertEqual(self.logs, [])

    def test_two_consecutive_owner_frames_release(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [(owner_face, _unit(0))],
                [(owner_face, _unit(0))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)
        lock.hold("FACE LOCK", "Locked")

        self.assertTrue(svc._scan_step())
        self.assertTrue(lock.held_by_me())
        self.clock.advance(0.2)
        self.assertFalse(svc._scan_step())

        self.assertFalse(lock.held_by_me())
        self.assertEqual(lock.releases, 1)
        self.assertTrue(svc.status()["armed"])

    def test_single_owner_frame_does_not_release(self) -> None:
        self._enroll_owner()
        f_owner = Face(box=(0, 0, 10, 10), score=0.95)
        f_stranger = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [(f_owner, _unit(0))],
                [(f_stranger, _unit(2))],
                [(f_owner, _unit(0))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame, self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)
        lock.hold("FACE LOCK", "Locked")

        self.assertTrue(svc._scan_step())
        self.clock.advance(0.5)
        self.assertTrue(svc._scan_step())
        self.clock.advance(1.5)
        self.assertTrue(svc._scan_step())

        self.assertTrue(lock.held_by_me())
        self.assertEqual(lock.releases, 0)

    def test_pin_release_pauses_auto_lock(self) -> None:
        self._enroll_owner()
        svc, lock, _, _ = self._make_service()
        lock.hold("FACE LOCK", "Locked")
        lock.release()  # external PIN unlock

        cont = svc._scan_step()

        self.assertFalse(cont)
        self.assertFalse(svc.status()["armed"])

    def test_watch_locks_when_away(self) -> None:
        self._enroll_owner()
        engine = FakeEngine([[], []])
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)

        svc._watch_step()
        self.assertFalse(lock.held_by_me())
        self.clock.advance(60.0)
        svc._watch_step()

        self.assertTrue(lock.held_by_me())
        self.assertEqual(lock.holds[-1], ("FACE LOCK", "Away — locked"))

    def test_watch_camera_none_pauses_and_logs_once(self) -> None:
        self._enroll_owner()
        cam = FakeCamera([None] * 10)
        svc, lock, _, _ = self._make_service(camera=cam)

        for _ in range(10):
            self.clock.advance(10.0)
            svc._watch_step()

        unavailable_logs = [m for m in self.logs if "camera unavailable" in m]
        self.assertEqual(len(unavailable_logs), 1, self.logs)
        self.assertFalse(lock.held_by_me())

    def test_watch_reserved_releases_camera_and_pauses_timer(self) -> None:
        self._enroll_owner()
        engine = FakeEngine([[], []])
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)

        svc._watch_step()  # opens camera at t=100
        self.assertFalse(cam.released)

        with cameras.reserve_camera("test"):
            svc._watch_step()
            self.assertTrue(cam.released)
            self.clock.advance(65.0)
            svc._watch_step()
            self.assertFalse(lock.held_by_me())

        svc._watch_step()
        self.assertFalse(lock.held_by_me())

    def test_classify_threshold_uses_sensitivity(self) -> None:
        from core.security.face_lock_service import FaceLockSettings

        self._enroll_owner()
        probe = _vec_with_cos(0.45)
        face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [(face, probe)],
                [(face, probe)],
                [],
            ]
        )
        svc, _, _, _ = self._make_service(
            engine=engine,
            settings=FaceLockSettings(sensitivity=Sensitivity.BALANCED),
        )
        self.assertEqual(svc.classify(self.frame), Observation.OWNER)

        svc.apply_settings(FaceLockSettings(sensitivity=Sensitivity.STRICT))
        self.assertEqual(svc.classify(self.frame), Observation.STRANGER)

        self.assertEqual(svc.classify(self.frame), Observation.EMPTY)

    def test_enroll_saves_five_samples(self) -> None:
        face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(face, _unit(i))] for i in range(5)])
        cam = FakeCamera([self.frame] * 20)

        def fake_sleep(dt: float) -> None:
            self.clock.advance(max(0.6, dt))

        svc, _, enroll_lock, _ = self._make_service(engine=engine, camera=cam, sleep=fake_sleep)
        ok, msg = svc.enroll()

        self.assertTrue(ok, msg)
        profile = self.store.load()
        self.assertIsNotNone(profile)
        self.assertEqual(len(profile.samples), 5)
        self.assertFalse(enroll_lock.held_by_me())
        self.assertEqual(enroll_lock.releases, 1)
        self.assertTrue(cam.released)

    def test_enroll_rejects_multiple_faces(self) -> None:
        f1 = Face(box=(0, 0, 10, 10), score=0.95)
        f2 = Face(box=(20, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(f1, _unit(0)), (f2, _unit(1))]] * 40)
        cam = FakeCamera([self.frame] * 40)

        def fake_sleep(_dt: float) -> None:
            self.clock.advance(1.0)

        svc, _, enroll_lock, _ = self._make_service(engine=engine, camera=cam, sleep=fake_sleep)
        ok, msg = svc.enroll()

        self.assertFalse(ok)
        self.assertIn("Multiple", msg)
        self.assertFalse(self.store.exists())
        self.assertFalse(enroll_lock.held_by_me())
        self.assertTrue(cam.released)

    def test_settings_from_plugin_config_tolerates_strings(self) -> None:
        from core.security.face_lock_service import FaceLockSettings

        s = FaceLockSettings.from_plugin_config(
            {
                "lock_on_startup": False,
                "auto_lock_enabled": "false",
                "away_timeout": "120",
                "sensitivity": "Strict",
            }
        )
        self.assertFalse(s.lock_on_startup)
        self.assertFalse(s.auto_lock_enabled)
        self.assertEqual(s.away_timeout, 120.0)
        self.assertEqual(s.sensitivity, Sensitivity.STRICT)

        defaults = FaceLockSettings.from_plugin_config({})
        self.assertTrue(defaults.lock_on_startup)
        self.assertTrue(defaults.auto_lock_enabled)
        self.assertEqual(defaults.away_timeout, 60.0)
        self.assertEqual(defaults.sensitivity, Sensitivity.BALANCED)

    def test_cv2_not_imported_at_module_level(self) -> None:
        root = str(Path(__file__).resolve().parents[2])
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, core.security.face_lock_service; assert 'cv2' not in sys.modules",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_encode_jpeg_resizes_wide_frames_to_480px(self) -> None:
        import cv2
        from core.security.face_lock_service import _encode_jpeg

        wide = np.zeros((480, 640, 3), dtype=np.uint8)
        jpg = _encode_jpeg(wide)
        self.assertTrue(jpg.startswith(b"\xff\xd8"))
        decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape[1], 480)
        self.assertEqual(decoded.shape[0], 360)

    def test_watch_step_rechecks_reservation_after_classify(self) -> None:
        self._enroll_owner()
        cam = FakeCamera([self.frame])
        res_ctx = None

        class ReservingEngine(FakeEngine):
            def detect(self, frame):
                nonlocal res_ctx
                res_ctx = cameras.reserve_camera("vision")
                res_ctx.__enter__()
                return []

        svc, lock, _, _ = self._make_service(engine=ReservingEngine(), camera=cam)
        try:
            self.clock.advance(100.0)
            svc._watch_step()
            self.assertTrue(cam.released)
            self.assertFalse(lock.held_by_me())
            self.assertEqual(svc.status()["camera"], "reserved")
        finally:
            if res_ctx is not None:
                res_ctx.__exit__(None, None, None)

    def test_watch_step_does_not_lock_if_enrolling_starts_during_classify(self) -> None:
        self._enroll_owner()
        cam = FakeCamera([self.frame, self.frame])

        class EnrollingEngine(FakeEngine):
            def __init__(self, svc_ref):
                super().__init__([[], []])
                self.svc_ref = svc_ref
                self.calls = 0

            def detect(self, frame):
                self.calls += 1
                if self.calls == 2:
                    self.svc_ref[0]._enrolling.set()
                return []

        svc_box = []
        svc, lock, _, _ = self._make_service(engine=EnrollingEngine(svc_box), camera=cam)
        svc_box.append(svc)
        svc._watch_step()
        self.clock.advance(100.0)
        svc._watch_step()
        self.assertFalse(lock.held_by_me())

    def test_run_loop_releases_camera_before_wait_when_reserved(self) -> None:
        self._enroll_owner()
        cam = FakeCamera([self.frame])
        svc, _, _, _ = self._make_service(camera=cam)
        svc._camera = cam
        events: list[tuple[str, bool]] = []

        orig_wait = svc._stop_event.wait

        def spy_wait(timeout=None):
            events.append(("wait", cam.released))
            svc._stop_event.set()
            return True

        svc._stop_event.wait = spy_wait  # type: ignore[method-assign]
        try:
            with cameras.reserve_camera("vision"):
                svc._run_loop()
            self.assertEqual(events, [("wait", True)])
        finally:
            svc._stop_event.wait = orig_wait  # type: ignore[method-assign]

    def test_enroll_does_not_hold_cam_lock_across_capture_loop(self) -> None:
        face = Face(box=(0, 0, 10, 10), score=0.95)
        svc_box: list = []
        observed: list[tuple[bool, str]] = []

        class ProbeCamera(FakeCamera):
            def read(self):
                svc_ref = svc_box[0]
                acquired = svc_ref._cam_lock.acquire(blocking=False)
                if acquired:
                    svc_ref._cam_lock.release()
                observed.append((acquired, svc_ref.status()["camera"]))
                return super().read()

        cam = ProbeCamera([self.frame] * 20)
        engine = FakeEngine([[(face, _unit(i))] for i in range(5)])
        svc, _, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            sleep=lambda dt: self.clock.advance(max(0.6, dt)),
        )
        svc_box.append(svc)
        ok, _ = svc.enroll()
        self.assertTrue(ok)
        self.assertTrue(observed)
        for acquired, cam_state in observed:
            self.assertTrue(acquired)
            self.assertEqual(cam_state, "active")

    def test_run_loop_rate_limits_missing_engine_error_log(self) -> None:
        from core.security.face_lock_service import FaceLockService, FaceLockSettings

        self._enroll_owner()
        lock = FakeLock(fallback=True)
        cam = FakeCamera([self.frame] * 10)
        iters = {"count": 0}

        def failing_engine():
            raise FileNotFoundError("missing yunet.onnx")

        svc = FaceLockService(
            engine_factory=failing_engine,
            store=self.store,
            lock=lock,
            clock=self.clock,
            camera_factory=lambda: cam,
            settings=FaceLockSettings(),
            log=self.logs.append,
            enroll_lock=FakeLock(fallback=False),
            sleep=lambda _dt: None,
        )

        def fake_wait(timeout=None):
            iters["count"] += 1
            if iters["count"] == 3:
                self.clock.advance(61.0)
            if iters["count"] >= 5:
                svc._stop_event.set()
                return True
            return False

        svc._stop_event.wait = fake_wait  # type: ignore[method-assign]
        svc._run_loop()
        err_logs = [m for m in self.logs if "missing yunet.onnx" in m]
        self.assertEqual(len(err_logs), 2, self.logs)


class PhoneRelayGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        inputlock._reset_for_tests()

    def tearDown(self) -> None:
        inputlock._reset_for_tests()

    def test_relay_phone_audio_drops_when_inputlock_held(self) -> None:
        import threading
        from types import SimpleNamespace
        from main import JarvisLive

        async def _run() -> tuple[int, int]:
            q: asyncio.Queue[bytes] = asyncio.Queue()
            out_q: asyncio.Queue[bytes] = asyncio.Queue()
            fake_self = SimpleNamespace(
                _dashboard=SimpleNamespace(_phone_audio_queue=q),
                _phone_active=False,
                _speaking_lock=threading.Lock(),
                _is_speaking=False,
                ui=SimpleNamespace(muted=False),
                out_queue=out_q,
            )

            inputlock.hold("face_lock", "FACE LOCK", "Locked")
            await q.put(b"chunk-while-locked")
            task = asyncio.create_task(JarvisLive._relay_phone_audio(fake_self))
            await asyncio.sleep(0.05)
            locked_count = out_q.qsize()

            inputlock.release("face_lock")
            await q.put(b"chunk-when-unlocked")
            await asyncio.sleep(0.05)
            unlocked_count = out_q.qsize()

            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return locked_count, unlocked_count

        locked_count, unlocked_count = asyncio.run(_run())
        self.assertEqual(locked_count, 0)
        self.assertEqual(unlocked_count, 1)


if __name__ == "__main__":
    unittest.main()
