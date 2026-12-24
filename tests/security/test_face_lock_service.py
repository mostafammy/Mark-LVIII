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
from core.security.identity import (
    ANONYMOUS_GUEST,
    IdentityContext,
    IdentityMatch,
    OWNER_DEFAULT,
)
from core.security.person_store import PersonStore, Role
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

    def test_on_wake_and_empty_frame_clear_preview(self) -> None:
        wakes: list[str] = []
        frames: list[bytes] = []
        inputlock.bind_screen(lambda _s: None, lambda: None, frames.append)
        inputlock.on_wake(lambda: wakes.append("ok"))
        inputlock.hold("face_lock", "FACE LOCK", "Locked")

        inputlock.frame("face_lock", b"jpg-bytes")
        inputlock.frame("face_lock", b"")
        inputlock.request_wake()

        self.assertEqual(frames, [b"jpg-bytes", b""])
        self.assertEqual(wakes, ["ok"])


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
        idle_seconds=None,
        scan_window_s=12.0,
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
                idle_seconds=idle_seconds,
                scan_window_s=scan_window_s,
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

    def test_hybrid_idle_below_timeout_never_opens_camera(self) -> None:
        self._enroll_owner()
        opened = {"count": 0}

        def cam_factory():
            opened["count"] += 1
            return FakeCamera([self.frame])

        svc, lock, _, _ = self._make_service(
            camera_factory=cam_factory,
            idle_seconds=lambda: 30.0,
        )
        svc._watch_step()

        self.assertEqual(opened["count"], 0)
        self.assertFalse(lock.held_by_me())

    def test_hybrid_idle_owner_present_releases_and_snoozes(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(owner_face, _unit(0))]])
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            idle_seconds=lambda: 65.0,
        )

        svc._watch_step()
        self.assertEqual(cam.reads, 1)
        self.assertTrue(cam.released)
        self.assertFalse(lock.held_by_me())

        self.clock.advance(59.0)
        svc._watch_step()
        self.assertEqual(cam.reads, 1)  # still snoozed

        self.clock.advance(2.0)
        svc._watch_step()
        self.assertEqual(cam.reads, 2)  # re-checked after away_timeout
        self.assertFalse(lock.held_by_me())

    def test_hybrid_idle_empty_locks_and_releases_camera(self) -> None:
        self._enroll_owner()
        engine = FakeEngine([[]])
        cam = FakeCamera([self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            idle_seconds=lambda: 60.0,
        )

        svc._watch_step()
        self.assertTrue(cam.released)
        self.assertTrue(lock.held_by_me())
        self.assertEqual(lock.holds[-1], ("FACE LOCK", "Away — locked"))

    def test_hybrid_idle_stranger_locks_and_releases_camera(self) -> None:
        self._enroll_owner()
        stranger_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(stranger_face, _unit(3))]])
        cam = FakeCamera([self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            idle_seconds=lambda: 60.0,
        )

        svc._watch_step()
        self.assertTrue(cam.released)
        self.assertTrue(lock.held_by_me())
        self.assertEqual(lock.holds[-1], ("FACE LOCK", "Stranger detected — locked"))

    def test_hybrid_idle_unavailable_logs_once_and_does_not_lock(self) -> None:
        self._enroll_owner()
        cam = FakeCamera([None] * 10)
        svc, lock, _, _ = self._make_service(
            camera=cam,
            idle_seconds=lambda: 65.0,
        )

        svc._watch_step()
        self.clock.advance(61.0)
        svc._watch_step()

        self.assertTrue(cam.released)
        self.assertFalse(lock.held_by_me())
        unavailable_logs = [m for m in self.logs if "camera unavailable" in m]
        self.assertEqual(len(unavailable_logs), 1, self.logs)

    def test_hybrid_pin_unlock_disarmed_does_not_lock_and_rearms_on_owner(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        stranger_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [],
                [(stranger_face, _unit(3))],
                [(owner_face, _unit(0))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame, self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            idle_seconds=lambda: 120.0,
        )
        lock.hold("FACE LOCK", "Locked")
        lock.release()  # external PIN unlock
        svc._scan_step()  # disarms monitor

        self.assertFalse(svc.status()["armed"])

        # EMPTY while disarmed: does not lock.
        svc._watch_step()
        self.assertFalse(lock.held_by_me())
        self.assertFalse(svc.status()["armed"])

        # STRANGER while disarmed: still does not lock.
        self.clock.advance(61.0)
        svc._watch_step()
        self.assertFalse(lock.held_by_me())
        self.assertFalse(svc.status()["armed"])

        # OWNER seen: re-arms auto-lock.
        self.clock.advance(61.0)
        svc._watch_step()
        self.assertFalse(lock.held_by_me())
        self.assertTrue(svc.status()["armed"])

    def test_hybrid_return_from_pause_checks_face_and_locks_stranger(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        stranger_face = Face(box=(0, 0, 10, 10), score=0.95)
        idle_val = {"s": 5.0}
        engine = FakeEngine(
            [
                [(owner_face, _unit(0))],
                [(stranger_face, _unit(3))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            idle_seconds=lambda: idle_val["s"],
        )

        # Continuous activity below 15s never opens the camera.
        svc._watch_step()
        idle_val["s"] = 10.0
        svc._watch_step()
        idle_val["s"] = 0.2
        svc._watch_step()
        self.assertEqual(cam.reads, 0)

        # Pause >= 15s then resume -> verifies owner, logs, stays unlocked.
        idle_val["s"] = 20.0
        svc._watch_step()
        self.assertEqual(cam.reads, 0)
        idle_val["s"] = 0.1
        svc._watch_step()
        self.assertEqual(cam.reads, 1)
        self.assertTrue(cam.released)
        self.assertFalse(lock.held_by_me())
        self.assertTrue(any("activity_resumed" in m for m in self.logs), self.logs)

        # Second pause >= 15s then stranger moves mouse -> locks.
        idle_val["s"] = 18.0
        svc._watch_step()
        idle_val["s"] = 0.0
        svc._watch_step()
        self.assertEqual(cam.reads, 2)
        self.assertTrue(cam.released)
        self.assertTrue(lock.held_by_me())
        self.assertEqual(lock.holds[-1], ("FACE LOCK", "Unrecognized person — locked"))

    def test_trigger_verification_cooldown_and_async_lock(self) -> None:
        self._enroll_owner()
        stranger_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(stranger_face, _unit(3))]])
        cam = FakeCamera([self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)

        started = svc.trigger_verification("unknown_voice", lock_on_stranger=True, lock_on_empty=True, cooldown_s=8.0)
        self.assertTrue(started)
        # Wait briefly for daemon worker to finish.
        deadline = 50
        while not lock.held_by_me() and deadline > 0:
            import time as _t
            _t.sleep(0.01)
            deadline -= 1
        self.assertTrue(lock.held_by_me())

        # Unlock and confirm cooldown suppresses an immediate repeat trigger.
        lock.release()
        self.clock.advance(2.0)
        self.assertFalse(svc.trigger_verification("unknown_voice", cooldown_s=8.0))

    def test_verify_for_sensitive_tool_freshness_and_stranger_block(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        stranger_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [(owner_face, _unit(0))],
                [(stranger_face, _unit(3))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame])
        svc, lock, _, _ = self._make_service(engine=engine, camera=cam)

        # Initially stale -> opens camera, verifies owner.
        self.assertTrue(svc.needs_step_up())
        ok, match = svc.verify_for_sensitive_tool("file_controller")
        self.assertTrue(ok)
        self.assertIsNotNone(match)
        self.assertEqual(cam.reads, 1)
        self.assertTrue(cam.released)

        # Within 2-minute freshness window -> skips camera.
        self.clock.advance(60.0)
        self.assertFalse(svc.needs_step_up())
        ok2, _ = svc.verify_for_sensitive_tool("file_controller")
        self.assertTrue(ok2)
        self.assertEqual(cam.reads, 1)

        # Past 2-minute freshness window -> checks again and blocks stranger.
        self.clock.advance(65.0)
        self.assertTrue(svc.needs_step_up())
        ok3, match3 = svc.verify_for_sensitive_tool("computer_settings")
        self.assertFalse(ok3)
        self.assertEqual(match3.person_id, "guest")
        self.assertEqual(cam.reads, 2)
        self.assertTrue(lock.held_by_me())

    def test_scan_window_pauses_clears_preview_and_wakes_to_unlock(self) -> None:
        self._enroll_owner()
        owner_face = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine(
            [
                [],
                [(owner_face, _unit(0))],
                [(owner_face, _unit(0))],
            ]
        )
        cam = FakeCamera([self.frame, self.frame, self.frame])
        svc, lock, _, _ = self._make_service(
            engine=engine,
            camera=cam,
            scan_window_s=5.0,
        )
        svc.start(run_loop=False)

        self.assertTrue(svc._scan_step())
        self.assertEqual(cam.reads, 1)

        self.clock.advance(5.1)
        self.assertTrue(svc._scan_step())
        self.assertTrue(cam.released)
        self.assertTrue(svc.status()["scan_paused"])
        self.assertEqual(lock.frames[-1], b"")
        self.assertIn("Camera paused", lock.lines[-1][0])

        # While paused, no camera reads occur.
        self.assertTrue(svc._scan_step())
        self.assertEqual(cam.reads, 1)

        # Wake resumes scanning and unlocks after 2 owner frames.
        svc.wake_scan()
        self.assertFalse(svc.status()["scan_paused"])
        self.assertTrue(svc._scan_step())
        self.clock.advance(0.2)
        self.assertFalse(svc._scan_step())
        self.assertFalse(lock.held_by_me())
        self.assertEqual(lock.releases, 1)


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
                _identity_ctx=IdentityContext(),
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


class MultiPersonFaceLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clock = FakeClock(1_700_000_000.0)
        self.frame = np.zeros((16, 16, 3), dtype=np.uint8)
        self.store = ProfileStore(self.root / "owner_face.json", "face", "sface_test", 128)
        self.person_store = PersonStore(
            self.root / "security_profiles.json",
            face_model_id="sface_test",
            face_dim=128,
            voice_model_id="wespeaker_test",
            voice_dim=8,
            clock=self.clock,
        )
        self.identity_ctx = IdentityContext()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _svc(self, engine, cam, lock=None):
        from core.security.face_lock_service import FaceLockService, FaceLockSettings

        l = lock or FakeLock(fallback=True)
        return (
            FaceLockService(
                engine_factory=lambda: engine,
                store=self.store,
                lock=l,
                clock=self.clock,
                camera_factory=lambda: cam,
                settings=FaceLockSettings(),
                enroll_lock=FakeLock(fallback=False),
                sleep=lambda _dt: None,
                person_store=self.person_store,
                identity_ctx=self.identity_ctx,
            ),
            l,
        )

    def test_multi_person_unlock_requires_same_person_two_consecutive_frames(self) -> None:
        self.person_store.set_face("owner", [_unit(0)])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_face(alex.person_id, [_unit(1)], name="Alex", role=Role.GUEST)
        f = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(f, _unit(0))], [(f, _unit(1))], [(f, _unit(1))]])
        cam = FakeCamera([self.frame] * 5)
        svc, lock = self._svc(engine, cam)
        lock.hold("FACE LOCK", "Locked")

        self.assertTrue(svc._scan_step())   # owner (streak 1)
        self.assertTrue(lock.held_by_me())
        self.assertTrue(svc._scan_step())   # alex (resets streak to 1)
        self.assertTrue(lock.held_by_me())
        self.clock.advance(0.2)
        self.assertFalse(svc._scan_step())  # alex (streak 2 -> unlocks)
        self.assertFalse(lock.held_by_me())
        self.assertEqual(self.identity_ctx.viewer().person_id, alex.person_id)
        self.assertIn("Welcome back, Alex", lock.lines[-1][0])

    def test_multi_person_prefers_owner_when_owner_and_guest_both_visible(self) -> None:
        self.person_store.set_face("owner", [_unit(0)])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_face(alex.person_id, [_unit(1)], name="Alex", role=Role.GUEST)
        f1 = Face(box=(0, 0, 10, 10), score=0.95)
        f2 = Face(box=(10, 0, 20, 10), score=0.95)
        engine = FakeEngine([[(f1, _unit(1)), (f2, _unit(0))]])
        svc, _ = self._svc(engine, FakeCamera([self.frame]))
        obs, match = svc.classify_identity(self.frame)
        self.assertEqual(obs, Observation.OWNER)
        self.assertEqual(match.person_id, "owner")

    def test_empty_frame_does_not_escalate_guest_to_owner(self) -> None:
        self.person_store.set_face("owner", [_unit(0)])
        alex = self.person_store.upsert_person("Alex", Role.GUEST)
        self.person_store.set_face(alex.person_id, [_unit(1)], name="Alex", role=Role.GUEST)
        self.identity_ctx.set_viewer(IdentityMatch(alex.person_id, "Alex", Role.GUEST, 0.9))
        engine = FakeEngine([[]])
        svc, _ = self._svc(engine, FakeCamera([self.frame]))
        svc._watch_step()
        self.assertEqual(self.identity_ctx.viewer().person_id, alex.person_id)

    def test_stranger_frame_downgrades_viewer_to_anonymous_guest(self) -> None:
        self.person_store.set_face("owner", [_unit(0)])
        self.identity_ctx.set_viewer(OWNER_DEFAULT)
        f = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(f, _unit(3))]])
        svc, _ = self._svc(engine, FakeCamera([self.frame]))
        svc._watch_step()
        self.assertEqual(self.identity_ctx.viewer(), ANONYMOUS_GUEST)

    def test_enroll_person_requires_owner_face_first(self) -> None:
        svc, _ = self._svc(FakeEngine([]), FakeCamera([self.frame]))
        ok, msg = svc.enroll_person("alex", "Alex", Role.GUEST)
        self.assertFalse(ok)
        self.assertIn("owner", msg.lower())

    def test_enroll_person_saves_guest_face_with_expiry(self) -> None:
        self.person_store.set_face("owner", [_unit(0)])
        f = Face(box=(0, 0, 10, 10), score=0.95)
        engine = FakeEngine([[(f, _unit(2))]] * 6)
        cam = FakeCamera([self.frame] * 10)
        svc, _ = self._svc(engine, cam)
        exp = self.clock.now() + 86400.0
        def _advance(_dt: float) -> None:
            self.clock.advance(0.7)
        svc._sleep = _advance
        ok, msg = svc.enroll_person("alex", "Alex", Role.GUEST, expires_at=exp, notes="Friend")
        self.assertTrue(ok, msg)
        rec = self.person_store.get("alex")
        self.assertIsNotNone(rec)
        self.assertIsNotNone(rec.face)
        self.assertEqual(rec.expires_at, exp)
        self.assertEqual(rec.notes, "Friend")


if __name__ == "__main__":
    unittest.main()
