"""Tests for PresenceMonitor auto-lock state machine."""

from __future__ import annotations

import unittest

from core.security.presence import Decision, Observation, PresenceMonitor
from tests.security.fakes import FakeClock


class PresenceMonitorTests(unittest.TestCase):
    def test_empty_desk_locks_at_away_timeout(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        clock.advance(59.9)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(0.1)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

    def test_owner_resets_away_timer(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        clock.advance(50.0)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(5.0)  # t=55
        self.assertEqual(monitor.observe(Observation.OWNER), Decision.NONE)

        clock.advance(55.0)  # t=110 (55s since owner)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(5.0)  # t=115 (60s since owner)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

    def test_stranger_locks_after_10s_dwell(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)
        for _ in range(19):  # up to t=9.5
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)

        clock.advance(0.5)  # t=10.0
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.LOCK)

    def test_stranger_brief_miss_keeps_dwell(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        # STRANGER 0..4
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)
        for _ in range(8):
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)

        # EMPTY 4.5 & 5.0 (within 1.5s miss_tolerance)
        clock.advance(0.5)  # 4.5
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)
        clock.advance(0.5)  # 5.0
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        # STRANGER 5.5..9.5 -> NONE, then 10.0 -> LOCK
        for _ in range(9):  # 5.5..9.5
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)

        clock.advance(0.5)  # 10.0
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.LOCK)

    def test_stranger_long_miss_restarts_dwell(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        # STRANGER 0..4
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)
        for _ in range(8):
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)

        # EMPTY 4.5..6.5 (2.5s > 1.5s miss_tolerance)
        for _ in range(5):
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        # STRANGER from 7.0..16.5 -> NONE (restarted at 7.0)
        clock.advance(0.5)  # 7.0
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)
        for _ in range(19):  # 7.5..16.5
            clock.advance(0.5)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)

        clock.advance(0.5)  # 17.0
        self.assertEqual(monitor.observe(Observation.STRANGER), Decision.LOCK)

    def test_owner_with_stranger_never_locks(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        for step in range(240):  # 120s at 0.5s intervals
            obs = Observation.OWNER if step % 2 == 0 else Observation.STRANGER
            self.assertEqual(monitor.observe(obs), Decision.NONE)
            clock.advance(0.5)

    def test_no_pin_never_locks(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: False)

        for _ in range(60):  # EMPTY up to t=600
            clock.advance(10.0)
            self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        for _ in range(40):  # STRANGER for 20s (> stranger_dwell)
            self.assertEqual(monitor.observe(Observation.STRANGER), Decision.NONE)
            clock.advance(0.5)

    def test_pin_unlock_pauses_until_owner(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        monitor.pause_until_owner()
        self.assertFalse(monitor.armed)

        for _ in range(60):  # EMPTY to 600
            clock.advance(10.0)
            self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        self.assertEqual(monitor.observe(Observation.OWNER), Decision.NONE)
        self.assertTrue(monitor.armed)

        clock.advance(59.9)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)
        clock.advance(0.1)  # +60 since OWNER
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

    def test_camera_unavailable_pauses_timers(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        clock.advance(15.0)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(15.0)  # t=30
        self.assertEqual(
            monitor.observe(Observation.UNAVAILABLE),
            Decision.NOTIFY_CAMERA_PAUSED,
        )

        clock.advance(120.0)  # t=150
        self.assertEqual(monitor.observe(Observation.UNAVAILABLE), Decision.NONE)

        clock.advance(150.0)  # t=300
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(29.9)  # t=329.9
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(0.1)  # t=330.0 (30s before + 30s after = 60s)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

    def test_reservation_pauses_timers(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        clock.advance(15.0)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(15.0)  # t=30
        self.assertEqual(monitor.observe(Observation.RESERVED), Decision.NONE)

        clock.advance(120.0)  # t=150
        self.assertEqual(monitor.observe(Observation.RESERVED), Decision.NONE)

        clock.advance(150.0)  # t=300
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(29.9)  # t=329.9
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(0.1)  # t=330.0
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

    def test_lock_emitted_once(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)

        clock.advance(60.0)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)

        clock.advance(1.0)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

    def test_set_away_timeout_applies(self) -> None:
        clock = FakeClock(0.0)
        monitor = PresenceMonitor(clock=clock, can_lock=lambda: True)
        monitor.set_away_timeout(30)

        clock.advance(29.9)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.NONE)

        clock.advance(0.1)
        self.assertEqual(monitor.observe(Observation.EMPTY), Decision.LOCK)


if __name__ == "__main__":
    unittest.main()
