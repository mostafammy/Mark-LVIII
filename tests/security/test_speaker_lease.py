"""Tests for VoiceThresholdPolicy, SpeakerLease, and voice_lock_debug config flag."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.security.identity import ANONYMOUS_GUEST, OWNER_DEFAULT, IdentityMatch
from core.security.person_store import Role
from core.security.sensitivity import (
    VOICE_POLICIES,
    VOICE_THRESHOLDS,
    Sensitivity,
    VoiceThresholdPolicy,
)
from core.security.speaker_lease import SpeakerLease
from memory import config_manager


OWNER_HIGH = IdentityMatch("owner", "Owner", Role.OWNER, 0.72)
OWNER_SHORT = IdentityMatch("owner", "Owner", Role.OWNER, 0.40)
OWNER_TOO_LOW = IdentityMatch("owner", "Owner", Role.OWNER, 0.35)
GUEST_MATCH = IdentityMatch("alex", "Alex", Role.GUEST, 0.65)
SPOOFED_ROLE_OWNER = IdentityMatch("owner", "Owner", Role.GUEST, 0.65)


class VoiceThresholdPolicyTests(unittest.TestCase):
    def test_voice_policies_match_spec_and_drive_voice_thresholds(self) -> None:
        expected = {
            Sensitivity.STANDARD: VoiceThresholdPolicy(
                accept=0.40, hard_reject=0.22, wake=0.36, lease_short=0.34
            ),
            Sensitivity.BALANCED: VoiceThresholdPolicy(
                accept=0.46, hard_reject=0.26, wake=0.42, lease_short=0.39
            ),
            Sensitivity.STRICT: VoiceThresholdPolicy(
                accept=0.54, hard_reject=0.32, wake=0.50, lease_short=0.47
            ),
        }
        self.assertEqual(set(VOICE_POLICIES.keys()), set(expected.keys()))
        for sens, policy in expected.items():
            self.assertEqual(VOICE_POLICIES[sens], policy)
            self.assertEqual(VOICE_THRESHOLDS[sens], policy.accept)


class SpeakerLeaseTests(unittest.TestCase):
    def test_lease_grants_and_allows_short_same_speaker_until_expiry(self) -> None:
        lease = SpeakerLease(lease_s=15.0, short_utterance_s=0.85, multi_speaker_margin=0.05)
        self.assertIsNone(lease.active_speaker(now=100.0))

        self.assertTrue(lease.grant(OWNER_HIGH, now=100.0))
        self.assertEqual(lease.active_speaker(now=114.9), OWNER_HIGH)

        short_thr = VOICE_POLICIES[Sensitivity.BALANCED].lease_short
        self.assertTrue(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.50,
                threshold=short_thr,
                now=110.0,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertFalse(
            lease.allows_short_match(
                OWNER_TOO_LOW,
                speech_s=0.50,
                threshold=short_thr,
                now=110.0,
                viewer=None,
            )
        )

        # At exact expiry boundary (now >= expires_at), lease expires and clears.
        self.assertIsNone(lease.active_speaker(now=115.0))
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.50,
                threshold=short_thr,
                now=115.0,
                viewer=OWNER_DEFAULT,
            )
        )

    def test_lease_rejects_grant_when_multi_speaker_margin_too_small(self) -> None:
        lease = SpeakerLease(lease_s=15.0, short_utterance_s=0.85, multi_speaker_margin=0.05)
        ambiguous = IdentityMatch("owner", "Owner", Role.OWNER, 0.50)

        self.assertFalse(lease.grant(ambiguous, now=10.0, second_best_score=0.46))
        self.assertIsNone(lease.active_speaker(now=10.0))

        # Exact margin 0.05 succeeds (accounting for IEEE-754 float subtraction)
        clear = IdentityMatch("owner", "Owner", Role.OWNER, 0.55)
        self.assertTrue(lease.grant(clear, now=10.0, second_best_score=0.49))
        self.assertEqual(lease.active_speaker(now=10.0), clear)

        # Anonymous guest never receives a lease.
        fresh = SpeakerLease()
        self.assertFalse(fresh.grant(ANONYMOUS_GUEST, now=10.0))
        self.assertIsNone(fresh.active_speaker(now=10.0))

    def test_lease_rejects_different_speaker_and_revokes_on_stranger_face(self) -> None:
        lease = SpeakerLease()
        short_thr = VOICE_POLICIES[Sensitivity.BALANCED].lease_short
        self.assertTrue(lease.grant(OWNER_HIGH, now=10.0))

        # Different person fails without revoking owner's lease.
        self.assertFalse(
            lease.allows_short_match(
                GUEST_MATCH,
                speech_s=0.50,
                threshold=short_thr,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertEqual(lease.active_speaker(now=12.0), OWNER_HIGH)

        # Role mismatch even with same person_id is rejected.
        self.assertFalse(
            lease.allows_short_match(
                SPOOFED_ROLE_OWNER,
                speech_s=0.50,
                threshold=short_thr,
                now=12.5,
                viewer=OWNER_DEFAULT,
            )
        )

        # Face Lock stranger (ANONYMOUS_GUEST) fails AND revokes the active lease.
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.50,
                threshold=short_thr,
                now=13.0,
                viewer=ANONYMOUS_GUEST,
            )
        )
        self.assertIsNone(lease.active_speaker(now=13.1))

    def test_lease_rejects_long_utterance_shortcut(self) -> None:
        lease = SpeakerLease(lease_s=15.0, short_utterance_s=0.85, multi_speaker_margin=0.05)
        short_thr = VOICE_POLICIES[Sensitivity.BALANCED].lease_short
        self.assertTrue(lease.grant(OWNER_HIGH, now=10.0))

        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.85,
                threshold=short_thr,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=1.20,
                threshold=short_thr,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )

    def test_nan_inputs_fail_closed(self) -> None:
        lease = SpeakerLease(lease_s=15.0, short_utterance_s=0.85, multi_speaker_margin=0.05)
        short_thr = VOICE_POLICIES[Sensitivity.BALANCED].lease_short
        nan_match = IdentityMatch("owner", "Owner", Role.OWNER, math.nan)

        self.assertFalse(lease.grant(OWNER_HIGH, now=math.nan))
        self.assertFalse(lease.grant(nan_match, now=10.0))
        self.assertFalse(lease.grant(OWNER_HIGH, now=10.0, second_best_score=math.nan))
        self.assertIsNone(lease.active_speaker(now=10.0))

        self.assertTrue(lease.grant(OWNER_HIGH, now=10.0))
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=math.nan,
                threshold=short_thr,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertFalse(
            lease.allows_short_match(
                nan_match,
                speech_s=0.50,
                threshold=short_thr,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.50,
                threshold=math.nan,
                now=12.0,
                viewer=OWNER_DEFAULT,
            )
        )
        # Lease is still active until a non-finite `now` expires it.
        self.assertEqual(lease.active_speaker(now=12.0), OWNER_HIGH)
        self.assertFalse(
            lease.allows_short_match(
                OWNER_SHORT,
                speech_s=0.50,
                threshold=short_thr,
                now=math.nan,
                viewer=OWNER_DEFAULT,
            )
        )
        self.assertIsNone(lease.active_speaker(now=12.0))

        self.assertTrue(lease.grant(OWNER_HIGH, now=20.0))
        self.assertIsNone(lease.active_speaker(now=math.nan))
        self.assertIsNone(lease.active_speaker(now=21.0))


class ConfigVoiceLockDebugTests(unittest.TestCase):
    def test_config_manager_voice_lock_debug_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            cfg_file = cfg_dir / "api_keys.json"
            with (
                patch.object(config_manager, "CONFIG_DIR", cfg_dir),
                patch.object(config_manager, "CONFIG_FILE", cfg_file),
            ):
                self.assertFalse(config_manager.get_voice_lock_debug())
                config_manager.save_voice_lock_debug(True)
                self.assertTrue(config_manager.get_voice_lock_debug())
                config_manager.save_voice_lock_debug(False)
                self.assertFalse(config_manager.get_voice_lock_debug())


if __name__ == "__main__":
    unittest.main()
