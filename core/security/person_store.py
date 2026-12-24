"""Multi-person biometric profile repository with legacy owner migration and expiry."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Sequence
import unicodedata

import numpy as np

from core.security.ports import Clock
from core.security.profile_store import (
    BiometricProfile,
    ProfileStore,
    SCHEMA_VERSION,
    _is_exact_int,
    _to_unit_vector,
)
from core.security.vectors import centroid

OWNER_ID = "owner"
OWNER_NAME = "Owner"
_MAX_NOTES_LEN = 400


class Role(str, Enum):
    """Authorization role assigned to a recognized person."""

    OWNER = "owner"
    TRUSTED = "trusted"
    GUEST = "guest"

    @classmethod
    def parse(cls, value: Any) -> Role:
        """Parse a role string case-insensitively, defaulting to GUEST."""
        if isinstance(value, cls):
            return value
        norm = str(value or "").strip().lower()
        for member in cls:
            if member.value == norm:
                return member
        return cls.GUEST


@dataclass(frozen=True)
class PersonRecord:
    """Immutable snapshot of a known person and their optional biometrics."""

    person_id: str
    name: str
    role: Role
    created_at: float
    expires_at: float | None = None
    session_only: bool = False
    notes: str = ""
    face: BiometricProfile | None = None
    voice: BiometricProfile | None = None
    allowed_tools: tuple[str, ...] | None = None


def slugify(name: str) -> str:
    """Normalize a display name to a safe lowercase ASCII slug, never 'owner'."""
    norm = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", norm.lower()).strip("_")
    if not slug or slug == OWNER_ID:
        return "person"
    return slug


def _wall_now(clock: Clock | None) -> float:
    return time.time() if clock is None else float(clock.now())


def _normalize_notes(notes: str | None) -> str:
    text = " ".join(str(notes or "").split())
    if len(text) > _MAX_NOTES_LEN:
        return text[:_MAX_NOTES_LEN].rstrip()
    return text


def _normalize_allowed_tools(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [s.strip().lower() for s in raw.split(",") if s.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(s).strip().lower() for s in raw if str(s).strip()]
    else:
        return None
    return tuple(sorted(set(items)))


def _serialize_biometric(profile: BiometricProfile | None) -> dict[str, Any] | None:
    if profile is None:
        return None
    return {
        "schema": int(profile.schema),
        "kind": profile.kind,
        "model_id": profile.model_id,
        "dim": int(profile.dim),
        "created_at": float(profile.created_at),
        "samples": [s.tolist() for s in profile.samples],
        "centroid": profile.centroid.tolist(),
    }


def _deserialize_biometric(
    raw: Any,
    *,
    expected_kind: str,
    expected_model_id: str,
    expected_dim: int | None = None,
) -> BiometricProfile | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        if raw.get("kind") != expected_kind:
            raise ValueError(f"kind mismatch: {raw.get('kind')!r}")
        if raw.get("model_id") != expected_model_id:
            raise ValueError(f"model_id mismatch: {raw.get('model_id')!r}")
        dim = raw.get("dim")
        if not _is_exact_int(dim) or dim <= 0:
            raise ValueError(f"invalid dim: {dim!r}")
        if expected_dim is not None and dim != expected_dim:
            raise ValueError(f"dim mismatch: {dim!r} != {expected_dim!r}")
        created_at = raw.get("created_at")
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
            raise ValueError(f"invalid created_at: {created_at!r}")
        if not np.isfinite(float(created_at)):
            raise ValueError("created_at is not finite")
        raw_samples = raw.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise ValueError("samples must be a non-empty list")
        samples = tuple(
            _to_unit_vector(item, dim, f"samples[{idx}]")
            for idx, item in enumerate(raw_samples)
        )
        cent = _to_unit_vector(raw.get("centroid"), dim, "centroid")
        return BiometricProfile(
            kind=expected_kind,
            model_id=expected_model_id,
            dim=dim,
            samples=samples,
            centroid=cent,
            created_at=float(created_at),
            schema=SCHEMA_VERSION,
        )
    except (ValueError, TypeError) as exc:
        print(f"[Security] Ignoring invalid {expected_kind} biometric: {exc}")
        return None


def _build_biometric(
    samples: Sequence[np.ndarray],
    *,
    kind: str,
    model_id: str,
    dim: int,
    created_at: float,
) -> BiometricProfile:
    if len(samples) == 0:
        raise ValueError("Cannot save an empty sample list")
    norm_samples = tuple(
        _to_unit_vector(sample, dim, f"samples[{idx}]")
        for idx, sample in enumerate(samples)
    )
    cent = centroid(norm_samples)
    return BiometricProfile(
        kind=kind,
        model_id=model_id,
        dim=dim,
        samples=norm_samples,
        centroid=cent,
        created_at=created_at,
        schema=SCHEMA_VERSION,
    )


class PersonStore:
    """Thread-safe atomic repository for owner, trusted, and guest biometric profiles."""

    def __init__(
        self,
        path: Path | str,
        *,
        legacy_face_path: Path | str | None = None,
        legacy_voice_path: Path | str | None = None,
        face_model_id: str,
        face_dim: int = 128,
        voice_model_id: str,
        voice_dim: int = 256,
        clock: Clock | None = None,
    ) -> None:
        if not _is_exact_int(face_dim) or face_dim <= 0:
            raise ValueError(f"face_dim must be positive int, got {face_dim!r}")
        if not _is_exact_int(voice_dim) or voice_dim <= 0:
            raise ValueError(f"voice_dim must be positive int, got {voice_dim!r}")
        self.path = Path(path)
        self._legacy_face_path = Path(legacy_face_path) if legacy_face_path is not None else None
        self._legacy_voice_path = Path(legacy_voice_path) if legacy_voice_path is not None else None
        self.face_model_id = face_model_id
        self.face_dim = face_dim
        self.voice_model_id = voice_model_id
        self.voice_dim = voice_dim
        self._clock = clock

        self._lock = threading.RLock()
        self._loaded = False
        self._persisted: dict[str, PersonRecord] = {}
        self._session: dict[str, PersonRecord] = {}

    def _now(self, now: float | None = None) -> float:
        return _wall_now(self._clock) if now is None else float(now)

    def _is_active(self, record: PersonRecord, now: float) -> bool:
        return record.expires_at is None or record.expires_at > now

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            if self.path.exists():
                self._load_disk()
            else:
                self._migrate_legacy()

    def _load_disk(self) -> None:
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                raise ValueError("payload must be a JSON object")
            if not _is_exact_int(data.get("schema")) or data["schema"] != SCHEMA_VERSION:
                raise ValueError(f"unsupported schema {data.get('schema')!r}")
            raw_people = data.get("people")
            if not isinstance(raw_people, list):
                raise ValueError("people must be a list")

            parsed: dict[str, PersonRecord] = {}
            for item in raw_people:
                if not isinstance(item, dict):
                    continue
                person_id = str(item.get("person_id") or "").strip()
                if not person_id:
                    continue
                name = str(item.get("name") or (OWNER_NAME if person_id == OWNER_ID else person_id)).strip()
                role = Role.OWNER if person_id == OWNER_ID else Role.parse(item.get("role"))
                if person_id != OWNER_ID and role == Role.OWNER:
                    role = Role.GUEST
                created_raw = item.get("created_at", 0.0)
                if isinstance(created_raw, bool) or not isinstance(created_raw, (int, float)):
                    created_at = 0.0
                else:
                    created_at = float(created_raw) if np.isfinite(float(created_raw)) else 0.0
                exp_raw = item.get("expires_at")
                expires_at: float | None
                if exp_raw is None:
                    expires_at = None
                elif isinstance(exp_raw, bool) or not isinstance(exp_raw, (int, float)):
                    expires_at = None
                else:
                    expires_at = float(exp_raw) if np.isfinite(float(exp_raw)) else None
                notes = _normalize_notes(item.get("notes"))
                allowed_tools = _normalize_allowed_tools(item.get("allowed_tools"))
                face = _deserialize_biometric(
                    item.get("face"),
                    expected_kind="face",
                    expected_model_id=self.face_model_id,
                    expected_dim=self.face_dim,
                )
                voice = _deserialize_biometric(
                    item.get("voice"),
                    expected_kind="voice",
                    expected_model_id=self.voice_model_id,
                    expected_dim=self.voice_dim,
                )
                parsed[person_id] = PersonRecord(
                    person_id=person_id,
                    name=name or (OWNER_NAME if person_id == OWNER_ID else person_id),
                    role=role,
                    created_at=created_at,
                    expires_at=expires_at,
                    session_only=False,
                    notes=notes,
                    face=face,
                    voice=voice,
                    allowed_tools=allowed_tools,
                )
            self._persisted = parsed
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[Security] Ignoring invalid people store at {self.path}: {exc}")
            self._persisted = {}

    def _migrate_legacy(self) -> None:
        face_prof: BiometricProfile | None = None
        voice_prof: BiometricProfile | None = None
        if self._legacy_face_path is not None and self._legacy_face_path.exists():
            face_prof = ProfileStore(
                self._legacy_face_path, "face", self.face_model_id, self.face_dim
            ).load()
        if self._legacy_voice_path is not None and self._legacy_voice_path.exists():
            voice_prof = ProfileStore(
                self._legacy_voice_path, "voice", self.voice_model_id, self.voice_dim
            ).load()
        if face_prof is None and voice_prof is None:
            return
        created = min(
            p.created_at for p in (face_prof, voice_prof) if p is not None
        )
        self._persisted[OWNER_ID] = PersonRecord(
            person_id=OWNER_ID,
            name=OWNER_NAME,
            role=Role.OWNER,
            created_at=created,
            expires_at=None,
            session_only=False,
            notes="",
            face=face_prof,
            voice=voice_prof,
        )
        self._save_disk()

    def _prune_expired(self, now: float) -> None:
        expired_p = [
            pid for pid, rec in self._persisted.items()
            if pid != OWNER_ID and not self._is_active(rec, now)
        ]
        for pid in expired_p:
            del self._persisted[pid]
        expired_s = [
            pid for pid, rec in self._session.items()
            if pid != OWNER_ID and not self._is_active(rec, now)
        ]
        for pid in expired_s:
            del self._session[pid]

    def _save_disk(self) -> None:
        now = self._now()
        self._prune_expired(now)
        people_payload = []
        for rec in self._persisted.values():
            if rec.session_only:
                continue
            people_payload.append(
                {
                    "person_id": rec.person_id,
                    "name": rec.name,
                    "role": rec.role.value,
                    "created_at": float(rec.created_at),
                    "expires_at": float(rec.expires_at) if rec.expires_at is not None else None,
                    "notes": rec.notes,
                    "allowed_tools": list(rec.allowed_tools) if rec.allowed_tools is not None else None,
                    "face": _serialize_biometric(rec.face),
                    "voice": _serialize_biometric(rec.voice),
                }
            )
        payload = json.dumps(
            {"schema": SCHEMA_VERSION, "people": people_payload},
            separators=(",", ":"),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _all_records(self) -> dict[str, PersonRecord]:
        merged = dict(self._persisted)
        merged.update(self._session)
        return merged

    def _unique_slug(self, name: str) -> str:
        base = slugify(name)
        existing = set(self._persisted.keys()) | set(self._session.keys())
        if base not in existing and base != OWNER_ID:
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def active_people(self, now: float | None = None) -> list[PersonRecord]:
        """Return all persisted and session-only people that have not expired."""
        self._ensure_loaded()
        ts = self._now(now)
        with self._lock:
            result = [
                rec for rec in self._all_records().values()
                if self._is_active(rec, ts)
            ]
        # Keep owner first for deterministic listings.
        result.sort(key=lambda r: (0 if r.person_id == OWNER_ID else 1, r.created_at, r.person_id))
        return result

    def get(self, person_id: str, now: float | None = None) -> PersonRecord | None:
        """Return an active PersonRecord by ID, or None if missing/expired."""
        self._ensure_loaded()
        ts = self._now(now)
        with self._lock:
            rec = self._session.get(person_id) or self._persisted.get(person_id)
        if rec is None or not self._is_active(rec, ts):
            return None
        return rec

    def find_by_name(self, name: str, now: float | None = None) -> PersonRecord | None:
        """Find an active person by case-insensitive display name or slug."""
        target = str(name or "").strip().lower()
        if not target:
            return None
        people = self.active_people(now=now)
        for rec in people:
            if rec.name.strip().lower() == target:
                return rec
        for rec in people:
            if rec.person_id.lower() == target:
                return rec
        return None

    def has_non_owner(self, now: float | None = None) -> bool:
        """Return True if at least one active non-owner profile exists."""
        return any(rec.person_id != OWNER_ID for rec in self.active_people(now=now))

    def _put_record(self, record: PersonRecord) -> PersonRecord:
        if record.session_only:
            self._persisted.pop(record.person_id, None)
            self._session[record.person_id] = record
        else:
            self._session.pop(record.person_id, None)
            self._persisted[record.person_id] = record
            self._save_disk()
        return record

    def upsert_person(
        self,
        name: str,
        role: Role = Role.GUEST,
        *,
        person_id: str | None = None,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str = "",
        allowed_tools: Sequence[str] | None = None,
    ) -> PersonRecord:
        """Create or update a non-owner person (or update owner's display metadata)."""
        self._ensure_loaded()
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("name must not be empty")
        parsed_role = Role.parse(role)
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            pid = str(person_id).strip() if person_id is not None else self._unique_slug(clean_name)
            if pid == OWNER_ID:
                if parsed_role != Role.OWNER:
                    raise ValueError("Owner cannot be demoted.")
                existing = self._persisted.get(OWNER_ID)
                updated = PersonRecord(
                    person_id=OWNER_ID,
                    name=clean_name,
                    role=Role.OWNER,
                    created_at=existing.created_at if existing else ts,
                    expires_at=None,
                    session_only=False,
                    notes=_normalize_notes(notes) if notes else (existing.notes if existing else ""),
                    face=existing.face if existing else None,
                    voice=existing.voice if existing else None,
                )
                return self._put_record(updated)

            if parsed_role == Role.OWNER:
                raise ValueError("Only the primary 'owner' record may have the owner role.")

            existing = self._session.get(pid) or self._persisted.get(pid)
            use_tools = (
                _normalize_allowed_tools(allowed_tools)
                if allowed_tools is not None
                else (existing.allowed_tools if existing else None)
            )
            updated = PersonRecord(
                person_id=pid,
                name=clean_name,
                role=parsed_role,
                created_at=existing.created_at if existing else ts,
                expires_at=float(expires_at) if expires_at is not None else None,
                session_only=bool(session_only),
                notes=_normalize_notes(notes) if notes != "" else (existing.notes if existing else ""),
                face=existing.face if existing else None,
                voice=existing.voice if existing else None,
                allowed_tools=use_tools,
            )
            return self._put_record(updated)

    def set_allowed_tools(
        self, person_id: str, tools: Sequence[str] | None
    ) -> PersonRecord:
        """Update per-guest allowed tool list (None restores default guest allowlist)."""
        self._ensure_loaded()
        if person_id == OWNER_ID:
            raise ValueError("Owner tool access cannot be restricted.")
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            existing = self._session.get(person_id) or self._persisted.get(person_id)
            if existing is None:
                raise KeyError(f"Unknown person_id: {person_id!r}")
            updated = replace(existing, allowed_tools=_normalize_allowed_tools(tools))
            return self._put_record(updated)

    def set_notes(self, person_id: str, notes: str) -> PersonRecord:
        """Update contextual notes for an active person."""
        self._ensure_loaded()
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            existing = self._session.get(person_id) or self._persisted.get(person_id)
            if existing is None:
                raise KeyError(f"Unknown person_id: {person_id!r}")
            updated = replace(existing, notes=_normalize_notes(notes))
            return self._put_record(updated)

    def set_face(
        self,
        person_id: str,
        samples: Sequence[np.ndarray],
        *,
        name: str = OWNER_NAME,
        role: Role = Role.OWNER,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
    ) -> PersonRecord:
        """Save normalized face samples for a person, creating the record if absent."""
        self._ensure_loaded()
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            pid = str(person_id or "").strip()
            if not pid:
                raise ValueError("person_id must not be empty")
            parsed_role = Role.OWNER if pid == OWNER_ID else Role.parse(role)
            if pid != OWNER_ID and parsed_role == Role.OWNER:
                raise ValueError("Only the primary 'owner' record may have the owner role.")
            face_prof = _build_biometric(
                samples,
                kind="face",
                model_id=self.face_model_id,
                dim=self.face_dim,
                created_at=ts,
            )
            existing = self._session.get(pid) or self._persisted.get(pid)
            use_session = False if pid == OWNER_ID else (
                bool(session_only) if existing is None else (existing.session_only or bool(session_only))
            )
            use_exp = None if pid == OWNER_ID else (
                float(expires_at) if expires_at is not None else (existing.expires_at if existing else None)
            )
            use_name = str(name or "").strip() or (existing.name if existing else OWNER_NAME)
            use_notes = (
                _normalize_notes(notes)
                if notes is not None
                else (existing.notes if existing else "")
            )
            record = PersonRecord(
                person_id=pid,
                name=use_name if existing is None else existing.name if name == OWNER_NAME and pid != OWNER_ID else use_name,
                role=Role.OWNER if pid == OWNER_ID else (existing.role if existing is not None and role == Role.OWNER else parsed_role),
                created_at=existing.created_at if existing else ts,
                expires_at=use_exp,
                session_only=use_session,
                notes=use_notes,
                face=face_prof,
                voice=existing.voice if existing else None,
                allowed_tools=existing.allowed_tools if existing else None,
            )
            return self._put_record(record)

    def set_voice(
        self,
        person_id: str,
        samples: Sequence[np.ndarray],
        *,
        dim: int | None = None,
        name: str = OWNER_NAME,
        role: Role = Role.OWNER,
        expires_at: float | None = None,
        session_only: bool = False,
        notes: str | None = None,
    ) -> PersonRecord:
        """Save normalized voice samples for a person, creating the record if absent."""
        self._ensure_loaded()
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            pid = str(person_id or "").strip()
            if not pid:
                raise ValueError("person_id must not be empty")
            parsed_role = Role.OWNER if pid == OWNER_ID else Role.parse(role)
            if pid != OWNER_ID and parsed_role == Role.OWNER:
                raise ValueError("Only the primary 'owner' record may have the owner role.")
            use_dim = int(dim) if dim is not None else self.voice_dim
            if use_dim != self.voice_dim:
                raise ValueError(f"voice dim {use_dim} does not match store dim {self.voice_dim}")
            voice_prof = _build_biometric(
                samples,
                kind="voice",
                model_id=self.voice_model_id,
                dim=use_dim,
                created_at=ts,
            )
            existing = self._session.get(pid) or self._persisted.get(pid)
            use_session = False if pid == OWNER_ID else (
                bool(session_only) if existing is None else (existing.session_only or bool(session_only))
            )
            use_exp = None if pid == OWNER_ID else (
                float(expires_at) if expires_at is not None else (existing.expires_at if existing else None)
            )
            use_name = str(name or "").strip() or (existing.name if existing else OWNER_NAME)
            use_notes = (
                _normalize_notes(notes)
                if notes is not None
                else (existing.notes if existing else "")
            )
            record = PersonRecord(
                person_id=pid,
                name=use_name if existing is None else existing.name if name == OWNER_NAME and pid != OWNER_ID else use_name,
                role=Role.OWNER if pid == OWNER_ID else (existing.role if existing is not None and role == Role.OWNER else parsed_role),
                created_at=existing.created_at if existing else ts,
                expires_at=use_exp,
                session_only=use_session,
                notes=use_notes,
                face=existing.face if existing else None,
                voice=voice_prof,
                allowed_tools=existing.allowed_tools if existing else None,
            )
            return self._put_record(record)

    def clear_modality(self, person_id: str, kind: str) -> bool:
        """Clear 'face' or 'voice' for a person. Returns True if cleared."""
        self._ensure_loaded()
        norm_kind = str(kind or "").strip().lower()
        if norm_kind not in ("face", "voice"):
            raise ValueError(f"kind must be 'face' or 'voice', got {kind!r}")
        with self._lock:
            existing = self._session.get(person_id) or self._persisted.get(person_id)
            if existing is None:
                return False
            current = existing.face if norm_kind == "face" else existing.voice
            if current is None:
                return False
            if norm_kind == "face":
                updated = replace(existing, face=None)
            else:
                updated = replace(existing, voice=None)
            self._put_record(updated)
            return True

    def set_role(self, person_id: str, role: Role) -> PersonRecord:
        """Change a non-owner person's role between GUEST and TRUSTED."""
        self._ensure_loaded()
        if person_id == OWNER_ID:
            raise ValueError("Owner role cannot be changed.")
        parsed = Role.parse(role)
        if parsed == Role.OWNER:
            raise ValueError("Cannot promote a non-owner to owner.")
        with self._lock:
            ts = self._now()
            self._prune_expired(ts)
            existing = self._session.get(person_id) or self._persisted.get(person_id)
            if existing is None:
                raise KeyError(f"Unknown person_id: {person_id!r}")
            updated = replace(existing, role=parsed)
            return self._put_record(updated)

    def remove_person(self, person_id: str) -> bool:
        """Remove a non-owner person. Raises ValueError for 'owner'."""
        self._ensure_loaded()
        if person_id == OWNER_ID:
            raise ValueError("Owner profile cannot be removed.")
        with self._lock:
            removed_s = self._session.pop(person_id, None) is not None
            removed_p = self._persisted.pop(person_id, None) is not None
            if removed_p:
                self._save_disk()
            return removed_s or removed_p
