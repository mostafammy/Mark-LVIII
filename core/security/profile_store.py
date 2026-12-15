"""Atomic, mode-0600 persistence for enrolled biometric profiles."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from core.security.vectors import centroid, l2_normalize

SCHEMA_VERSION = 1
_MIN_NORM = 1e-12


@dataclass(frozen=True)
class BiometricProfile:
    """Immutable snapshot of an enrolled owner biometric profile."""

    kind: str
    model_id: str
    dim: int
    samples: tuple[np.ndarray, ...]
    centroid: np.ndarray
    created_at: float
    schema: int = SCHEMA_VERSION


def _to_unit_vector(raw: Any, dim: int, label: str) -> np.ndarray:
    """Validate shape, finiteness, and non-zero norm, returning a float32 unit vector."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape != (dim,):
        raise ValueError(f"{label} shape {arr.shape} does not match expected ({dim},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    if float(np.linalg.norm(arr)) <= _MIN_NORM:
        raise ValueError(f"{label} has zero norm")
    return l2_normalize(arr)


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class ProfileStore:
    """Repository for reading and atomically persisting owner biometric profiles."""

    def __init__(self, path: Path | str, kind: str, model_id: str, dim: int) -> None:
        if not _is_exact_int(dim) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.path = Path(path)
        self.kind = kind
        self.model_id = model_id
        self.dim = dim

    def load(self) -> BiometricProfile | None:
        """Load and validate the profile from disk, returning None if absent or invalid."""
        if not self.path.exists():
            return None
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                raise ValueError("profile payload must be a JSON object")
            if not _is_exact_int(data.get("schema")) or data["schema"] != SCHEMA_VERSION:
                raise ValueError(f"unsupported schema {data.get('schema')!r}")
            if data.get("kind") != self.kind:
                raise ValueError(f"kind mismatch: {data.get('kind')!r} != {self.kind!r}")
            if data.get("model_id") != self.model_id:
                raise ValueError(
                    f"model_id mismatch: {data.get('model_id')!r} != {self.model_id!r}"
                )
            if not _is_exact_int(data.get("dim")) or data["dim"] != self.dim:
                raise ValueError(f"dim mismatch: {data.get('dim')!r} != {self.dim!r}")

            created_at = data.get("created_at")
            if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
                raise ValueError(f"invalid created_at: {created_at!r}")
            if not np.isfinite(float(created_at)):
                raise ValueError("created_at is not finite")

            raw_samples = data.get("samples")
            if not isinstance(raw_samples, list) or not raw_samples:
                raise ValueError("samples must be a non-empty list")
            samples = tuple(
                _to_unit_vector(item, self.dim, f"samples[{idx}]")
                for idx, item in enumerate(raw_samples)
            )
            cent = _to_unit_vector(data.get("centroid"), self.dim, "centroid")
            return BiometricProfile(
                kind=self.kind,
                model_id=self.model_id,
                dim=self.dim,
                samples=samples,
                centroid=cent,
                created_at=float(created_at),
                schema=SCHEMA_VERSION,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[Security] Ignoring invalid {self.kind} profile at {self.path}: {exc}")
            return None

    def save(self, samples: Sequence[np.ndarray]) -> BiometricProfile:
        """Normalize samples, compute centroid, and atomically write with mode 0o600."""
        if len(samples) == 0:
            raise ValueError("Cannot save an empty sample list")
        norm_samples = tuple(
            _to_unit_vector(sample, self.dim, f"samples[{idx}]")
            for idx, sample in enumerate(samples)
        )
        cent = centroid(norm_samples)
        created_at = time.time()
        payload = json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "kind": self.kind,
                "model_id": self.model_id,
                "dim": self.dim,
                "created_at": created_at,
                "samples": [s.tolist() for s in norm_samples],
                "centroid": cent.tolist(),
            },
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

        return BiometricProfile(
            kind=self.kind,
            model_id=self.model_id,
            dim=self.dim,
            samples=norm_samples,
            centroid=cent,
            created_at=created_at,
            schema=SCHEMA_VERSION,
        )

    def clear(self) -> bool:
        """Remove the profile file if present; return True if removed."""
        try:
            self.path.unlink()
            return True
        except FileNotFoundError:
            return False

    def exists(self) -> bool:
        """Return True iff a valid profile matching this store's contract is enrolled."""
        return self.load() is not None
