"""L2 normalization, cosine similarity, and centroid scoring for embeddings."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

_EPS = 1e-12


def l2_normalize(v: np.ndarray | Sequence[float]) -> np.ndarray:
    """Return a float32 L2-normalized copy of v, or zeros if norm is zero/non-finite."""
    arr = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= _EPS:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def cosine(a: np.ndarray | Sequence[float], b: np.ndarray | Sequence[float]) -> float:
    """Compute cosine similarity between two 1-D vectors in [-1.0, 1.0]."""
    va = l2_normalize(a)
    vb = l2_normalize(b)
    if va.size == 0 or vb.size == 0:
        return 0.0
    if float(np.linalg.norm(va)) <= _EPS or float(np.linalg.norm(vb)) <= _EPS:
        return 0.0
    score = float(np.dot(va, vb))
    return float(np.clip(score, -1.0, 1.0))


def centroid(vs: Sequence[np.ndarray | Sequence[float]]) -> np.ndarray:
    """Compute the L2-normalized mean of non-empty embedding vectors."""
    if len(vs) == 0:
        raise ValueError("Cannot compute centroid of an empty vector sequence")
    normalized = np.stack([l2_normalize(v) for v in vs], axis=0)
    mean = np.mean(normalized, axis=0, dtype=np.float32)
    return l2_normalize(mean)


def best_score(
    emb: np.ndarray | Sequence[float],
    samples: Iterable[np.ndarray | Sequence[float]],
    centroid: np.ndarray | Sequence[float] | None,
) -> float:
    """Return the maximum cosine similarity across centroid and individual samples."""
    probe = l2_normalize(emb)
    candidates: list[float] = []
    if centroid is not None:
        candidates.append(cosine(probe, centroid))
    for sample in samples:
        candidates.append(cosine(probe, sample))
    return max(candidates) if candidates else 0.0
