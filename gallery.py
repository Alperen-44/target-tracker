"""Shared matching logic for faces and objects.

A 'gallery' is every stored vector plus the ID it belongs to. A query is scored
against each identity as the MEAN OF ITS TOP-3 similarities (one lucky/bad stored
sample can't decide alone), and the result is only trusted when the best identity
beats the runner-up by a margin.
"""
import numpy as np

TOP_K = 3


def rank(matrix: np.ndarray, owner: np.ndarray, q: np.ndarray, allowed=None) -> list[tuple[int, float]]:
    """[(identity, score), ...] best first."""
    if len(matrix) == 0:
        return []
    sims = matrix @ q
    out = []
    for ident in np.unique(owner):
        if allowed is not None and int(ident) not in allowed:
            continue
        s = np.sort(sims[owner == ident])[-TOP_K:]
        out.append((int(ident), float(s.mean())))
    out.sort(key=lambda t: -t[1])
    return out


def best_two(ranking) -> tuple[int | None, float, float]:
    """(best_id, best_score, margin_over_second)."""
    if not ranking:
        return None, 0.0, 1.0
    second = ranking[1][1] if len(ranking) > 1 else 0.0
    return ranking[0][0], ranking[0][1], ranking[0][1] - second


def mean_vec(vectors) -> np.ndarray:
    v = np.mean(np.stack(vectors), axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def duplicate_pairs(matrix, owner, min_score: float) -> list[tuple[int, int, float]]:
    """Identity pairs whose galleries look alike (likely the same person/object twice)."""
    ids = [int(i) for i in np.unique(owner)]
    pairs = []
    for i, a in enumerate(ids):
        A = matrix[owner == a]
        for b in ids[i + 1:]:
            B = matrix[owner == b]
            S = A @ B.T
            k = min(TOP_K, S.shape[1])
            score = float(np.mean(np.sort(S, axis=1)[:, -k:].mean(axis=1)))
            if score >= min_score:
                pairs.append((a, b, score))
    return sorted(pairs, key=lambda t: -t[2])
