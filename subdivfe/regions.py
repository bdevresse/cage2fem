"""Select points with closed triangle meshes (FIX_ / LOAD_ volumes from Blender)."""
from __future__ import annotations

import numpy as np

from .cage import CageError, _orient_consistently


class RegionError(ValueError):
    pass


def _winding(P, A, B, C):
    """Generalised winding number of the triangles (A,B,C) around each point."""
    a, b, c = A - P[:, None], B - P[:, None], C - P[:, None]
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    dot = lambda x, y: np.einsum("ijk,ijk->ij", x, y)  # noqa: E731
    num = dot(a, np.cross(b, c))
    den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return np.arctan2(num, den).sum(axis=1) / (2.0 * np.pi)


def _distance(P, A, B, C):
    """Distance of each point to the closest triangle."""
    n = np.cross(B - A, C - A)
    area2 = np.maximum(np.linalg.norm(n, axis=1), 1e-300)
    n = n / area2[:, None]
    ap = P[:, None] - A
    h = np.einsum("ijk,jk->ij", ap, n)
    best = np.full(h.shape, np.inf)
    inside = np.ones(h.shape, dtype=bool)
    for p, q in ((A, B), (B, C), (C, A)):
        d = q - p
        w = P[:, None] - p
        inside &= np.einsum("ijk,jk->ij", w, np.cross(n, d)) >= 0
        t = np.einsum("ijk,jk->ij", w, d) / np.maximum(np.einsum("jk,jk->j", d, d), 1e-300)
        r = w - np.clip(t, 0, 1)[..., None] * d
        best = np.minimum(best, np.linalg.norm(r, axis=2))
    return np.where(inside, np.abs(h), best).min(axis=1)


class ClosedVolume:
    """Closed triangle mesh; ``contains(X)`` includes points on its surface."""

    def __init__(self, vertices, triangles, name="volume"):
        V = np.asarray(vertices, dtype=float)
        T = np.asarray(triangles, dtype=np.int64)
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(e, axis=0, return_counts=True)
        if (cnt != 2).any():
            raise RegionError(f"'{name}' is not a closed volume ({int((cnt != 2).sum())} open or "
                              "non-manifold edges). Close it in Blender, e.g. fill the end caps")
        try:
            T = np.array(_orient_consistently(T.tolist()), dtype=np.int64)
        except CageError as exc:
            raise RegionError(f"'{name}': {exc}") from None
        self.tri = V[T]
        self.lo, self.hi = V.min(0), V.max(0)
        self.tol = 1e-6 * float(np.linalg.norm(self.hi - self.lo))

    def contains(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros(len(X), dtype=bool)
        cand = np.nonzero(((X >= self.lo - self.tol) & (X <= self.hi + self.tol)).all(axis=1))[0]
        A, B, C = self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]
        step = max(1, 1_000_000 // len(A))
        for k in range(0, len(cand), step):
            ids = cand[k:k + step]
            P = X[ids]
            out[ids] = (np.abs(_winding(P, A, B, C)) > 0.5) | (_distance(P, A, B, C) <= self.tol)
        return out
