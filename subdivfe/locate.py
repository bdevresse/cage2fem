"""Locate arbitrary 3D points on the limit surface: (face, s, u, v)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def closest_points_on_triangles(P, A, B, C):
    """Vectorised closest point of P (m,3) on triangles (A,B,C) (Ericson).
    Returns (closest (m,3), barycentric (m,3))."""
    ab, ac, ap = B - A, C - A, P - A
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    bary = np.stack([1 - (vb + vc) / den, vb / den, vc / den], axis=1)

    def setb(mask, b0, b1, b2):
        bary[mask, 0] = b0[mask] if np.ndim(b0) else b0
        bary[mask, 1] = b1[mask] if np.ndim(b1) else b1
        bary[mask, 2] = b2[mask] if np.ndim(b2) else b2

    safe = lambda x: np.where(np.abs(x) < 1e-300, 1e-300, x)
    # lowest priority first, later assignments override (first-match semantics)
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)             # edge BC
    w = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    setb(m, np.zeros_like(w), 1 - w, w)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                           # edge AC
    w = d2 / safe(d2 - d6)
    setb(m, 1 - w, np.zeros_like(w), w)
    m = (d6 >= 0) & (d5 <= d6)                                      # vertex C
    setb(m, 0.0, 0.0, 1.0)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                           # edge AB
    v = d1 / safe(d1 - d3)
    setb(m, 1 - v, v, np.zeros_like(v))
    m = (d3 >= 0) & (d4 <= d3)                                      # vertex B
    setb(m, 0.0, 1.0, 0.0)
    m = (d1 <= 0) & (d2 <= 0)                                       # vertex A
    setb(m, 1.0, 0.0, 0.0)
    cpt = bary[:, 0:1] * A + bary[:, 1:2] * B + bary[:, 2:3] * C
    return cpt, bary


class Locator:
    def __init__(self, dense, k_tri: int = 8, k_seg: int = 4):
        self.dense = dense
        self.k_tri = k_tri
        self.k_seg = k_seg
        self.tri_tree = cKDTree(dense.centroids)
        self.seg_tree = (cKDTree(0.5 * (dense.seg_pa + dense.seg_pb))
                         if len(dense.seg_pa) else None)

    def locate_surface(self, Xq):
        """Closest point on the dense surface for every query point.

        Returns dict(f, s, uv, tri, dist, point)."""
        d = self.dense
        Xq = np.asarray(Xq, dtype=float)
        n = len(Xq)
        k = min(self.k_tri, len(d.tris))
        _, idx = self.tri_tree.query(Xq, k=k)
        idx = idx.reshape(n, k)
        P = np.repeat(Xq, k, axis=0)
        T = d.tris[idx.ravel()]
        cpt, bary = closest_points_on_triangles(P, d.X[T[:, 0]], d.X[T[:, 1]], d.X[T[:, 2]])
        dist = np.linalg.norm(cpt - P, axis=1).reshape(n, k)
        best = np.argmin(dist, axis=1)
        sel = np.arange(n) * k + best
        tri = idx.ravel()[sel]
        bar = bary[sel]
        uv = np.einsum("ij,ijk->ik", bar, d.tri_uv[tri])
        return dict(f=d.tri_f[tri], s=d.tri_s[tri], uv=np.clip(uv, 0.0, 1.0),
                    tri=tri, dist=dist[np.arange(n), best], point=cpt[sel])

    def locate_boundary(self, Xq):
        """Closest point on the dense *boundary* curves.  The coordinate that
        is constant along a cage edge stays exactly 0/1."""
        d = self.dense
        if self.seg_tree is None:
            raise ValueError("the cage has no boundary")
        Xq = np.asarray(Xq, dtype=float)
        n = len(Xq)
        k = min(self.k_seg, len(d.seg_pa))
        _, idx = self.seg_tree.query(Xq, k=k)
        idx = idx.reshape(n, k)
        A = d.seg_pa[idx]                      # (n,k,3)
        B = d.seg_pb[idx]
        AB = B - A
        t = np.einsum("nkj,nkj->nk", Xq[:, None, :] - A, AB) / np.maximum(
            np.einsum("nkj,nkj->nk", AB, AB), 1e-300)
        t = np.clip(t, 0.0, 1.0)
        pt = A + t[..., None] * AB
        dist = np.linalg.norm(pt - Xq[:, None, :], axis=2)
        best = np.argmin(dist, axis=1)
        r = np.arange(n)
        seg = idx[r, best]
        tb = t[r, best]
        uv = (1 - tb)[:, None] * d.seg_uva[seg] + tb[:, None] * d.seg_uvb[seg]
        return dict(f=d.seg_f[seg], s=d.seg_s[seg], uv=np.clip(uv, 0.0, 1.0),
                    seg=seg, dist=dist[r, best], point=pt[r, best],
                    tag=[d.seg_tag[i] for i in seg])


def newton_polish(evaluator, V, locs, targets, skip=None, iters=3):
    """Gauss-Newton refinement of (u,v) so that the limit point approaches the
    target (clamped to the parameter square of the same patch)."""
    locs = locs.copy()
    n = len(locs)
    moved = 0
    for i in range(n):
        if skip is not None and skip[i]:
            continue
        f, s, u, v = int(locs[i, 0]), int(locs[i, 1]), locs[i, 2], locs[i, 3]
        x, xu, xv = evaluator.frame(f, s, u, v, V)
        r = targets[i] - x
        d0 = np.linalg.norm(r)
        if d0 < 1e-13 or (np.linalg.norm(xu) + np.linalg.norm(xv)) < 1e-14:
            continue
        for _ in range(iters):
            J = np.stack([xu, xv], axis=1)
            delta, *_ = np.linalg.lstsq(J, r, rcond=None)
            step = 1.0
            ok = False
            for _ in range(4):
                u2 = min(max(u + step * delta[0], 0.0), 1.0)
                v2 = min(max(v + step * delta[1], 0.0), 1.0)
                x2, xu2, xv2 = evaluator.frame(f, s, u2, v2, V)
                r2 = targets[i] - x2
                if np.linalg.norm(r2) < np.linalg.norm(r):
                    u, v, x, xu, xv, r = u2, v2, x2, xu2, xv2, r2
                    ok = True
                    break
                step *= 0.5
            if not ok or np.linalg.norm(r) < 1e-13:
                break
        if np.linalg.norm(r) < d0:
            locs[i, 2], locs[i, 3] = u, v
            moved += 1
    return locs, moved
