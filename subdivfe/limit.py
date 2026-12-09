"""Exact limit-surface evaluation of a Catmull-Clark cage at arbitrary
parameter locations (face, s, u, v), returned as sparse weight rows.

The limit point at a location is ``x = w . x_cage`` where ``w`` has local
support (16 entries on regular interior patches, a 1-2 ring around
extraordinary vertices and boundaries).  Stacking the rows of all FE nodes
gives the mapping matrix ``P`` (x_fem = P x_cage); its transpose maps FE
sensitivities back to cage vertices.

Algorithm: regular patches (interior, boundary, sharp corner) are bicubic
B-splines.  Anything else is isolated by recursive Catmull-Clark subdivision
of the local neighbourhood, descending into the child that contains (u,v),
until the patch is regular (Stam/Zorin style, but only sparse algebra).
Points exactly at an extraordinary vertex use its closed-form limit stencil;
a depth cap (default 26, i.e. error ~ 1e-8 * edge length) protects against
pathological inputs.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import scipy.sparse as sp

from .localmesh import LocalMesh
from .cage import edge_key
from .refine import CHILD_FRAMES, CORNERS

_TOL_CORNER = 1e-12


def bspline_basis(t):
    t2 = t * t
    t3 = t2 * t
    return np.array([(1 - t) ** 3 / 6.0,
                     (3 * t3 - 6 * t2 + 4) / 6.0,
                     (-3 * t3 + 3 * t2 + 3 * t + 1) / 6.0,
                     t3 / 6.0])


def bspline_dbasis(t):
    t2 = t * t
    return np.array([-(1 - t) ** 2 / 2.0,
                     (3 * t2 - 4 * t) / 2.0,
                     (-3 * t2 + 2 * t + 1) / 2.0,
                     t2 / 2.0])


class LimitEvaluator:
    def __init__(self, cage, max_depth: int = 26, cache_size: int = 256):
        self.cage = cage
        topo = cage.topology
        self.faces = cage.faces
        self.vf = topo.vert_faces
        self.bedge = topo.bedge
        self.corner = topo.corner
        self.max_depth = max_depth
        self.cache_size = cache_size
        self._cache = OrderedDict()

    # ------------------------------------------------------------------
    def _start(self, f, s):
        key = (f, s)
        m = self._cache.get(key)
        if m is not None:
            self._cache.move_to_end(key)
            return m
        faces = self.faces
        star = sorted({fi for v in faces[f] for fi in self.vf[v]})
        verts = sorted({v for fi in star for v in faces[fi]})
        remap = {v: i for i, v in enumerate(verts)}
        lf = [tuple(remap[v] for v in faces[fi]) for fi in star]
        edges = set()
        for g in lf:
            for k in range(len(g)):
                edges.add(edge_key(g[k], g[(k + 1) % len(g)]))
        lb = {}
        for (a, b), tag in self.bedge.items():
            if a in remap and b in remap:
                k2 = edge_key(remap[a], remap[b])
                if k2 in edges:
                    lb[k2] = tag
        nb = len(verts)
        mesh = LocalMesh(lf, np.eye(nb), np.ones(nb, dtype=bool), lb,
                         self.corner[np.array(verts)], star.index(f),
                         np.array(verts))
        if len(faces[f]) != 4:
            if not 0 <= s < len(faces[f]):
                raise ValueError(f"s={s} out of range for face {f}")
            mesh = mesh.child(s)
        elif s != 0:
            raise ValueError("s must be 0 for quad faces")
        self._cache[key] = mesh
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return mesh

    # ------------------------------------------------------------------
    def eval_dense(self, f, s, u, v, derivs=False):
        """Return (base_ids, w, wu, wv); w etc. are dense over base_ids.

        wu, wv are derivatives of the weights w.r.t. the *given* (u,v)
        (zero at extraordinary vertices where they are undefined)."""
        u = min(max(float(u), 0.0), 1.0)
        v = min(max(float(v), 0.0), 1.0)
        mesh = self._start(f, s)
        a00, a01, a10, a11 = 1.0, 0.0, 0.0, 1.0   # d(u',v')/d(u0,v0)
        depth = 0
        while True:
            G = mesh.regular_patch()
            if G is not None:
                bu, bv = bspline_basis(u), bspline_basis(v)
                w = np.outer(bu, bv).ravel() @ G
                if not derivs:
                    return mesh.base_ids, w, None, None
                dbu, dbv = bspline_dbasis(u), bspline_dbasis(v)
                wu = np.outer(dbu, bv).ravel() @ G
                wv = np.outer(bu, dbv).ravel() @ G
                return (mesh.base_ids, w,
                        wu * a00 + wv * a10, wu * a01 + wv * a11)
            ci = None
            for i, (cu, cv) in enumerate(CORNERS):
                if abs(u - cu) < _TOL_CORNER and abs(v - cv) < _TOL_CORNER:
                    ci = i
                    break
            if ci is not None:
                row = mesh.vertex_limit_row(mesh.faces[mesh.target][ci])
                if row is not None:
                    z = np.zeros_like(row)
                    return mesh.base_ids, row, z, z.copy()
            if depth >= self.max_depth:
                # nearest corner: error O(2^-depth) in position
                i = int(np.argmin([(u - cu) ** 2 + (v - cv) ** 2
                                   for cu, cv in CORNERS]))
                x = mesh.faces[mesh.target][i]
                row = mesh.vertex_limit_row(x)
                if row is None:
                    row = mesh.W[x]
                z = np.zeros_like(row)
                return mesh.base_ids, row, z, z.copy()
            if u < 0.5:
                k = 0 if v < 0.5 else 3
            else:
                k = 1 if v < 0.5 else 2
            (cu, cv), (eux, euy), (evx, evy) = CHILD_FRAMES[k]
            du, dv = u - cu, v - cv
            u, v = 2.0 * (eux * du + euy * dv), 2.0 * (evx * du + evy * dv)
            u = min(max(u, 0.0), 1.0)
            v = min(max(v, 0.0), 1.0)
            # chain rule: (u',v') = M (u,v)+c with M = 2*[[eux,euy],[evx,evy]]
            m00, m01, m10, m11 = 2 * eux, 2 * euy, 2 * evx, 2 * evy
            a00, a01, a10, a11 = (m00 * a00 + m01 * a10, m00 * a01 + m01 * a11,
                                  m10 * a00 + m11 * a10, m10 * a01 + m11 * a11)
            mesh = mesh.child(k)
            depth += 1

    def weights(self, f, s, u, v):
        """Sparse weights (cage vertex ids, weights) of one location."""
        ids, w, _, _ = self.eval_dense(f, s, u, v)
        nz = np.nonzero(np.abs(w) > 1e-14)[0]
        return ids[nz], w[nz]

    def position(self, f, s, u, v, V=None):
        V = self.cage.V if V is None else V
        ids, w = self.weights(f, s, u, v)
        return w @ V[ids]

    def frame(self, f, s, u, v, V=None):
        """Position and the two tangent vectors (x_u, x_v) at a location."""
        V = self.cage.V if V is None else V
        ids, w, wu, wv = self.eval_dense(f, s, u, v, derivs=True)
        return w @ V[ids], wu @ V[ids], wv @ V[ids]

    # ------------------------------------------------------------------
    def assemble(self, locs, derivs=False, progress=None):
        """Sparse matrix P (n x nv_cage) for locations ``locs`` (n,4) =
        (f, s, u, v).  With ``derivs`` also returns Pu, Pv."""
        locs = np.asarray(locs, dtype=float)
        n = len(locs)
        nvc = self.cage.nv
        order = np.lexsort((locs[:, 1], locs[:, 0]))
        R, C, D = [], [], []
        Ru, Cu, Du = [], [], []
        Rv, Cv, Dv = [], [], []
        for cnt, i in enumerate(order):
            f, s, u, v = locs[i]
            ids, w, wu, wv = self.eval_dense(int(f), int(s), u, v, derivs)
            if derivs:
                nz = np.nonzero((np.abs(w) > 1e-14) | (np.abs(wu) > 1e-14)
                                | (np.abs(wv) > 1e-14))[0]
                Ru.extend([i] * len(nz)); Cu.extend(ids[nz]); Du.extend(wu[nz])
                Rv.extend([i] * len(nz)); Cv.extend(ids[nz]); Dv.extend(wv[nz])
            else:
                nz = np.nonzero(np.abs(w) > 1e-14)[0]
            R.extend([i] * len(nz)); C.extend(ids[nz]); D.extend(w[nz])
            if progress and cnt % 5000 == 0:
                progress(cnt, n)
        P = sp.coo_matrix((D, (R, C)), shape=(n, nvc)).tocsr()
        if not derivs:
            return P
        Pu = sp.coo_matrix((Du, (Ru, Cu)), shape=(n, nvc)).tocsr()
        Pv = sp.coo_matrix((Dv, (Rv, Cv)), shape=(n, nvc)).tocsr()
        return P, Pu, Pv

    # ------------------------------------------------------------------
    def vertex_location(self, x):
        """A (f, s, u, v) location that coincides with cage vertex x."""
        f = self.vf[x][0]
        i = self.faces[f].index(x)
        if len(self.faces[f]) == 4:
            return (f, 0, *CORNERS[i])
        return (f, i, 0.0, 0.0)

    def refined_location(self, f, s, u, v, refined_cage_faces_children):
        """Map a location on the cage to the same point on the once-refined
        cage (for nested-space tests).  ``refined_cage_faces_children`` is
        ``RefineResult.children``."""
        if len(self.faces[f]) != 4:
            return refined_cage_faces_children[f][s], 0, u, v
        if u < 0.5:
            k = 0 if v < 0.5 else 3
        else:
            k = 1 if v < 0.5 else 2
        (cu, cv), (eux, euy), (evx, evy) = CHILD_FRAMES[k]
        du, dv = u - cu, v - cv
        return (refined_cage_faces_children[f][k], 0,
                2.0 * (eux * du + euy * dv), 2.0 * (evx * du + evy * dv))
