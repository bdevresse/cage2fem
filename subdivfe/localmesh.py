"""Local meshes that carry subdivision weights.

A ``LocalMesh`` is a small polygon mesh (the *star* of a target face: all
faces touching it) whose vertices are expressed as linear combinations of
cage vertices (rows of ``W`` over ``base_ids``).  It supports

* ``child(k)``       : one Catmull-Clark step, restricted to the star of the
                       k-th child of the target face (recursive isolation of
                       extraordinary vertices - the star of a child is
                       determined by the star of its parent),
* ``regular_patch()``: the 4x4 grid of weight rows of the bicubic B-spline
                       patch if the target is a regular interior / boundary /
                       corner patch (boundary rows are completed with ghost
                       points ``2 p1 - p2``, which reproduces the Catmull-Clark
                       boundary rules exactly), else ``None``,
* ``vertex_limit_row(x)``: closed-form limit stencil of a vertex.
"""
from __future__ import annotations

import numpy as np

from .cage import edge_key
from .refine import refine_topology

_UNSET = object()


class LocalMesh:
    def __init__(self, faces, W, valid, bedge, corner, target, base_ids):
        self.faces = faces
        self.W = W
        self.valid = valid
        self.bedge = bedge
        self.corner = corner
        self.target = target
        self.base_ids = base_ids
        nv = W.shape[0]
        ef = {}
        vf = [[] for _ in range(nv)]
        nbrs = [set() for _ in range(nv)]
        for fi, f in enumerate(faces):
            m = len(f)
            for k in range(m):
                a, b = f[k], f[(k + 1) % m]
                ef.setdefault(edge_key(a, b), []).append(fi)
                vf[a].append(fi)
                nbrs[a].add(b)
                nbrs[b].add(a)
        self.ef = ef
        self.vf = vf
        self.nbrs = nbrs
        self._reg = _UNSET
        self._refined = None
        self._children = {}

    # ---------------------------------------------------------------- refine
    def _refine(self):
        if self._refined is None:
            nv = self.W.shape[0]
            res = refine_topology(self.faces, nv, self.bedge, self.corner)
            R = res.R
            W1 = np.asarray(R @ self.W)
            bad = np.zeros(nv)
            bad[~self.valid] = 1.0
            Ra = R.copy()
            Ra.data = np.ones_like(Ra.data)
            valid1 = res.valid & ~((Ra @ bad) > 0)
            W1[~valid1] = np.nan
            self._refined = (res, W1, valid1)
        return self._refined

    def child(self, k):
        c = self._children.get(k)
        if c is None:
            res, W1, valid1 = self._refine()
            tgt = res.children[self.target][k]
            c = _restrict(res.faces, W1, valid1, res.bedge, res.corner, tgt,
                          self.base_ids)
            self._children[k] = c
        return c

    # ------------------------------------------------------------ small helpers
    def _isb(self, x, y):
        return edge_key(x, y) in self.bedge

    def _bnd_nbrs(self, x):
        return [y for y in self.nbrs[x] if edge_key(x, y) in self.bedge]

    def _other_face(self, a, b, excl):
        for fi in self.ef[edge_key(a, b)]:
            if fi != excl:
                return fi
        return None

    @staticmethod
    def _other_nb(face, v, excl):
        m = len(face)
        i = face.index(v)
        n1 = face[(i - 1) % m]
        n2 = face[(i + 1) % m]
        return n2 if n1 == excl else n1

    @staticmethod
    def _opposite(face, v):
        return face[(face.index(v) + 2) % 4]

    def _straight(self, p, q):
        """Continuation of the path p -> q straight through the (regular)
        vertex q.  Returns (vertex id or None, weight row); ghost rows are
        returned for paths that leave the surface."""
        W = self.W
        if self.corner[q]:
            return None, 2.0 * W[q] - W[p]
        bn = self._bnd_nbrs(q)
        if bn:
            if self._isb(p, q):
                other = bn[0] if bn[1] == p else bn[1]
                return other, W[other]
            return None, 2.0 * W[q] - W[p]
        f1 = self.ef[edge_key(p, q)][0]
        s = self._other_nb(self.faces[f1], q, p)
        g = self._other_face(q, s, f1)
        r = self._other_nb(self.faces[g], q, s)
        return r, W[r]

    # --------------------------------------------------------- regular patch
    def regular_patch(self):
        if self._reg is _UNSET:
            self._reg = self._build_regular()
        return self._reg

    def _build_regular(self):
        faces, W = self.faces, self.W
        t = faces[self.target]
        if len(t) != 4:
            return None
        a, b, c, d = t
        for x in t:
            fl = self.vf[x]
            if any(len(faces[fi]) != 4 for fi in fl):
                return None
            if self.corner[x]:
                if len(fl) != 1:
                    return None
            else:
                nbe = len(self._bnd_nbrs(x))
                if nbe == 0:
                    if len(fl) != 4 or len(self.nbrs[x]) != 4:
                        return None
                    if any(len(self.ef[edge_key(x, y)]) != 2 for y in self.nbrs[x]):
                        return None
                elif nbe == 2:
                    if len(fl) != 2:
                        return None
                else:
                    return None
        rows, ids = {}, {}

        def put(i, j, res):
            ids[(i, j)], rows[(i, j)] = res

        put(1, 1, (a, W[a]))
        put(2, 1, (b, W[b]))
        put(2, 2, (c, W[c]))
        put(1, 2, (d, W[d]))
        put(0, 1, self._straight(b, a))
        put(3, 1, self._straight(a, b))
        put(0, 2, self._straight(c, d))
        put(3, 2, self._straight(d, c))
        put(1, 0, self._straight(d, a))
        put(2, 0, self._straight(c, b))
        put(1, 3, self._straight(a, d))
        put(2, 3, self._straight(b, c))
        Bbot, Bright = self._isb(a, b), self._isb(b, c)
        Btop, Bleft = self._isb(c, d), self._isb(d, a)

        def interior(x):
            return not self.corner[x] and not self._bnd_nbrs(x)

        def real_corner(x, y, s1, s2):
            F = self._other_face(s1, s2, self.target)
            F2 = self._other_face(x, y, F)
            return self._opposite(faces[F2], x)

        # outer corners of the 4x4 grid
        if interior(a):
            rows[(0, 0)] = W[real_corner(a, ids[(0, 1)], a, d)]
        elif Bbot:
            rows[(0, 0)] = 2.0 * rows[(0, 1)] - rows[(0, 2)]
        else:
            rows[(0, 0)] = 2.0 * rows[(1, 0)] - rows[(2, 0)]
        if interior(b):
            rows[(3, 0)] = W[real_corner(b, ids[(3, 1)], b, c)]
        elif Bbot:
            rows[(3, 0)] = 2.0 * rows[(3, 1)] - rows[(3, 2)]
        else:
            rows[(3, 0)] = 2.0 * rows[(2, 0)] - rows[(1, 0)]
        if interior(c):
            rows[(3, 3)] = W[real_corner(c, ids[(3, 2)], c, b)]
        elif Btop:
            rows[(3, 3)] = 2.0 * rows[(3, 2)] - rows[(3, 1)]
        else:
            rows[(3, 3)] = 2.0 * rows[(2, 3)] - rows[(1, 3)]
        if interior(d):
            rows[(0, 3)] = W[real_corner(d, ids[(0, 2)], d, a)]
        elif Btop:
            rows[(0, 3)] = 2.0 * rows[(0, 2)] - rows[(0, 1)]
        else:
            rows[(0, 3)] = 2.0 * rows[(1, 3)] - rows[(2, 3)]
        G = np.array([rows[(i, j)] for i in range(4) for j in range(4)])
        if not np.isfinite(G).all():
            raise RuntimeError("internal error: regular patch uses invalid "
                               "(incomplete-neighbourhood) weights")
        return G

    # ----------------------------------------------------------- vertex limit
    def vertex_limit_row(self, x):
        """Limit-position stencil (row over base ids) of local vertex x, or
        None if the neighbourhood is not an all-quad complete one-ring."""
        W = self.W
        if self.corner[x]:
            return W[x]
        bn = self._bnd_nbrs(x)
        if bn:
            if len(bn) != 2:
                return None
            row = (W[bn[0]] + 4.0 * W[x] + W[bn[1]]) / 6.0
        else:
            fl, nb = self.vf[x], self.nbrs[x]
            n = len(nb)
            if n < 3 or len(fl) != n:
                return None
            if any(len(self.faces[fi]) != 4 for fi in fl):
                return None
            if any(len(self.ef[edge_key(x, y)]) != 2 for y in nb):
                return None
            s1 = sum(W[y] for y in nb)
            s2 = sum(W[self._opposite(self.faces[fi], x)] for fi in fl)
            row = (n * n * W[x] + 4.0 * s1 + s2) / (n * (n + 5.0))
        return row if np.isfinite(row).all() else None


def _restrict(faces, W, valid, bedge, corner, target, base_ids):
    """Sub-mesh of all faces touching the target face."""
    tv = set(faces[target])
    keep = [fi for fi, f in enumerate(faces) if tv.intersection(f)]
    verts = sorted({v for fi in keep for v in faces[fi]})
    remap = {v: i for i, v in enumerate(verts)}
    nfaces = [tuple(remap[v] for v in faces[fi]) for fi in keep]
    ntarget = keep.index(target)
    edges = set()
    for f in nfaces:
        m = len(f)
        for k in range(m):
            edges.add(edge_key(f[k], f[(k + 1) % m]))
    nb = {}
    for (a, b), tag in bedge.items():
        if a in remap and b in remap:
            key = edge_key(remap[a], remap[b])
            if key in edges:
                nb[key] = tag
    idx = np.array(verts)
    return LocalMesh(nfaces, W[idx], valid[idx], nb, corner[idx], ntarget, base_ids)
