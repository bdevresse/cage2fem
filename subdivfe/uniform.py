"""Uniform (global) Catmull-Clark refinement of a cage.

``UniformMesh(cage, level)`` is the quad mesh obtained after ``level``
refinement steps together with

* ``S``   : cumulative refinement operator (n_level x nv_cage),
* ``L``   : limit-stencil matrix of the refined mesh,
* ``P``   : ``L @ S`` - maps cage vertices to the limit positions of all
            refined vertices (these lie exactly on the limit surface),
* per refined face the affine map from its local (u,v) square to the
  parameter domain (face, s, u, v) of the original cage face, which is how
  dense vertices are tied to cage parameters.

Parameter domain of a cage face ``f``:

* quad:      s = 0, (u,v) in [0,1]^2 over the whole quad, u from vertex 0 to 1,
             v from vertex 0 to 3;
* n-gon n!=4: s = k selects the sub-quad at corner k (after one CC step),
             (u,v) in [0,1]^2 of that sub-quad (see refine.CHILD_FRAMES).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .refine import CHILD_FRAMES, CORNERS, limit_matrix, refine_topology

CORNERS_ARR = np.array(CORNERS)


def child_affine(k):
    """(Mc, oc): parent_uv = Mc @ child_uv + oc for child k."""
    o, eu, ev = CHILD_FRAMES[k]
    Mc = 0.5 * np.array([[eu[0], ev[0]], [eu[1], ev[1]]])
    return Mc, np.array(o)


class UniformMesh:
    def __init__(self, cage, level: int):
        if level < 1:
            raise ValueError("level must be >= 1")
        topo = cage.topology
        faces = list(cage.faces)
        nv = cage.nv
        bedge = dict(topo.bedge)
        corner = topo.corner.copy()
        S = sp.identity(nv, format="csr")
        nf = len(faces)
        fbase = np.arange(nf)
        fs = np.zeros(nf, dtype=np.int64)
        fT = np.tile(np.eye(2), (nf, 1, 1))
        fo = np.zeros((nf, 2))
        for lvl in range(level):
            res = refine_topology(faces, nv, bedge, corner)
            if not res.valid.all():
                raise RuntimeError("global refinement produced invalid points")
            S = (res.R @ S).tocsr()
            nfn = len(res.faces)
            nbase = np.empty(nfn, dtype=np.int64)
            ns = np.empty(nfn, dtype=np.int64)
            nT = np.empty((nfn, 2, 2))
            no = np.empty((nfn, 2))
            for j in range(nfn):
                p = res.parent[j]
                k = int(res.ck[j])
                if lvl == 0 and len(faces[p]) != 4:
                    nbase[j], ns[j] = p, k
                    nT[j] = np.eye(2)
                    no[j] = 0.0
                else:
                    Mc, oc = child_affine(k)
                    nbase[j], ns[j] = fbase[p], fs[p]
                    nT[j] = fT[p] @ Mc
                    no[j] = fT[p] @ oc + fo[p]
            faces, nv, bedge, corner = res.faces, len(res.corner), res.bedge, res.corner
            fbase, fs, fT, fo = nbase, ns, nT, no
        self.cage = cage
        self.level = level
        self.faces = faces
        self.nv = nv
        self.bedge = bedge
        self.corner = corner
        self.S = S
        self.L = limit_matrix(faces, nv, bedge, corner)
        self.P = (self.L @ S).tocsr()
        self.face_base = fbase
        self.face_s = fs
        self.face_T = fT
        self.face_o = fo

    # ------------------------------------------------------------------
    def face_corner_params(self):
        """(nf,4,2) parameters (u,v) of the four corners of every refined face
        in the parameter domain of its (base face, s)."""
        return (np.einsum("jab,cb->jca", self.face_T, CORNERS_ARR)
                + self.face_o[:, None, :])

    def limit_positions(self, V=None):
        V = self.cage.V if V is None else V
        return self.P @ V

    def triangles(self, X=None):
        """Split every quad into two triangles along its shorter diagonal.

        Returns (tris (m,3), tri_face (m,) base cage face id,
        tri_quad (m,) refined quad index, tri_corner (m,3) local corner
        indices (0..3) of the quad corners used by each triangle).
        """
        Q = np.array(self.faces, dtype=np.int64)
        if X is None:
            X = self.limit_positions()
        d02 = np.linalg.norm(X[Q[:, 0]] - X[Q[:, 2]], axis=1)
        d13 = np.linalg.norm(X[Q[:, 1]] - X[Q[:, 3]], axis=1)
        use02 = d02 <= d13
        c1 = np.where(use02[:, None], [0, 1, 2], [1, 2, 3])
        c2 = np.where(use02[:, None], [0, 2, 3], [1, 3, 0])
        corners = np.empty((2 * len(Q), 3), dtype=np.int64)
        corners[0::2] = c1
        corners[1::2] = c2
        quad = np.repeat(np.arange(len(Q)), 2)
        tris = np.take_along_axis(Q[quad], corners, axis=1)
        return tris, self.face_base[quad], quad, corners
