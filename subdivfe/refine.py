"""Catmull-Clark refinement as a sparse linear operator, plus limit stencils.

Everything here is *topological*: the refinement of vertex positions is
``x_new = R @ x_old``.  The same routine is used for the whole cage (global
operator) and for small local neighbourhoods (limit evaluation by recursive
isolation, see ``limit.py``).

Boundary rules: boundary edge point = midpoint, boundary vertex point =
(n1 + 6 v + n2)/8 with n1, n2 the two boundary neighbours, sharp corner
vertices (flag ``corner``) are kept.  ``bedge`` is a dict
``{(a,b) with a<b : tag}`` of *true* boundary edges, so that artificial cuts
of local meshes are not mistaken for surface boundaries.
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np
import scipy.sparse as sp

# child k of a quad sits at parent corner k.  Its local u axis points towards
# corner k+1 (edge point of edge k,k+1), its local v axis towards corner k-1.
# entries: (origin, e_u, e_v) in the parent's (u,v) square.
CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
CHILD_FRAMES = (
    ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)),
    ((1.0, 1.0), (-1.0, 0.0), (0.0, -1.0)),
    ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0)),
)

Adjacency = namedtuple(
    "Adjacency", "edge_index edge_ends edge_faces face_edges vert_edges vert_faces")

RefineResult = namedtuple(
    "RefineResult", "R faces children parent ck bedge corner valid")


def build_adjacency(faces, nv):
    edge_index = {}
    edge_ends = []
    edge_faces = []
    face_edges = []
    for fi, f in enumerate(faces):
        m = len(f)
        fe = []
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            key = (a, b) if a < b else (b, a)
            e = edge_index.get(key)
            if e is None:
                e = len(edge_ends)
                edge_index[key] = e
                edge_ends.append(key)
                edge_faces.append([fi])
            else:
                edge_faces[e].append(fi)
            fe.append(e)
        face_edges.append(fe)
    vert_edges = [[] for _ in range(nv)]
    vert_faces = [[] for _ in range(nv)]
    for e, (a, b) in enumerate(edge_ends):
        vert_edges[a].append(e)
        vert_edges[b].append(e)
    for fi, f in enumerate(faces):
        for v in f:
            vert_faces[v].append(fi)
    return Adjacency(edge_index, edge_ends, edge_faces, face_edges,
                     vert_edges, vert_faces)


def refine_topology(faces, nv, bedge, corner) -> RefineResult:
    """One Catmull-Clark step.

    Returns the sparse operator ``R`` (n_new x nv) and the refined topology.
    New vertex numbering: old vertex points keep their index, then one edge
    point per edge (nv + e), then one face point per face (nv + ne + f).
    Every face of size m yields m quads; child k is
    ``(v_k, edge(k,k+1), face point, edge(k-1,k))``.
    ``valid[i]`` is False when the point cannot be computed because the local
    neighbourhood is incomplete (only happens for local meshes).
    """
    adj = build_adjacency(faces, nv)
    ne = len(adj.edge_ends)
    nf = len(faces)
    nvn = nv + ne + nf
    rows, cols, vals = [], [], []
    valid = np.ones(nvn, dtype=bool)

    def add(r, c, w):
        rows.append(r)
        cols.append(c)
        vals.append(w)

    # face points
    for fi, f in enumerate(faces):
        r = nv + ne + fi
        w = 1.0 / len(f)
        for v in f:
            add(r, v, w)
    # edge points
    for e, key in enumerate(adj.edge_ends):
        r = nv + e
        ef = adj.edge_faces[e]
        a, b = key
        if len(ef) == 2:
            add(r, a, 0.25)
            add(r, b, 0.25)
            for fi in ef:
                f = faces[fi]
                w = 0.25 / len(f)
                for v in f:
                    add(r, v, w)
        elif len(ef) == 1 and key in bedge:
            add(r, a, 0.5)
            add(r, b, 0.5)
        else:
            valid[r] = False
    # vertex points
    for v in range(nv):
        ve = adj.vert_edges[v]
        if corner[v]:
            add(v, v, 1.0)
            continue
        bnd = []
        for e in ve:
            key = adj.edge_ends[e]
            if key in bedge:
                bnd.append(key[1] if key[0] == v else key[0])
        if bnd:
            if len(bnd) == 2:
                add(v, v, 0.75)
                add(v, bnd[0], 0.125)
                add(v, bnd[1], 0.125)
            else:
                valid[v] = False
            continue
        n = len(ve)
        if n < 3 or any(len(adj.edge_faces[e]) != 2 for e in ve):
            valid[v] = False
            continue
        n2 = float(n * n)
        for fi in adj.vert_faces[v]:
            f = faces[fi]
            w = 1.0 / (n2 * len(f))
            for u in f:
                add(v, u, w)
        for e in ve:
            key = adj.edge_ends[e]
            o = key[1] if key[0] == v else key[0]
            add(v, v, 1.0 / n2)
            add(v, o, 1.0 / n2)
        add(v, v, (n - 3.0) / n)

    new_faces, children, parent, ck = [], [], [], []
    for fi, f in enumerate(faces):
        m = len(f)
        fe = adj.face_edges[fi]
        fp = nv + ne + fi
        ch = []
        for k in range(m):
            ch.append(len(new_faces))
            new_faces.append((f[k], nv + fe[k], fp, nv + fe[(k - 1) % m]))
            parent.append(fi)
            ck.append(k)
        children.append(ch)

    new_bedge = {}
    for key, tag in bedge.items():
        e = adj.edge_index.get(key)
        if e is None:
            continue
        a, b = key
        ep = nv + e
        new_bedge[(a, ep)] = tag
        new_bedge[(b, ep)] = tag
    new_corner = np.zeros(nvn, dtype=bool)
    new_corner[:nv] = corner

    R = sp.coo_matrix((vals, (rows, cols)), shape=(nvn, nv)).tocsr()
    return RefineResult(R, new_faces, children, np.array(parent, dtype=np.int64),
                        np.array(ck, dtype=np.int64), new_bedge, new_corner, valid)


def limit_matrix(faces, nv, bedge, corner):
    """Limit-position stencils of all vertices of an all-quad mesh.

    interior, valence n : (n^2 v + 4 sum(edge nbrs) + sum(diagonal nbrs)) / (n(n+5))
    boundary            : (n1 + 4 v + n2) / 6
    sharp corner        : v
    """
    adj = build_adjacency(faces, nv)
    rows, cols, vals = [], [], []

    def add(r, c, w):
        rows.append(r)
        cols.append(c)
        vals.append(w)

    for v in range(nv):
        if corner[v]:
            add(v, v, 1.0)
            continue
        ve = adj.vert_edges[v]
        bnd = []
        for e in ve:
            key = adj.edge_ends[e]
            if key in bedge:
                bnd.append(key[1] if key[0] == v else key[0])
        if bnd:
            if len(bnd) != 2:
                raise ValueError(f"vertex {v}: invalid boundary configuration")
            add(v, v, 4.0 / 6.0)
            add(v, bnd[0], 1.0 / 6.0)
            add(v, bnd[1], 1.0 / 6.0)
            continue
        n = len(ve)
        if n < 3 or len(adj.vert_faces[v]) != n:
            raise ValueError(f"vertex {v}: incomplete one-ring")
        den = n * (n + 5.0)
        add(v, v, n * n / den)
        for e in ve:
            key = adj.edge_ends[e]
            o = key[1] if key[0] == v else key[0]
            add(v, o, 4.0 / den)
        for fi in adj.vert_faces[v]:
            f = faces[fi]
            if len(f) != 4:
                raise ValueError("limit stencils require an all-quad mesh")
            add(v, f[(f.index(v) + 2) % 4], 1.0 / den)
    return sp.coo_matrix((vals, (rows, cols)), shape=(nv, nv)).tocsr()
