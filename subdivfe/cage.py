"""Subdivision cage (control polygon): data structure, validation, JSON I/O.

Conventions
-----------
* The cage is a manifold polygon mesh (open or closed), faces may be n-gons.
* Face orientation (vertex order) defines the shell normal and must be
  consistent. It is kept exactly as given (Blender polygon order).
* Boundary treatment is Catmull-Clark with smooth (cubic B-spline) boundary
  curves and SHARP CORNERS: a boundary vertex with exactly one incident face
  is a corner and is interpolated.  This is Blender's "Keep Corners" boundary
  smoothing (Subdivision Surface modifier, ``boundary_smooth='PRESERVE_CORNERS'``).
* No creases (v1).
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np


class CageError(ValueError):
    """Raised for invalid cage input."""


def edge_key(a: int, b: int):
    return (a, b) if a < b else (b, a)


class Topology:
    """Combinatorial information of a manifold polygon mesh."""

    def __init__(self, nv: int, faces):
        self.nv = nv
        self.faces = faces
        edge_faces = {}
        vert_faces = [[] for _ in range(nv)]
        directed = set()
        for fi, f in enumerate(faces):
            m = len(f)
            for k in range(m):
                a, b = f[k], f[(k + 1) % m]
                if (a, b) in directed:
                    raise CageError(
                        f"inconsistent face orientation at edge ({a},{b}) "
                        f"(face {fi}); use Cage(..., fix_orientation=True)")
                directed.add((a, b))
                edge_faces.setdefault(edge_key(a, b), []).append(fi)
                vert_faces[a].append(fi)
        for key, fl in edge_faces.items():
            if len(fl) > 2:
                raise CageError(f"non-manifold edge {key} shared by faces {fl}")
        unused = [v for v in range(nv) if not vert_faces[v]]
        if unused:
            raise CageError(f"{len(unused)} vertices are not used by any face "
                            f"(e.g. {unused[:5]}); remove loose vertices")
        self.edge_faces = edge_faces
        self.vert_faces = vert_faces
        # boundary edges: key -> tag (the edge itself; refinement keeps the tag)
        self.bedge = {k: k for k, fl in edge_faces.items() if len(fl) == 1}
        # sharp corners: boundary vertices with exactly one incident face
        self.corner = np.array([len(vf) == 1 for vf in vert_faces], dtype=bool)
        self._check_vertex_fans()

    def _check_vertex_fans(self):
        """Faces around every vertex must form one fan (no pinch points)."""
        for v in range(self.nv):
            fl = self.vert_faces[v]
            if len(fl) <= 1:
                continue
            fset = set(fl)
            parent = {f: f for f in fl}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for fi in fl:
                f = self.faces[fi]
                i = f.index(v)
                m = len(f)
                for nb in (f[(i - 1) % m], f[(i + 1) % m]):
                    for fj in self.edge_faces[edge_key(v, nb)]:
                        if fj in fset and fj != fi:
                            parent[find(fi)] = find(fj)
            if len({find(f) for f in fl}) != 1:
                raise CageError(f"vertex {v} is a non-manifold pinch point")

    @property
    def n_edges(self):
        return len(self.edge_faces)


def _orient_consistently(faces):
    """BFS re-orientation of faces so that shared edges are traversed in
    opposite directions.  Returns a new list of faces."""
    faces = [list(f) for f in faces]
    edge_faces = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            edge_faces.setdefault(edge_key(f[k], f[(k + 1) % m]), []).append(fi)
    done = [False] * len(faces)

    def directed(fi):
        f = faces[fi]
        m = len(f)
        return {(f[k], f[(k + 1) % m]) for k in range(m)}

    for seed in range(len(faces)):
        if done[seed]:
            continue
        done[seed] = True
        dq = deque([seed])
        while dq:
            fi = dq.popleft()
            di = directed(fi)
            f = faces[fi]
            m = len(f)
            for k in range(m):
                a, b = f[k], f[(k + 1) % m]
                for fj in edge_faces[edge_key(a, b)]:
                    if fj == fi:
                        continue
                    if not done[fj]:
                        if (a, b) in directed(fj):
                            faces[fj].reverse()
                        done[fj] = True
                        dq.append(fj)
                    elif (a, b) in directed(fj):
                        raise CageError("surface is not orientable")
    return [tuple(f) for f in faces]


class Cage:
    """Control polygon of a Catmull-Clark subdivision surface.

    Parameters
    ----------
    vertices : (nv,3) array
    faces : sequence of vertex-index sequences (triangles, quads, n-gons)
    vertex_groups : {name: [vertex ids]}   (supports, point loads, ...)
    face_groups : {name: [face ids]}       (load regions, thickness zones, ...)
    """

    def __init__(self, vertices, faces, vertex_groups=None, face_groups=None,
                 name="cage", meta=None, fix_orientation=False):
        self.V = np.array(vertices, dtype=float).reshape(-1, 3)
        faces = [tuple(int(i) for i in f) for f in faces]
        nv = len(self.V)
        for fi, f in enumerate(faces):
            if len(f) < 3:
                raise CageError(f"face {fi} has fewer than 3 vertices")
            if len(set(f)) != len(f):
                raise CageError(f"face {fi} repeats a vertex: {f}")
            if min(f) < 0 or max(f) >= nv:
                raise CageError(f"face {fi} has out-of-range vertex index")
        orientation_fixed = False
        if fix_orientation:
            new_faces = _orient_consistently(faces)
            orientation_fixed = new_faces != faces
            faces = new_faces
        self.faces = faces
        self.vertex_groups = {str(k): sorted({int(i) for i in v})
                              for k, v in (vertex_groups or {}).items()}
        self.face_groups = {str(k): sorted({int(i) for i in v})
                            for k, v in (face_groups or {}).items()}
        self.name = name
        self.meta = dict(meta or {})
        if orientation_fixed:
            self.meta["orientation_fixed"] = True   # some faces were flipped vs. input
        self.topology = Topology(nv, faces)

    # ------------------------------------------------------------------
    @property
    def nv(self):
        return len(self.V)

    @property
    def nf(self):
        return len(self.faces)

    @property
    def bedge(self):
        return self.topology.bedge

    @property
    def corner(self):
        return self.topology.corner

    @property
    def is_closed(self):
        return not self.topology.bedge

    def copy_with(self, V):
        c = Cage.__new__(Cage)
        c.V = np.array(V, dtype=float).reshape(-1, 3)
        c.faces = self.faces
        c.vertex_groups = self.vertex_groups
        c.face_groups = self.face_groups
        c.name = self.name
        c.meta = self.meta
        c.topology = self.topology
        return c

    def median_edge_length(self):
        L = [np.linalg.norm(self.V[a] - self.V[b])
             for (a, b) in self.topology.edge_faces]
        return float(np.median(L))

    # ------------------------------------------------------------------
    def to_dict(self):
        return {
            "format": "subdivfe-cage", "version": 1, "name": self.name,
            "vertices": self.V.tolist(),
            "faces": [list(f) for f in self.faces],
            "vertex_groups": self.vertex_groups,
            "face_groups": self.face_groups,
            "meta": self.meta,
        }

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def from_dict(cls, d, fix_orientation=True):
        if d.get("format") != "subdivfe-cage":
            raise CageError("not a subdivfe cage file")
        return cls(d["vertices"], d["faces"], d.get("vertex_groups"),
                   d.get("face_groups"), d.get("name", "cage"), d.get("meta"),
                   fix_orientation=fix_orientation)

    @classmethod
    def load(cls, path, fix_orientation=True):
        with open(path) as fh:
            return cls.from_dict(json.load(fh), fix_orientation)
