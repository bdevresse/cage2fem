"""Dense triangulation of the limit surface that remembers, for every vertex
of every triangle, its parameter location (face, s, u, v) on the cage, plus
the boundary segments with the cage edge they belong to.

This is what links an arbitrary external surface mesh (MeshLab remesh, ...)
back to the cage: the closest dense triangle gives (f, s, u, v) by barycentric
interpolation.  The same dense mesh is what you export to MeshLab.
"""
from __future__ import annotations

import numpy as np

from .uniform import UniformMesh


class DenseSurface:
    def __init__(self, cage, level: int = 4, V=None):
        self.cage = cage
        self.um = UniformMesh(cage, level)
        um = self.um
        self.X = um.limit_positions(V)
        tris, tri_face, quad, corners = um.triangles(self.X)
        self.tris = tris
        self.tri_f = tri_face
        self.tri_s = um.face_s[quad]
        cp = um.face_corner_params()                       # (nq,4,2)
        self.tri_uv = cp[quad[:, None], corners]           # (nt,3,2)
        a, b, c = (self.X[tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1)
        self.tri_area = 0.5 * ln
        self.tri_normal = n / np.maximum(ln, 1e-300)[:, None]
        self.centroids = (a + b + c) / 3.0
        # boundary segments
        seg_a, seg_b, seg_uva, seg_uvb, seg_f, seg_s, seg_tag = [], [], [], [], [], [], []
        for j, q in enumerate(um.faces):
            for k in range(4):
                u0, u1 = q[k], q[(k + 1) % 4]
                key = (u0, u1) if u0 < u1 else (u1, u0)
                tag = um.bedge.get(key)
                if tag is None:
                    continue
                seg_a.append(u0)
                seg_b.append(u1)
                seg_uva.append(cp[j, k])
                seg_uvb.append(cp[j, (k + 1) % 4])
                seg_f.append(um.face_base[j])
                seg_s.append(um.face_s[j])
                seg_tag.append(tag)
        self.seg_pa = self.X[np.array(seg_a, dtype=int)] if seg_a else np.zeros((0, 3))
        self.seg_pb = self.X[np.array(seg_b, dtype=int)] if seg_b else np.zeros((0, 3))
        self.seg_uva = np.array(seg_uva).reshape(-1, 2)
        self.seg_uvb = np.array(seg_uvb).reshape(-1, 2)
        self.seg_f = np.array(seg_f, dtype=np.int64)
        self.seg_s = np.array(seg_s, dtype=np.int64)
        self.seg_tag = seg_tag

    @property
    def n_vertices(self):
        return len(self.X)

    def export_obj(self, path):
        """Write the dense triangulated limit surface (for MeshLab)."""
        from .meshio_simple import write_obj
        write_obj(path, self.X, self.tris)
