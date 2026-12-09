"""Small library of test cages (open and closed, regular and irregular)."""
from __future__ import annotations

import numpy as np

from .cage import Cage


def plate(nx=4, ny=4, lx=1.0, ly=1.0, z=None, name="plate"):
    """Flat (or z(x,y)) rectangular plate, normal +z.  Groups: edges."""
    xs = np.linspace(0, lx, nx + 1)
    ys = np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = np.zeros_like(X) if z is None else z(X, Y)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = lambda i, j: i * (ny + 1) + j
    faces = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
             for i in range(nx) for j in range(ny)]
    vg = {
        "left": [idx(0, j) for j in range(ny + 1)],
        "right": [idx(nx, j) for j in range(ny + 1)],
        "bottom": [idx(i, 0) for i in range(nx + 1)],
        "top": [idx(i, ny) for i in range(nx + 1)],
    }
    fg = {"west": [i * ny + j for i in range(nx) for j in range(ny) if i < nx / 2],
          "east": [i * ny + j for i in range(nx) for j in range(ny) if i >= nx / 2]}
    return Cage(V, faces, vg, fg, name=name)


def hypar(nx=6, ny=6, lx=1.0, ly=1.0, height=0.2, name="hypar"):
    """Hyperbolic paraboloid z = h (2x/lx-1)(2y/ly-1)."""
    z = lambda X, Y: height * (2 * X / lx - 1) * (2 * Y / ly - 1)
    return plate(nx, ny, lx, ly, z, name=name)


def barrel_vault(nx=6, ny=4, radius=1.0, half_angle=0.9, length=2.0, name="vault"):
    """Cylindrical barrel vault, generators along x."""
    z = None
    xs = np.linspace(0, length, nx + 1)
    ang = np.linspace(-half_angle, half_angle, ny + 1)
    X, A = np.meshgrid(xs, ang, indexing="ij")
    V = np.stack([X.ravel(), (radius * np.sin(A)).ravel(),
                  (radius * np.cos(A)).ravel()], axis=1)
    idx = lambda i, j: i * (ny + 1) + j
    faces = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
             for i in range(nx) for j in range(ny)]
    vg = {"end0": [idx(0, j) for j in range(ny + 1)],
          "end1": [idx(nx, j) for j in range(ny + 1)]}
    # orientation: +z-ish outward normal -> reverse so normal points outward
    faces = [f[::-1] for f in faces]
    return Cage(V, faces, vg, {}, name=name, fix_orientation=True)


def _outward(V, faces):
    """Flip all faces if the signed volume of the closed mesh is negative."""
    vol = 0.0
    for f in faces:
        for k in range(1, len(f) - 1):
            vol += np.dot(V[f[0]], np.cross(V[f[k]], V[f[k + 1]])) / 6.0
    return faces if vol >= 0 else [tuple(reversed(f)) for f in faces]


def cube(size=1.0, name="cube"):
    V = size * np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6),
             (1, 2, 6, 5), (0, 4, 7, 3)]
    return Cage(V, _outward(V, faces), name=name, fix_orientation=True)


def cube_sphere(n=2, radius=1.0, name="cube_sphere"):
    """Quad mesh of a sphere from a subdivided cube (8 valence-3 vertices)."""
    pts = {}
    V = []

    def vid(p):
        if p not in pts:
            pts[p] = len(V)
            q = 2.0 * np.array(p) / n - 1.0
            V.append(radius * q / np.linalg.norm(q))
        return pts[p]

    faces = []
    for axis in range(3):
        for side in (0, n):
            for i in range(n):
                for j in range(n):
                    def P(a, b):
                        p = [0, 0, 0]
                        p[axis] = side
                        p[(axis + 1) % 3] = a
                        p[(axis + 2) % 3] = b
                        return tuple(p)
                    faces.append((vid(P(i, j)), vid(P(i + 1, j)),
                                  vid(P(i + 1, j + 1)), vid(P(i, j + 1))))
    V = np.array(V)
    c = Cage(V, faces, name=name, fix_orientation=True)
    return Cage(V, _outward(V, c.faces), name=name, fix_orientation=True)


def torus(nu=8, nv=6, R=1.0, r=0.35, name="torus"):
    """All-regular closed surface (valence 4 everywhere)."""
    V = []
    for i in range(nu):
        for j in range(nv):
            a, b = 2 * np.pi * i / nu, 2 * np.pi * j / nv
            V.append([(R + r * np.cos(b)) * np.cos(a),
                      (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)])
    idx = lambda i, j: (i % nu) * nv + (j % nv)
    faces = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
             for i in range(nu) for j in range(nv)]
    V = np.array(V)
    return Cage(V, faces, name=name, fix_orientation=True)


def icosahedron(radius=1.0, name="icosahedron"):
    """Triangle cage: valence-5 vertices (tests n-gon base faces)."""
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V *= radius / np.linalg.norm(V[0])
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    return Cage(V, _outward(V, faces), name=name, fix_orientation=True)


def pentagon_prism(radius=1.0, height=1.0, name="pentagon_prism"):
    """Mixed n-gons: 2 pentagons + 5 quads."""
    V = []
    for z in (0.0, height):
        for k in range(5):
            a = 2 * np.pi * k / 5
            V.append([radius * np.cos(a), radius * np.sin(a), z])
    V = np.array(V)
    faces = [tuple(range(5))[::-1], tuple(range(5, 10))]
    for k in range(5):
        faces.append((k, (k + 1) % 5, 5 + (k + 1) % 5, 5 + k))
    return Cage(V, _outward(V, faces), name=name, fix_orientation=True)


def ngon_disk(n=5, name="ngon_disk"):
    """Open disk: centre of valence n (interior extraordinary vertex),
    regular boundary vertices and sharp corners."""
    V = [[0.0, 0.0, 0.0]]
    for i in range(n):
        a = 2 * np.pi * i / n
        V.append([np.cos(a), np.sin(a), 0.15 * np.cos(2 * a)])
    for i in range(n):
        a = 2 * np.pi * (i + 0.5) / n
        V.append([1.9 * np.cos(a), 1.9 * np.sin(a), 0.1 * np.sin(3 * a)])
    faces = [(0, 1 + i, 1 + n + i, 1 + (i + 1) % n) for i in range(n)]
    vg = {"rim": [1 + n + i for i in range(n)]}
    return Cage(np.array(V), faces, vg, {}, name=name, fix_orientation=True)


def grid_cage(mask, h=1.0, name="grid"):
    """Quad cage from a boolean cell mask (rows i -> x, cols j -> y);
    holes / L-shapes give boundary vertices of valence > 3 (irregular
    boundary) and several boundary loops."""
    mask = np.asarray(mask, dtype=bool)
    nx, ny = mask.shape
    ids, V = {}, []

    def vid(i, j):
        if (i, j) not in ids:
            ids[(i, j)] = len(V)
            V.append([i * h, j * h, 0.0])
        return ids[(i, j)]

    faces = [(vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1))
             for i in range(nx) for j in range(ny) if mask[i, j]]
    return Cage(np.array(V), faces, name=name)


def l_plate(n=2, name="l_plate"):
    m = np.ones((2 * n, 2 * n), dtype=bool)
    m[n:, n:] = False
    return grid_cage(m, name=name)


def holed_plate(n=3, name="holed_plate"):
    m = np.ones((n, n), dtype=bool)
    m[n // 2, n // 2] = False
    return grid_cage(m, name=name)


def bumpy(cage, amplitude=0.05, seed=0):
    """Return a copy of ``cage`` with smooth-ish random vertex perturbation."""
    rng = np.random.default_rng(seed)
    return cage.copy_with(cage.V + amplitude * rng.standard_normal(cage.V.shape))
