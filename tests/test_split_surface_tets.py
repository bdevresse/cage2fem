"""Tets with all nodes on the surface are split, without changing the surface (subdivfe.solid)."""
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from subdivfe.solid import split_surface_tets, tet_quality, tet_volumes  # noqa: E402


def boundary_faces(tets):
    count = {}
    for t in tets:
        for f in combinations(sorted(int(v) for v in t), 3):
            count[f] = count.get(f, 0) + 1
    return {f for f, c in count.items() if c == 1}


def octahedron():
    """4 tets around the inner edge 0-1, two of them flat."""
    X = np.array([[0, 0, 1], [0, 0, -1], [0.05, 0.9, 0], [-1, 0, 0], [0.05, -0.9, 0], [0.1, 0, 0]], float)
    return X, np.array([[0, 1, 2 + i, 2 + (i + 1) % 4] for i in range(4)])


def test_split():
    X, tets = octahedron()
    Y, new, n_split = split_surface_tets(X, tets)
    assert n_split == 1 and len(Y) == 7 and len(new) == 8
    np.testing.assert_array_equal(Y[:6], X)                 # node ids of the surface stay the same
    assert boundary_faces(new) == boundary_faces(tets)
    assert all((t == 6).any() for t in new)                 # no tet with surface nodes only
    assert tet_volumes(Y, new).min() > 0
    assert np.isclose(tet_volumes(Y, new).sum(), np.abs(tet_volumes(X, tets)).sum())
    assert tet_quality(Y, new).min() > np.abs(tet_quality(X, tets)).min()


def test_nothing_to_split():
    X, tets = octahedron()
    Y, new, _ = split_surface_tets(X, tets)
    Z, same, n_split = split_surface_tets(Y, new)
    assert n_split == 0 and len(Z) == len(Y) and len(same) == len(new)
    # a single tet has no inner edge, it is kept
    Z, same, n_split = split_surface_tets(X[:4], np.array([[0, 1, 2, 3]]))
    assert n_split == 0 and len(Z) == 4 and len(same) == 1
