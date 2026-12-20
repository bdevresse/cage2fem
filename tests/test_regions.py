import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from subdivfe.regions import ClosedVolume, RegionError  # noqa: E402

V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
QUADS = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
T = [t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))]


def test_contains_random_points_and_boundary():
    P = np.random.default_rng(0).uniform(-0.5, 1.5, (2000, 3))
    want = ((P >= 0) & (P <= 1)).all(axis=1)
    assert (ClosedVolume(V, T).contains(P) == want).all()
    flipped = [T[0][::-1]] + T[1:]                       # inconsistent normals are repaired
    assert (ClosedVolume(V, flipped).contains(P) == want).all()
    on = [[0.3, 0.6, 1.0], [0.0, 0.0, 0.4], [1.0, 1.0, 1.0]]
    assert ClosedVolume(V, T).contains(on).all()


def test_open_mesh_is_rejected():
    with pytest.raises(RegionError, match="not a closed volume"):
        ClosedVolume(V, T[:-1])
