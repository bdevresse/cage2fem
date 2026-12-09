#!/usr/bin/env python3
"""Compare subdivfe's limit points with Blender's Subdivision Surface modifier.

    blender -b -P blender/limit_reference.py -- cage.json --level 3 --out bl.json
    python scripts/check_against_blender.py cage.json bl.json

Both vertex sets are matched through nearest neighbours (vertex ordering of the
two implementations differs).  A correct setup gives maxima ~1e-6 or smaller
(Blender evaluates in single precision) and the same vertex count.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from subdivfe import Cage, UniformMesh  # noqa: E402


def main(cage_path, bl_path, tol=None):
    cage = Cage.load(cage_path)
    with open(bl_path) as fh:
        bl = json.load(fh)
    level = bl["level"]
    B = np.array(bl["vertices"])
    um = UniformMesh(cage, level)
    X = um.limit_positions()
    scale = np.ptp(cage.V, axis=0).max()
    tol = tol or 1e-5 * scale
    d1, _ = cKDTree(X).query(B)
    d2, _ = cKDTree(B).query(X)
    print(f"level {level}: subdivfe {len(X)} vertices, Blender {len(B)} vertices "
          f"({bl.get('blender_version', '?')})")
    print(f"max |blender - nearest subdivfe| = {d1.max():.3e}   "
          f"max |subdivfe - nearest blender| = {d2.max():.3e}   (model size {scale:.3g})")
    ok = len(X) == len(B) and d1.max() < tol and d2.max() < tol
    print("MATCH" if ok else "MISMATCH - check boundary smoothing ('Keep Corners'), "
          "creases, other modifiers, and the unit scale / world transform used at export")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
