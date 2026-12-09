"""In-process Kratos helpers (imported lazily; needs KratosMultiphysics).

NOTE: not exercised in the development sandbox (no Kratos there).  These are
thin wrappers around documented ModelPart / Node accessors - check them on a
tiny model first (see ``selfcheck``).

Node ids in the generated mdpa are 1..n and row i of the mapping matrix P is
node id i+1, so coordinate arrays are exchanged in node-id order.
"""
from __future__ import annotations

import numpy as np


def _km():
    import KratosMultiphysics as KM
    return KM


def sorted_nodes(model_part):
    return sorted(model_part.Nodes, key=lambda n: n.Id)


def get_coordinates(model_part):
    return np.array([[n.X0, n.Y0, n.Z0] for n in sorted_nodes(model_part)])


def set_coordinates(model_part, X):
    """Move the *reference* configuration (X0,Y0,Z0) and the current one.
    Call before initialising a new analysis stage on the same model part."""
    nodes = sorted_nodes(model_part)
    X = np.asarray(X, dtype=float)
    if len(nodes) != len(X):
        raise ValueError(f"{len(nodes)} nodes in the model part but {len(X)} rows given")
    for n, x in zip(nodes, X):
        n.X0, n.Y0, n.Z0 = float(x[0]), float(x[1]), float(x[2])
        n.X, n.Y, n.Z = float(x[0]), float(x[1]), float(x[2])


def read_nodal_vector(model_part, variable="SHAPE_SENSITIVITY", historical=True):
    """(n,3) array of a nodal vector variable in node-id order."""
    KM = _km()
    var = KM.KratosGlobals.GetVariable(variable)
    get = (lambda n: n.GetSolutionStepValue(var)) if historical else (lambda n: n.GetValue(var))
    return np.array([list(get(n)) for n in sorted_nodes(model_part)])


def selfcheck(model_part, mapper, atol=1e-10):
    """Verify that the mdpa read by Kratos matches P @ V0 (ids, order, coordinates)."""
    X = get_coordinates(model_part)
    ref = mapper.fem_coordinates(mapper.V0)
    if X.shape != ref.shape:
        raise RuntimeError(f"node count mismatch: Kratos {X.shape}, mapping {ref.shape}")
    err = np.abs(X - ref).max()
    if err > atol:
        raise RuntimeError(f"coordinates differ from P @ V0 by {err:.3e}")
    return err
