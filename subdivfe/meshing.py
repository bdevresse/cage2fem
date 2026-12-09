"""Remeshing back-ends.

The pipeline only needs *some* triangle mesh close to the limit surface;
``build_fe_model`` then ties its nodes to the cage.  Back-ends:

* ``remesh_pymeshlab`` - MeshLab's isotropic explicit remeshing via PyMeshLab
  (``pip install pymeshlab``); automated, uniform target edge length.
* by hand in the MeshLab GUI: export the dense surface (``DenseSurface.export_obj``),
  Filters > Remeshing, Simplification and Reconstruction > Remeshing: Isotropic
  Explicit Remeshing (Target Length in world units), export OBJ/PLY, then run
  the ``from-mesh`` mode of ``scripts/build_fe_model.py``.
* any other tool (Gmsh with size fields, Instant Meshes / QuadriFlow + triangulate,
  CGAL, Mmg ...): same contract.
"""
from __future__ import annotations

import numpy as np

from .meshio_simple import compact


def remesh_pymeshlab(V, F, target_length, iterations: int = 10, adaptive: bool = False,
                     feature_deg: float = 30.0, verbose=print):
    """Isotropic explicit remeshing with PyMeshLab (absolute target length)."""
    try:
        import pymeshlab as ml
    except ImportError as e:
        raise ImportError("pymeshlab is not installed (pip install pymeshlab); "
                          "alternatively remesh in the MeshLab GUI and use "
                          "mode 'from-mesh'") from e
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(V, dtype=np.float64),
                        face_matrix=np.asarray(F, dtype=np.int32)))
    try:
        tl = ml.PureValue(float(target_length))
    except AttributeError:                       # very old pymeshlab
        tl = ml.AbsoluteValue(float(target_length))
    kwargs = dict(iterations=int(iterations), targetlen=tl, adaptive=bool(adaptive),
                  featuredeg=float(feature_deg))
    name = ("meshing_isotropic_explicit_remeshing"
            if hasattr(ms, "meshing_isotropic_explicit_remeshing")
            else "remeshing_isotropic_explicit_remeshing")
    getattr(ms, name)(**kwargs)
    m = ms.current_mesh()
    V2, F2 = compact(m.vertex_matrix(), m.face_matrix())
    if verbose:
        verbose(f"[meshlab] isotropic remesh: {len(V2)} vertices, {len(F2)} triangles "
                f"(target edge {target_length:g})")
    return V2, F2


def jittered_coarse_mesh(cage, level, jitter=0.0, seed=0):
    """Test helper (no remesher needed): a coarser dyadic triangle mesh whose
    nodes are displaced off the surface by ``jitter`` (relative to the median
    cage edge) to emulate remesher output."""
    from .uniform import UniformMesh
    um = UniformMesh(cage, level)
    X = um.limit_positions()
    tris = um.triangles(X)[0]
    rng = np.random.default_rng(seed)
    X = X + jitter * cage.median_edge_length() * rng.standard_normal(X.shape)
    return X, tris
