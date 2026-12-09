#!/usr/bin/env python3
"""Cage (JSON from Blender) -> FE shell mesh on the limit surface -> Kratos mdpa.

Modes
-----
uniform       Uniformly refined cage (level N), nodes on the exact limit surface,
              quads split into triangles. No remesher needed; mesh size follows
              the cage.
remesh        Dense limit surface -> PyMeshLab isotropic remeshing -> nodes tied
              back to the cage (needs `pip install pymeshlab`).
export-dense  Only write the dense triangulated limit surface (OBJ) so that you can
              remesh it by hand in the MeshLab GUI (or any other mesher).
from-mesh     Read a triangle mesh (OBJ/PLY) you remeshed externally and tie it
              to the cage.

Outputs (in OUTDIR): model.mdpa, P.npz (+ fe_topology.npz, fe_meta.json, cage.json),
fe_mesh.obj, report.json.  x_fem = P @ x_cage.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from subdivfe import Cage  # noqa: E402
from subdivfe.dense import DenseSurface  # noqa: E402
from subdivfe.femodel import build_fe_model, uniform_fe_model  # noqa: E402
from subdivfe.mdpa import SHELL_ELEMENTS_3N, write_mdpa  # noqa: E402
from subdivfe.meshing import remesh_pymeshlab  # noqa: E402
from subdivfe.meshio_simple import read_mesh, write_obj  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cage")
    ap.add_argument("outdir")
    ap.add_argument("--mode", choices=["uniform", "remesh", "export-dense", "from-mesh"],
                    default="uniform")
    ap.add_argument("--level", type=int, default=3, help="uniform: refinement level")
    ap.add_argument("--dense-level", type=int, default=4,
                    help="dense limit sampling level used to locate nodes (default 4)")
    ap.add_argument("--target-length", type=float, help="remesh: absolute target edge length")
    ap.add_argument("--h-ratio", type=float, default=0.5,
                    help="remesh: target edge = h_ratio * median cage edge (default 0.5)")
    ap.add_argument("--iterations", type=int, default=10, help="remesh iterations")
    ap.add_argument("--mesh", help="from-mesh: OBJ/PLY triangle mesh")
    ap.add_argument("--polish", type=int, default=2, help="Newton polish iterations (0=off)")
    ap.add_argument("--element", default="ShellThinElement3D3N", choices=SHELL_ELEMENTS_3N)
    ap.add_argument("--thickness", type=float)
    ap.add_argument("--young", type=float)
    ap.add_argument("--poisson", type=float)
    ap.add_argument("--density", type=float)
    ap.add_argument("--no-sub-model-parts", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.outdir, exist_ok=True)
    cage = Cage.load(a.cage)
    if cage.meta.get("orientation_fixed"):
        print("[cage] note: inconsistent face orientation was repaired (some faces flipped)")
    print(f"[cage] {cage.nv} vertices, {cage.nf} faces, "
          f"{'closed' if cage.is_closed else 'open'}, {int(cage.corner.sum())} sharp corners, "
          f"median edge {cage.median_edge_length():.4g}")

    if a.mode == "export-dense":
        d = DenseSurface(cage, a.dense_level)
        path = os.path.join(a.outdir, "dense_surface.obj")
        d.export_obj(path)
        print(f"[dense] wrote {path}: {d.n_vertices} vertices, {len(d.tris)} triangles\n"
              f"        median cage edge = {cage.median_edge_length():.4g}; in MeshLab use\n"
              f"        Filters > Remeshing > Isotropic Explicit Remeshing, Target Length "
              f"~ {a.h_ratio * cage.median_edge_length():.4g}, then export OBJ/PLY and run "
              f"--mode from-mesh")
        return 0

    if a.mode == "uniform":
        model = uniform_fe_model(cage, a.level)
    else:
        if a.mode == "remesh":
            dense = DenseSurface(cage, a.dense_level)
            h = a.target_length or a.h_ratio * cage.median_edge_length()
            Xd, Fd = remesh_pymeshlab(dense.X, dense.tris, h, iterations=a.iterations)
            X, tris = Xd, Fd
        else:
            if not a.mesh:
                ap.error("--mesh is required for mode from-mesh")
            X, tris = read_mesh(a.mesh)
            print(f"[mesh] read {len(X)} vertices, {len(tris)} triangles from {a.mesh}")
        model = build_fe_model(cage, X, tris, dense_level=a.dense_level, polish=a.polish)

    Xf = model.positions()
    props = {}
    if a.thickness is not None:
        props["THICKNESS"] = a.thickness
    if a.young is not None:
        props["YOUNG_MODULUS"] = a.young
    if a.poisson is not None:
        props["POISSON_RATIO"] = a.poisson
    if a.density is not None:
        props["DENSITY"] = a.density
    ng = {} if a.no_sub_model_parts else model.node_groups
    eg = {} if a.no_sub_model_parts else model.elem_groups
    mdpa = os.path.join(a.outdir, "model.mdpa")
    write_mdpa(mdpa, Xf, model.tris, element=a.element, properties=props,
               node_groups=ng, elem_groups=eg, main_name=cage.name)
    write_obj(os.path.join(a.outdir, "fe_mesh.obj"), Xf, model.tris)
    model.save(a.outdir)
    with open(os.path.join(a.outdir, "report.json"), "w") as fh:
        json.dump(model.info, fh, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    q = model.info["quality"]
    c = model.info["conditioning"]
    print(f"[done] {model.n_nodes} nodes / {len(model.tris)} elements -> {mdpa}")
    print(f"       edge length min/mean/max = {q['edge_min']:.4g}/{q['edge_mean']:.4g}/{q['edge_max']:.4g}, "
          f"angles {q['min_angle']:.1f}..{q['max_angle']:.1f} deg")
    print(f"       map P: {c['nnz_per_row_mean']:.1f} nnz/row, sigma_min={c['sigma_min']:.3g}, "
          f"cond={c['cond']:.3g}, full column rank={c['full_column_rank']}, "
          f"weak cage vertices={model.info.get('n_weak_cage_vertices', 0)}")
    print(f"       groups: nodes {sorted(model.node_groups)}, elements {sorted(model.elem_groups)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
