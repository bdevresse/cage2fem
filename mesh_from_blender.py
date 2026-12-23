#!/usr/bin/env python3
"""Blender file or cage .json -> Kratos mdpa files (shell or solid), including SubModelParts.

    python mesh_from_blender.py t_joint --type shell
    python mesh_from_blender.py path/to/t_joint.blend --type solid --h-ratio 0.1
    python mesh_from_blender.py hypar --type shell --submodelparts config.json

Objects in the Blender file (recognised by name):
    Cage           control polygon of the subdivision surface
    FIX_<name>     closed volume -> SubModelPart DISPLACEMENT_FIXED_<name>: all nodes inside
    LOAD_<name>    closed volume -> SubModelPart SURFACELOAD_<name>: surface load conditions
                   on all surface triangles that are completely inside
    BOUND_<name>   any surface   -> own mdpa file, for design space limits.
                   Its normals must point to the side where the design is allowed.

SubModelParts can also be selected by coordinates, instead of or in addition to the objects:
    --submodelparts FILE.json         for the FE mesh
    --submodelparts-cage FILE.json    for the control polygon
The format is described in scripts/mdpa_submodelparts.py.

A cage .json (e.g. from subdivfe.shapes, see examples/05_python_cages) needs no Blender. It has
no named objects, so its SubModelParts come from the configs and from its vertex groups.

Output in models/<name>_<type>/:
    <name>_cage.mdpa             control polygon + SubModelParts (the control points whose
                                 limit surface point is inside the volume). For each FIX_ also
                                 <SubModelPart>_INFLUENCE: every control point that moves at
                                 least one of the fixed FE nodes
    <name>_shell|solid.mdpa      FE mesh + SubModelParts (solid: also Solid and Skin)
    <name>_bound_<name>.mdpa     one per BOUND_ object
    aux/                         mesh report, cage->FE map P, meshes for viewing
A solid needs a closed cage. Its surface mesh is kept exactly; only the inside is added.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "scripts")]

import numpy as np  # noqa: E402

import check_against_blender  # noqa: E402
from mdpa_submodelparts import Mdpa, MdpaError, apply_config  # noqa: E402
from subdivfe import Cage  # noqa: E402
from subdivfe.cage import CageError  # noqa: E402
from subdivfe.dense import DenseSurface  # noqa: E402
from subdivfe.femodel import build_fe_model, uniform_fe_model  # noqa: E402
from subdivfe.limit import LimitEvaluator  # noqa: E402
from subdivfe.mdpa import _name, write_cage_mdpa, write_mdpa  # noqa: E402
from subdivfe.meshing import remesh_pymeshlab  # noqa: E402
from subdivfe.meshio_simple import write_obj  # noqa: E402
from subdivfe.regions import ClosedVolume, RegionError  # noqa: E402
from subdivfe.solid import (SolidMeshError, split_surface_tets,  # noqa: E402
                            tetrahedralize_tetgen, write_solid_outputs)

SMP_PREFIX = {"FIX": "DISPLACEMENT_FIXED_", "LOAD": "SURFACELOAD_"}
LOAD_CONDITION = "SurfaceLoadCondition3D3N"
SURFACE_CONDITION = "SurfaceCondition3D3N"     # geometry only, carries no load


class WorkflowError(Exception):
    pass


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blend", help=".blend file or cage .json, or just its name if it is in the "
                                   "blender/ or examples/05_python_cages/cages/ folder")
    ap.add_argument("--type", choices=["shell", "solid"], required=True)
    ap.add_argument("--h-ratio", type=float, default=0.1,
                    help="FE edge length relative to the median cage edge (default 0.1)")
    ap.add_argument("--h", type=float, help="absolute FE edge length (instead of --h-ratio)")
    ap.add_argument("--uniform", type=int, metavar="LEVEL",
                    help="refine the cage uniformly LEVEL times instead of remeshing")
    ap.add_argument("--tet-size", type=float, default=1.25,
                    help="solid: largest inner tet edge relative to the mean surface edge "
                         "(default 1.25; larger = coarser inside)")
    ap.add_argument("--submodelparts", metavar="JSON",
                    help="config with SubModelParts to add to the FE mesh")
    ap.add_argument("--submodelparts-cage", metavar="JSON",
                    help="config with SubModelParts to add to the control polygon")
    ap.add_argument("--element", help="Kratos element (default ShellThinElement3D3N or "
                                      "SmallDisplacementElement3D4N)")
    ap.add_argument("--cage", default="Cage", help="name of the cage object (default Cage)")
    ap.add_argument("--out", help="output folder (default models/<name>_<type>)")
    ap.add_argument("--blender", help="Blender executable (default: $BLENDER, the PATH, or "
                                      "~/Downloads/blender-*/blender)")
    a = ap.parse_args(argv)
    if a.h_ratio <= 0 or (a.h is not None and a.h <= 0) or a.tet_size <= 0:
        ap.error("--h-ratio, --h and --tet-size must be positive")
    return a


CAGE_DIR = os.path.join(HERE, "examples", "05_python_cages", "cages")


def find_blend(arg):
    """The .blend file or cage .json to read: the path itself, or a name in blender/ or CAGE_DIR."""
    for folder, ext in (("", ".blend"), ("", ".json"), (os.path.join(HERE, "blender"), ".blend"),
                        (CAGE_DIR, ".json")):
        for p in (os.path.join(folder, arg), os.path.join(folder, arg + ext)):
            if p.endswith(ext) and os.path.isfile(p):
                return os.path.abspath(p)
    raise WorkflowError(f"no .blend or cage .json file '{arg}' found "
                        f"(also looked in {HERE}/blender and {CAGE_DIR})")


def find_blender(arg):
    local = sorted(glob.glob(os.path.expanduser("~/Downloads/blender-*/blender")))
    for c in [arg] if arg else [os.environ.get("BLENDER"), "blender", *reversed(local)]:
        if c and shutil.which(c):
            return shutil.which(c)
    raise WorkflowError("Blender executable not found; pass it with --blender")


def run_blender(exe, script, args, blend=None):
    cmd = [exe, "-b", *([blend] if blend else []), "--python-exit-code", "1",
           "-P", os.path.join(HERE, "blender", script), "--", *args]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        raise WorkflowError(f"Blender failed in {script}:\n{r.stdout[-2500:]}")
    for ln in r.stdout.splitlines():
        if ln.startswith("[export_cage]"):
            print(ln)


def read_regions(parts):
    """FIX_/LOAD_ objects -> [(SubModelPart name, kind, ClosedVolume)]"""
    regions, seen = [], {}
    for p in parts:
        if p["kind"] == "BOUND":
            key = "bound_" + short_name(p)
        else:
            key = SMP_PREFIX[p["kind"]] + short_name(p)
            regions.append((key, p["kind"],
                            ClosedVolume(p["vertices"], p["triangles"], p["object"])))
        if key.lower() in seen:
            raise WorkflowError(f"'{p['object']}' and '{seen[key.lower()]}' give the same name "
                                f"'{key}'; rename one of them")
        seen[key.lower()] = p["object"]
    return regions


def check_selector(sel, where):
    """Find typos before the meshing, which can take minutes."""
    if isinstance(sel, list):
        for s in sel:
            check_selector(s, where)
        return
    if not isinstance(sel, dict):
        raise WorkflowError(f"{where}: a selector must be an object, got {sel!r}")
    for key, val in sel.items():
        if key in ("any", "all", "not"):
            check_selector(val, where)
        elif key not in ("plane", "box", "sphere", "cylinder", "node_ids", "submodelpart") \
                and not key.startswith("_"):
            raise WorkflowError(f"{where}: unknown selector '{key}'")


def read_config(path, regions):
    """Config of mdpa_submodelparts.py for --submodelparts / --submodelparts-cage."""
    if path is None:
        return None
    try:
        with open(path) as fh:
            cfg = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"cannot read the SubModelPart config {path}: {exc}") from None
    specs = cfg.get("submodelparts") if isinstance(cfg, dict) else None
    if not isinstance(specs, list) or not specs:
        raise WorkflowError(f"{path}: needs a non-empty 'submodelparts' list")
    used = {name for name, _, _ in regions}
    for spec in specs:
        if not isinstance(spec, dict) or "name" not in spec or "select" not in spec:
            raise WorkflowError(f"{path}: every SubModelPart needs a 'name' and a 'select'")
        if spec["name"] in used:
            raise WorkflowError(f"{path}: the name '{spec['name']}' is used twice (in the config "
                                "or by a FIX_/LOAD_ object in the Blender file)")
        used.add(spec["name"])
        check_selector(spec["select"], f"{path}, {spec['name']}")
    return cfg


def short_name(part):
    nm = part["object"].split("_", 1)[1]
    if not nm:
        raise WorkflowError(f"object '{part['object']}' needs a name after the prefix")
    return _name(nm).removeprefix("G_")


def add_regions(src, dst, regions, X, first_id, conditions, influence=None,
                config=None):
    """Copy mdpa src -> dst with one SubModelPart per region. X are the coordinates used for
    the selection, row i belongs to node id first_id + i. influence (cage file only)
    is (P, X_surface) and adds the _INFLUENCE SubModelParts. The SubModelParts of config come
    last, so they can refer to the others. Returns {name: (nodes, conditions)}."""
    cfg = config or {}
    m = Mdpa.read(src, geometry_overrides=cfg.get("geometry_overrides"),
                  tolerance=cfg.get("tolerance"))
    rows = {}
    for name, kind, vol in regions:
        if influence and kind == "FIX":
            P, X_surface = influence
            Q = abs(P[np.nonzero(vol.contains(X_surface))[0]])
            if Q.shape[0]:
                ids = np.nonzero(Q.max(axis=0).toarray().ravel() > 1e-12)[0] + first_id
                m.add_submodelpart(name + "_INFLUENCE", {"node_ids": ids.tolist()})
                rows[name + "_INFLUENCE"] = (len(ids), 0)
        ids = (np.nonzero(vol.contains(X))[0] + first_id).tolist()
        if not ids and not conditions:
            print(f"[parts] warning: {name} contains no cage vertices, so the cage file has no "
                  "such SubModelPart")
            continue
        if not ids:
            raise WorkflowError(f"{name}: no FE nodes are inside this volume; check its position")
        kw = {}
        if kind == "LOAD" and conditions:
            kw = dict(entities="conditions", condition=LOAD_CONDITION, properties_id=1)
        s = m.add_submodelpart(name, {"node_ids": ids}, **kw)
        rows[name] = (len(s.nodes), len(s.conditions))
    if config:
        for s, _ in apply_config(m, config):
            rows[s.name] = (len(s.nodes), len(s.conditions))
    m.write(dst)
    m.verify(dst)
    return rows


def write_bound(path, part):
    """Surface made of conditions only, as mesh_based_packaging of the
    ShapeOptimizationApplication expects it."""
    with open(path, "w") as fh:
        fh.write(f"// design space limit '{part['object']}', normals point to the allowed side\n")
        fh.write("Begin ModelPartData\nEnd ModelPartData\n\nBegin Properties 1\nEnd Properties\n\n")
        fh.write("Begin Nodes\n")
        for i, x in enumerate(part["vertices"], 1):
            fh.write(f"  {i} {x[0]:.16e} {x[1]:.16e} {x[2]:.16e}\n")
        fh.write(f"End Nodes\n\nBegin Conditions {SURFACE_CONDITION}\n")
        for i, t in enumerate(part["triangles"], 1):
            fh.write(f"  {i} 1 {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
        fh.write("End Conditions\n")


def build_surface(cage, a):
    if a.uniform is not None:
        return uniform_fe_model(cage, a.uniform)
    dense = DenseSurface(cage, 4)
    X, tris = remesh_pymeshlab(dense.X, dense.tris, a.h or a.h_ratio * cage.median_edge_length())
    return build_fe_model(cage, X, tris, dense_level=4)


def run(a):
    blend = find_blend(a.blend)
    from_json = blend.endswith(".json")
    blender = None if from_json else find_blender(a.blender)
    name = os.path.splitext(os.path.basename(blend))[0]
    out = os.path.abspath(a.out or os.path.join(HERE, "models", f"{name}_{a.type}"))
    aux = os.path.join(out, "aux")
    os.makedirs(aux, exist_ok=True)

    print(f"== 1/4 Reading {blend}")
    if from_json:
        # a cage without Blender: no FIX_, LOAD_ or BOUND_ objects, SubModelParts only by config
        parts, regions = [], []
        cage = Cage.load(blend)
        cage.save(os.path.join(aux, "cage.json"))
        write_cage_mdpa(os.path.join(aux, "cage.mdpa"), cage.V, cage.faces)
        print(f"[cage] {cage.nv} vertices, {cage.nf} faces, vertex groups "
              f"{sorted(cage.vertex_groups) or 'none'}")
    else:
        run_blender(blender, "export_model.py", ["--cage", a.cage, "--outdir", aux], blend)
        with open(os.path.join(aux, "parts.json")) as fh:
            d = json.load(fh)
        parts = d["parts"]
        regions = read_regions(parts)
        print(f"[parts] found {[p['object'] for p in parts] or 'no FIX_, LOAD_ or BOUND_ objects'}")
        if d["ignored"]:
            print(f"[parts] warning: ignored {d['ignored']} (name has no FIX_, LOAD_ or BOUND_ prefix)")
    fe_config = read_config(a.submodelparts, regions)
    cage_config = read_config(a.submodelparts_cage, regions)
    cage_json = os.path.join(aux, "cage.json")
    cage = Cage.load(cage_json)
    if a.type == "solid" and not cage.is_closed:
        raise WorkflowError(f"a solid needs a closed cage, but '{a.cage}' has "
                            f"{len(cage.bedge)} open edges. Close it in Blender or use --type shell")

    if from_json:
        print("== 2/4 Comparison with Blender's limit surface skipped (cage from a .json file)")
    else:
        print("== 2/4 Comparing the limit surface with Blender")
        ref = os.path.join(aux, "blender_limit.json")
        run_blender(blender, "limit_reference.py", [cage_json, "--level", "3", "--out", ref])
        if check_against_blender.main(cage_json, ref):
            raise WorkflowError("the limit surface differs from Blender's, see above")

    print("== 3/4 Meshing")
    model = build_surface(cage, a)
    X = model.positions()
    base = os.path.join(aux, "model.mdpa")
    if a.type == "solid":
        h = model.info["quality"]["edge_mean"] * a.tet_size
        X_tet, tets = tetrahedralize_tetgen(X, model.tris, max_volume=h ** 3 / (6 * 2 ** 0.5))
        X_tet, tets, n_split = split_surface_tets(X_tet, tets)
        print(f"[solid] split {n_split} tets that had all their nodes on the surface")
        sm = write_solid_outputs(model, X_tet, tets, aux, skin_condition=SURFACE_CONDITION,
                                 element=a.element or "SmallDisplacementElement3D4N")
        X = sm.positions(X)
        base = os.path.join(aux, "model_solid.mdpa")
    else:
        write_mdpa(base, X, model.tris, element=a.element or "ShellThinElement3D3N",
                   node_groups=model.node_groups, elem_groups=model.elem_groups, main_name=name)
        model.save(aux)
        with open(os.path.join(aux, "report.json"), "w") as fh:
            json.dump(model.info, fh, indent=1,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_obj(os.path.join(aux, "fe_surface.obj"), model.positions(), model.tris)

    print("== 4/4 Writing mdpa files")
    files = []
    fe = os.path.join(out, f"{name}_{a.type}.mdpa")
    rows = add_regions(base, fe, regions, X, 1, conditions=True, config=fe_config)
    files.append(fe)
    # a control point belongs to a region if its point on the limit surface is inside
    ev = LimitEvaluator(cage)
    X_limit = np.array([ev.position(*ev.vertex_location(i)) for i in range(cage.nv)])
    cage_mdpa = os.path.join(out, f"{name}_cage.mdpa")
    cage_rows = add_regions(os.path.join(aux, "cage.mdpa"), cage_mdpa, regions, X_limit, 0,
                            conditions=False, influence=(model.P, model.positions()),
                            config=cage_config)
    files.append(cage_mdpa)
    for p in parts:
        if p["kind"] == "BOUND":
            files.append(os.path.join(out, f"{name}_bound_{short_name(p)}.mdpa"))
            write_bound(files[-1], p)
    os.remove(base)                                # same mesh as fe, without the SubModelParts

    q = model.info["quality"]
    print(f"\n{model.n_nodes} surface nodes, {len(model.tris)} triangles, mean edge "
          f"{q['edge_mean']:.4g}, smallest angle {q['min_angle']:.1f} deg")
    names = [*rows, *(n for n in cage_rows if n not in rows and not n.endswith("_INFLUENCE"))]
    if names:
        print(f"{'SubModelPart':<45}{'FE nodes':>10}{'conditions':>12}{'cage nodes':>12}{'influence':>11}")
        for nm in names:
            n, c = rows.get(nm, (0, 0))
            infl = cage_rows.get(nm + "_INFLUENCE", ("",))[0]
            print(f"{nm:<45}{n:>10}{c:>12}{cage_rows.get(nm, (0,))[0]:>12}{infl:>11}")
    print("Files:")
    for f in files:
        print("  " + f)


def main(argv=None):
    a = parse_args(argv)
    try:
        run(a)
    except (WorkflowError, MdpaError, CageError, RegionError, SolidMeshError, ImportError) as exc:
        sys.stdout.flush()
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
