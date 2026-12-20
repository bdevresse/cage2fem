"""Export everything mesh_from_blender.py needs from a .blend file.

    blender -b model.blend --python-exit-code 1 -P export_model.py -- --cage Cage --outdir DIR

Writes DIR/cage.json + DIR/cage.mdpa (see export_cage.py) and DIR/parts.json with all
mesh objects named FIX_*, LOAD_* or BOUND_* (prefix not case sensitive).  Those are exported
in world space, triangulated and WITH their modifiers applied, unlike the cage.
"""
import argparse
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_cage import export_cage  # noqa: E402

PREFIXES = ("FIX_", "LOAD_", "BOUND_")


def export_part(obj, kind):
    if obj.name not in bpy.context.view_layer.objects:
        raise RuntimeError(f"'{obj.name}' is in a collection that is excluded from the view "
                           "layer; enable the collection or rename the object")
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    # hidden objects are not evaluated by Blender, so their modifiers would be lost
    obj.hide_viewport = False
    obj.hide_set(False)
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    me.calc_loop_triangles()
    scale = bpy.context.scene.unit_settings.scale_length
    mw = ev.matrix_world
    verts = [[c * scale for c in mw @ v.co] for v in me.vertices]
    tris = [list(t.vertices) for t in me.loop_triangles]
    if mw.determinant() < 0:                      # a mirrored object turns its normals around
        tris = [t[::-1] for t in tris]
    ev.to_mesh_clear()
    if not tris:
        raise RuntimeError(f"'{obj.name}' has no faces")
    return {"object": obj.name, "kind": kind, "vertices": verts, "triangles": tris}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cage", default="Cage")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    cage = next((o for o in meshes if o.name == a.cage), None)
    if cage is None:
        raise RuntimeError(f"no mesh object '{a.cage}' in the scene; mesh objects are "
                           f"{[o.name for o in meshes]} (choose one with --cage)")
    export_cage(cage, os.path.join(a.outdir, "cage.json"))
    parts, ignored = [], []
    for o in meshes:
        if o is cage:
            continue
        kind = next((p[:-1] for p in PREFIXES if o.name.upper().startswith(p)), None)
        if kind is None:
            ignored.append(o.name)
        else:
            parts.append(export_part(o, kind))
    with open(os.path.join(a.outdir, "parts.json"), "w") as fh:
        json.dump({"parts": parts, "ignored": ignored}, fh)


main()
