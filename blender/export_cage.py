"""Export the subdivision CAGE (control polygon) of a mesh object to subdivfe JSON.

Blender 4.5.  Two ways to run:

  * Scripting workspace: make the cage object active, adjust OUT_PATH below, Run Script.
  * Command line:
        blender -b model.blend -P export_cage.py -- --object Cage --out cage.json

What is exported
  * vertices (world space, multiplied by the scene unit scale -> SI metres by default)
    and polygons in Blender's vertex order (face orientation = shell normal),
  * vertex groups (weight > threshold)  -> node groups (supports, point loads ...),
  * material slots (when the object has more than one) -> face groups
    (load regions, thickness zones ...),
  * Subdivision-modifier settings, for information.

Conventions subdivfe expects (set the Subdivision Surface modifier the same way if
you want Blender's viewport to show the same surface):
  Catmull-Clark, "Use Limit Surface" on, Boundary Smooth = "Keep Corners",
  no creases (edge/vertex creases are not supported in v1 and abort the export).
Only the base mesh is exported; other modifiers (Mirror, ...) are ignored: apply
them first.
"""
import argparse
import json
import os
import sys

import bpy

OUT_PATH = "//cage.json"          # used when run from the UI ("//" = next to the .blend)
WEIGHT_THRESHOLD = 0.5
APPLY_WORLD_MATRIX = True
APPLY_UNIT_SCALE = True


def _parse():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--object")
    ap.add_argument("--out")
    ap.add_argument("--weight-threshold", type=float, default=WEIGHT_THRESHOLD)
    ap.add_argument("--no-world", action="store_true")
    ap.add_argument("--no-unit-scale", action="store_true")
    return ap.parse_args(argv)


def export_cage(obj, out_path, weight_threshold=0.5, world=True, unit_scale=True):
    if obj is None or obj.type != "MESH":
        raise RuntimeError("select the cage mesh object (active object must be a mesh)")
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    me = obj.data
    scale = bpy.context.scene.unit_settings.scale_length if unit_scale else 1.0
    mw = obj.matrix_world
    verts = []
    for v in me.vertices:
        co = (mw @ v.co) if world else v.co
        verts.append([co.x * scale, co.y * scale, co.z * scale])
    polys = [list(p.vertices) for p in me.polygons]

    # creases are not supported -> refuse silently wrong results
    for name in ("crease_edge", "crease_vert"):
        attr = me.attributes.get(name)
        if attr is not None and any(d.value > 0.0 for d in attr.data):
            raise RuntimeError(f"mesh has {name} data: creases are not supported by "
                               "subdivfe v1 (clear them with Edge > Edge Crease / "
                               "Vertex Crease = 0)")

    # drop loose vertices / wire edges
    used = sorted({i for p in polys for i in p})
    if len(used) != len(verts):
        print(f"[export_cage] warning: {len(verts) - len(used)} loose vertices dropped")
    remap = {old: new for new, old in enumerate(used)}
    verts = [verts[i] for i in used]
    polys = [[remap[i] for i in p] for p in polys]
    if any(len(p) < 3 for p in polys):
        raise RuntimeError("degenerate polygon (< 3 vertices)")

    vgroups = {}
    names = {g.index: g.name for g in obj.vertex_groups}
    for v in me.vertices:
        if v.index not in remap:
            continue
        for g in v.groups:
            if g.weight > weight_threshold:
                vgroups.setdefault(names[g.group], []).append(remap[v.index])

    fgroups = {}
    slots = obj.material_slots
    if len(slots) > 1:
        for p in me.polygons:
            s = slots[p.material_index] if p.material_index < len(slots) else None
            nm = s.name if (s is not None and s.material is not None) else f"material_{p.material_index}"
            fgroups.setdefault(nm, []).append(p.index)

    meta = {"source": "blender", "blender_version": bpy.app.version_string,
            "object": obj.name, "unit_scale_applied": scale, "world_space": bool(world)}
    sub = [m for m in obj.modifiers if m.type == "SUBSURF"]
    if sub:
        m = sub[0]
        meta["subsurf"] = {"boundary_smooth": m.boundary_smooth, "levels": m.levels,
                           "use_limit_surface": m.use_limit_surface,
                           "use_creases": m.use_creases}
        if m.boundary_smooth != "PRESERVE_CORNERS":
            print("[export_cage] note: modifier Boundary Smooth is 'All' - subdivfe "
                  "keeps single-face corners sharp ('Keep Corners'); set the modifier "
                  "to 'Keep Corners' to see the same surface in Blender.")
    others = [m.name for m in obj.modifiers if m.type != "SUBSURF"]
    if others:
        print(f"[export_cage] warning: modifiers {others} are NOT applied to the export")

    out = bpy.path.abspath(out_path)
    with open(out, "w") as fh:
        json.dump({"format": "subdivfe-cage", "version": 1, "name": obj.name,
                   "vertices": verts, "faces": polys, "vertex_groups": vgroups,
                   "face_groups": fgroups, "meta": meta}, fh)
    print(f"[export_cage] {len(verts)} vertices, {len(polys)} faces, "
          f"groups {sorted(vgroups)} / {sorted(fgroups)} -> {out}")

    pre, _ = os.path.splitext(out)
    new_ext = ".mdpa"
    out_mdpa = pre + new_ext
    with open(out_mdpa, "w") as mdpa_file:

        # section model part data
        mdpa_file.write("Begin ModelPartData\n")
        mdpa_file.write("End ModelPartData\n\n")

        # section properties
        properties_id = 0
        mdpa_file.write(f"Begin Properties {properties_id}\n")
        mdpa_file.write("End Properties\n\n")

        # section Nodes
        mdpa_file.write("Begin Nodes\n")
        node_data_lines = [f"{i}      {coords[0]}     {coords[1]}     {coords[2]}\n" for i, coords in enumerate(verts)]
        mdpa_file.writelines(node_data_lines)
        mdpa_file.write("End Nodes\n\n")

        # section conditions/elements
        tria = "SurfaceCondition3D3N"
        quad = "SurfaceCondition3D4N"

        tria_faces = []
        quad_faces = []

        cond_counter = 1

        for face in polys:
            if len(face) == 3:
                tria_faces.append(face)
            elif len(face) == 4:
                quad_faces.append(face)
            else:
                raise RuntimeError(f"N-gon encountered with {len(face)} nodes, which is not supported yet.")

        mdpa_file.write(f"Begin Conditions {tria}\n")
        cond_tria_data_lines = [f"{cond_counter + i}  {properties_id}  {nodes[0]} {nodes[1]} {nodes[2]}\n" for i, nodes in enumerate(tria_faces)]
        mdpa_file.writelines(cond_tria_data_lines)
        mdpa_file.write(f"End Conditions // {tria}\n\n")

        mdpa_file.write(f"Begin Conditions {quad}\n")
        cond_counter += len(tria_faces)
        cond_quad_data_lines = [f"{cond_counter + i}  {properties_id}  {nodes[0]} {nodes[1]} {nodes[2]} {nodes[3]}\n" for i, nodes in enumerate(quad_faces)]
        mdpa_file.writelines(cond_quad_data_lines)
        mdpa_file.write(f"End Conditions // {quad}\n\n")

        print(f"Exported mdpa file with {len(verts)} nodes and {len(polys)} conditions to -> {out_mdpa}")

    return out


if __name__ == "__main__":
    a = _parse()
    obj = bpy.data.objects[a.object] if a.object else bpy.context.active_object
    export_cage(obj, a.out or OUT_PATH, a.weight_threshold,
                world=APPLY_WORLD_MATRIX and not a.no_world,
                unit_scale=APPLY_UNIT_SCALE and not a.no_unit_scale)
