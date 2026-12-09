"""Let Blender evaluate the limit surface of a cage and dump its vertices, so that
subdivfe can be validated against Blender/OpenSubdiv (scripts/check_against_blender.py).

    blender -b -P limit_reference.py -- cage.json --level 3 --out blender_limit_L3.json

The Subdivision Surface modifier is set to Catmull-Clark, 'Use Limit Surface' on,
quality 10 (highest), Keep Corners, no creases.  With limit surface on, the
vertices of the level-L mesh are limit-surface points - exactly the dyadic
points subdivfe's UniformMesh(level=L) produces.
"""
import json
import sys

import bpy


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args:
        raise SystemExit("usage: blender -b -P limit_reference.py -- cage.json "
                         "--level L --out result.json")
    cage_path, level, out = args[0], 3, "blender_limit.json"
    for i, a in enumerate(args):
        if a == "--level":
            level = int(args[i + 1])
        if a == "--out":
            out = args[i + 1]
    with open(cage_path) as fh:
        d = json.load(fh)
    me = bpy.data.meshes.new("cage")
    me.from_pydata([tuple(v) for v in d["vertices"]], [], [tuple(f) for f in d["faces"]])
    me.update()
    obj = bpy.data.objects.new("cage", me)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("subsurf", "SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = level
    mod.render_levels = level
    mod.quality = 10
    mod.use_limit_surface = True
    mod.boundary_smooth = "PRESERVE_CORNERS"
    mod.use_creases = False
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    em = ev.to_mesh()
    verts = [[v.co.x, v.co.y, v.co.z] for v in em.vertices]
    ev.to_mesh_clear()
    with open(out, "w") as fh:
        json.dump({"level": level, "blender_version": bpy.app.version_string,
                   "vertices": verts}, fh)
    print(f"[limit_reference] level {level}: {len(verts)} vertices -> {out}")


main()
