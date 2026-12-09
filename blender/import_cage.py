"""Create (or update) a Blender cage object from subdivfe JSON, e.g. to look at
test cages or at the cages produced during optimisation.

Blender 4.5.   Scripting workspace: edit PATHS below and Run Script, or

    blender -P import_cage.py -- cage.json [more_iterates.json ...] [--name Cage] [--levels 2]

* The first file creates the object (vertex groups from node groups, material slots
  from face groups) with a Subdivision Surface modifier configured like subdivfe
  (Catmull-Clark, limit surface, Keep Corners, no creases).
* Further files become shape keys 'iter_000', 'iter_001', ... (same topology), so the
  optimisation history can be scrubbed / animated with the shape-key sliders.
* If an object with that name already exists and has the same vertex count only its
  vertex positions are replaced.
The scene unit scale is NOT undone: coordinates are used as stored (SI metres).
"""
import json
import sys

import bpy

PATHS = []                       # used when run from the UI, e.g. ["//cage.json"]
NAME = "Cage"
LEVELS = 2


def _load(path):
    with open(bpy.path.abspath(path)) as fh:
        d = json.load(fh)
    if d.get("format") != "subdivfe-cage":
        raise RuntimeError(f"{path}: not a subdivfe cage file")
    return d


def _flat(vertices):
    return [c for v in vertices for c in v]


def make_cage_object(d, name=NAME, levels=LEVELS):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in d["vertices"]], [], [tuple(f) for f in d["faces"]])
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    for gname, idx in d.get("vertex_groups", {}).items():
        vg = obj.vertex_groups.new(name=gname)
        vg.add(list(idx), 1.0, "REPLACE")
    for gname, fidx in d.get("face_groups", {}).items():
        mat = bpy.data.materials.get(gname) or bpy.data.materials.new(gname)
        me.materials.append(mat)
        slot = len(me.materials) - 1
        for fi in fidx:
            me.polygons[fi].material_index = slot
    mod = obj.modifiers.new("SubdivFE_limit", "SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = levels
    mod.render_levels = levels
    mod.quality = 10
    mod.use_limit_surface = True
    mod.boundary_smooth = "PRESERVE_CORNERS"
    mod.use_creases = False
    obj.show_wire = True
    return obj


def update_positions(obj, vertices):
    me = obj.data
    if len(me.vertices) != len(vertices):
        raise RuntimeError("vertex count differs; cannot update in place")
    me.vertices.foreach_set("co", _flat(vertices))
    me.update()


def add_shape_key(obj, vertices, name):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk = obj.shape_key_add(name=name, from_mix=False)
    sk.data.foreach_set("co", _flat(vertices))
    return sk


def run(paths, name=NAME, levels=LEVELS):
    d0 = _load(paths[0])
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type == "MESH" and len(obj.data.vertices) == len(d0["vertices"]):
        update_positions(obj, d0["vertices"])
    else:
        obj = make_cage_object(d0, name, levels)
    for k, p in enumerate(paths[1:]):
        add_shape_key(obj, _load(p)["vertices"], f"iter_{k:03d}")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    print(f"[import_cage] {obj.name}: {len(obj.data.vertices)} vertices, "
          f"{len(paths) - 1} shape keys")
    return obj


if __name__ == "__main__":
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1:]
        nm, lv, files = NAME, LEVELS, []
        i = 0
        while i < len(args):
            if args[i] == "--name":
                nm = args[i + 1]; i += 2
            elif args[i] == "--levels":
                lv = int(args[i + 1]); i += 2
            else:
                files.append(args[i]); i += 1
        run(files, nm, lv)
    elif PATHS:
        run(PATHS)
