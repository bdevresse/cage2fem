# 01 T-joint shell: supports and loads as Blender objects

A T-joint, clamped at both ends of the main arm and loaded on the top of the branch. The supports, the
load and a floor are objects in the Blender file, recognized by their names. Nothing else needs to be set up.

```
python mesh_from_blender.py t_joint_FIX_LOAD_BOUND --type shell
```

## The Blender file

`blender/t_joint_FIX_LOAD_BOUND.blend` contains:

| Object | Kind | Result |
|---|---|---|
| `Cage` | closed polygon mesh, the skin of a T-shaped body; Subdivision Surface modifier | control polygon, 170 control points |
| `FIX_Left`, `FIX_Right` | boxes around the tube ends (−4.1 ≤ x ≤ −3.6 and 3.6 ≤ x ≤ 4.1) | `DISPLACEMENT_FIXED_Left`, `DISPLACEMENT_FIXED_Right`: all FE nodes inside |
| `LOAD_Pressure` | box around the top of the branch (3.4 ≤ z ≤ 3.8) | `SURFACELOAD_Pressure`: `SurfaceLoadCondition3D3N` on all triangles inside |
| `BOUND_Floor` | thin box below the joint (−1.6 ≤ z ≤ −1.4); its top face points up, to the side where the design may be | `t_joint_FIX_LOAD_BOUND_bound_Floor.mdpa`, e.g. for a packaging constraint |

Open the file in Blender to see them. Objects must be added in Object Mode (in Edit Mode they become part of
the cage).

## What it does

1. Exports the cage and the named objects from Blender.
2. Compares the limit surface with Blender's own (prints `MATCH`).
3. Remeshes the limit surface (edge length 0.1 × median cage edge) and ties every FE node to the cage.
4. Writes the mdpa files and selects the SubModelParts.

## Result

In `models/t_joint_FIX_LOAD_BOUND_shell/`: 11275 nodes, 22546 triangles, smallest angle 27.9°.

```
SubModelPart                                   FE nodes  conditions  cage nodes  influence
DISPLACEMENT_FIXED_Left                             757           0          17         33
DISPLACEMENT_FIXED_Right                            766           0          17         33
SURFACELOAD_Pressure                                372         595           8
```

* `cage nodes`: control points whose point on the limit surface lies inside the object. Use these to keep the
  supported part of the design fixed.
* `influence`: control points that move at least one supported FE node (`DISPLACEMENT_FIXED_Left_INFLUENCE` in
  the cage mdpa). Fixing these keeps the supported FE nodes exactly in place.

The exact numbers can differ slightly with other versions of pymeshlab.

## Variations

* Coarser or finer: `--h-ratio 0.2` or `--h 0.05`.
* No remeshing, the cage refined uniformly: `--uniform 3`.
* Another shell element: `--element ShellThickElement3D3N`.
* The same model as a solid: [02_t_joint_solid](../02_t_joint_solid/README.md).
