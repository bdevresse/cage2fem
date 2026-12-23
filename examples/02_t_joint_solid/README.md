# 02 T-joint solid: tetrahedra from the same cage

The Blender file of [01](../01_t_joint_shell/README.md), meshed as a solid. The cage is closed (the skin of a T-shaped
body), so the volume inside the limit surface can be filled with tetrahedra.

```
python mesh_from_blender.py t_joint_FIX_LOAD_BOUND --type solid
```

Needs `tetgen` (`pip install tetgen`).

## What is different from the shell

* The surface mesh is the same as for the shell (same nodes, same triangles). TetGen fills the inside and
  keeps the surface exactly. The surface nodes come first, so node id *i+1* still belongs to row *i* of `P`.
* Tetrahedra with all four nodes on the surface are split with a new inner node. A flat one could otherwise
  invert when the surface moves in a shape optimization.
* Elements: `SmallDisplacementElement3D4N` in the SubModelPart `Solid`. The SubModelPart `Skin` holds the
  surface nodes and `SurfaceCondition3D3N` on all surface triangles (for mesh motion or packaging).
* `FIX_` objects also select the nodes inside the material, not only on the surface.
* `--tet-size` sets the largest inner tet edge relative to the mean surface edge (default 1.25; larger is
  coarser inside).

## Result

In `models/t_joint_FIX_LOAD_BOUND_solid/`: 15408 nodes (11275 on the surface), 57383 tetrahedra; 12 tets were
split.

```
SubModelPart                                   FE nodes  conditions  cage nodes  influence
DISPLACEMENT_FIXED_Left                             983           0          17         33
DISPLACEMENT_FIXED_Right                            997           0          17         33
SURFACELOAD_Pressure                                372         595           8
```

The supports have more nodes than in the shell: the inner nodes of the clamped ends. Open
`aux/solid_initial.vtu` in ParaView to look at the tetrahedra (use a Clip filter).
