# 05 Cages from Python: no Blender needed

Nine cages made with `subdivfe.shapes`, stored as JSON in [`cages/`](cages). `mesh_from_blender.py` reads a
cage `.json` like a `.blend` file. A name without a path is looked up in this folder.

```
python mesh_from_blender.py hypar --type shell
```

Without Blender there are no `FIX_`, `LOAD_` or `BOUND_` objects and no comparison with Blender's limit
surface (step 2 is skipped). SubModelParts come from the configs and from the vertex and face groups stored
in the cage.

## The cages

| Cage | Control points / faces | Closed | Groups in the cage | Shell nodes (default size) |
|---|---|---|---|---|
| `plate` | 35 / 24 quads | no | vertex: `left`, `right`, `bottom`, `top`; face: `west`, `east` | 2720 |
| `hypar` | 81 / 64 quads | no | vertex: `left`, `right`, `bottom`, `top`; face: `west`, `east` | 7158 |
| `vault` | 63 / 48 quads | no | vertex: `end0`, `end1` | 4378 |
| `l_plate` | 40 / 27 quads | no | – | 3085 |
| `holed_plate` | 36 / 24 quads | no | – | 2764 |
| `disk5` | 11 / 5 quads (one extraordinary vertex of valence 5) | no | vertex: `rim` | 498 |
| `dome_cube_sphere` | 56 / 54 quads | yes | – | 5858 |
| `ico` | 12 / 20 triangles | yes | – | 690 |
| `torus` | 96 / 96 quads | yes | – | 14727 |

To make them again (or to change them), see [`scripts/make_test_cages.py`](../../scripts/make_test_cages.py):

```
python scripts/make_test_cages.py
```

To look at a cage in Blender (with the Subdivision Surface modifier set up like here):

```
blender -P blender/import_cage.py -- examples/05_python_cages/cages/hypar.json
```

## Shells

```
python mesh_from_blender.py plate --type shell
python mesh_from_blender.py hypar --type shell
python mesh_from_blender.py vault --type shell
python mesh_from_blender.py l_plate --type shell
python mesh_from_blender.py holed_plate --type shell
python mesh_from_blender.py disk5 --type shell
python mesh_from_blender.py dome_cube_sphere --type shell
python mesh_from_blender.py ico --type shell
python mesh_from_blender.py torus --type shell
```

The vertex groups of a cage become node SubModelParts of the FE mesh: an FE node on a boundary edge of the
cage belongs to a group if both end vertices of the edge do. Face groups become element SubModelParts. The
SubModelPart `boundary` holds all nodes on the boundary of an open surface. These are not shown in the table at
the end of the run; `python scripts/mdpa_submodelparts.py models/hypar_shell/hypar_shell.mdpa --info` lists
them.

## Solids

The closed cages can also be meshed as solids (needs `tetgen`):

```
python mesh_from_blender.py dome_cube_sphere --type solid
python mesh_from_blender.py ico --type solid
python mesh_from_blender.py torus --type solid
```

A solid has the SubModelParts `Solid` and `Skin` (see [02_t_joint_solid](../02_t_joint_solid/README.md)) and
the vertex groups of the cage. These three cages have none, so use a config for supports and loads.

## A hyperbolic paraboloid with supports and all kinds of loads

```
python mesh_from_blender.py hypar --type shell --submodelparts examples/05_python_cages/configs/hypar_submodelparts_fem.json --submodelparts-cage examples/05_python_cages/configs/hypar_submodelparts_cage.json
```

[`configs/hypar_submodelparts_fem.json`](configs/hypar_submodelparts_fem.json) uses the vertex groups of the
cage and shows the three kinds of load conditions:

| SubModelPart | Selector | Content |
|---|---|---|
| `DISPLACEMENT_FIXED_Supports` | `{"any": [{"submodelpart": "left"}, {"submodelpart": "right"}]}` | nodes of the two supported edges |
| `SURFACELOAD_Snow` | a box without bounds: all nodes | `SurfaceLoadCondition3D3N` on every triangle |
| `LINELOAD_Top` | `{"submodelpart": "top"}` | `LineLoadCondition3D2N` on the free edge `top` |
| `POINTLOAD_Center` | a sphere with radius 0.025 around the center (2, 2, 0) | one `PointLoadCondition3D1N` |

[`configs/hypar_submodelparts_cage.json`](configs/hypar_submodelparts_cage.json) selects the control points
of the supported edges with two planes (`x = min` and `x = max`).

Result in `models/hypar_shell/`:

```
SubModelPart                                   FE nodes  conditions  cage nodes  influence
DISPLACEMENT_FIXED_Supports                         163           0          18
SURFACELOAD_Snow                                   7158       13999           0
LINELOAD_Top                                         78          77           0
POINTLOAD_Center                                      1           1           0
```

The point load sphere is fitted to this mesh: with another `--h-ratio`, check that it still selects one node.

## Your own cage

Any cage made of triangles and quads works. In Python:

```python
from subdivfe import Cage
cage = Cage(vertices, faces, vertex_groups={"support": [0, 1, 2]}, name="my_cage")
cage.save("my_cage.json")
```

then `python mesh_from_blender.py my_cage.json --type shell`. The face orientation is the shell normal.
