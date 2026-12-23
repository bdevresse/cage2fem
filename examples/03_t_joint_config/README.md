# 03 T-joint by coordinates: SubModelParts from JSON configs

The same T-joint as [01](../01_t_joint_shell/README.md), but `blender/t_joint.blend` has only the cage. The
SubModelParts are selected by coordinates, with one config for the FE mesh and one for the control polygon.

```
python mesh_from_blender.py t_joint --type shell --submodelparts examples/03_t_joint_config/submodelparts_fem.json --submodelparts-cage examples/03_t_joint_config/submodelparts_cage.json
```

The same configs work with `--type solid`.

## The configs

[`submodelparts_fem.json`](submodelparts_fem.json):

```json
{
  "tolerance": 1e-3,
  "submodelparts": [
    {"name": "DISPLACEMENT_FIXED_Left",
     "select": {"box": {"min": [-4.1, null, null], "max": [-3.6, null, null]}}},
    {"name": "DISPLACEMENT_FIXED_Right",
     "select": {"box": {"min": [3.6, null, null], "max": [4.1, null, null]}}},
    {"name": "SURFACELOAD_Pressure", "entities": "conditions", "properties_id": 1,
     "condition": "SurfaceLoadCondition3D3N",
     "select": {"box": {"min": [null, null, 3.4], "max": [null, null, 3.8]}}}
  ]
}
```

* `null` leaves a box unbounded in that direction: the first box is the slice `-4.1 ≤ x ≤ -3.6`.
* Without `entities`, a SubModelPart holds nodes. With `"entities": "conditions"` it gets conditions of the
  given type on all triangles whose nodes are selected; they are created if the mesh has none.
* Other selectors: `plane`, `sphere`, `cylinder`, `node_ids`, an existing `submodelpart`, and `any`, `all`,
  `not` to combine them. See the top of [`scripts/mdpa_submodelparts.py`](../../scripts/mdpa_submodelparts.py).

[`submodelparts_cage.json`](submodelparts_cage.json) selects the control points the same way. They lie
outside the surface, so the load box reaches higher (`z ≤ 4.1`).

## Result

In `models/t_joint_shell/`: the same mesh as in 01.

```
SubModelPart                                   FE nodes  conditions  cage nodes  influence
DISPLACEMENT_FIXED_Left                             757           0          17
DISPLACEMENT_FIXED_Right                            766           0          17
SURFACELOAD_Pressure                                372         595          17
```

The FE SubModelParts are the same as with the named objects of 01. The `_INFLUENCE` parts are only created
for `FIX_` objects; with a config, select them yourself in the cage config if you need them.

## When to use configs instead of objects

* Point loads (`PointLoadCondition3D1N`) and line loads (`LineLoadCondition3D2N`) on edges, see
  [05_python_cages](../05_python_cages/README.md).
* Exact planes or coordinates from a drawing.
* Cages without Blender.

Configs and named objects can be combined, as long as the names differ. To add SubModelParts to an existing
mdpa without meshing again:

```
python scripts/mdpa_submodelparts.py models/t_joint_shell/t_joint_shell.mdpa -c my_config.json
```

The step-by-step script [`full_workflow.sh`](../../full_workflow.sh) runs this example one step at a time.
