# 04 Bike frame: a larger shell, selections with cylinders

The tube skin of a bike frame as a shell model. The supports and loads sit at the axles, the steering tube
and the seat post, and are selected with cylinders along the tube axes.

```
python mesh_from_blender.py bici_frame --type shell --h-ratio 0.2 --submodelparts examples/04_bike_frame/submodelparts_fem.json --submodelparts-cage examples/04_bike_frame/submodelparts_cage.json
```

## The model

* `blender/bici_frame.blend`: the cage `Cage` with 204 control points and 214 faces, about 4 × 35 × 18 in
  size (y from -38 to -3, z from 1 to 19). It is open (4 boundary edges), so it can only be meshed as a shell.
* `--h-ratio 0.2`: FE edges of 0.2 × the median cage edge (1.29), about 0.27. The default 0.1 gives 37k nodes
  instead of 9k.

## The configs

[`submodelparts_fem.json`](submodelparts_fem.json) defines for each place a support and (except the bottom of
the steering tube and the rear wheel) a load, with the same cylinder:

```json
{"name": "DISPLACEMENT_FIXED_AXLE_LEFT",
 "select": {"cylinder": {"point": [0.0, -21.909, 2.2555], "axis": [-1.0, 0.0, 0.0], "radius": 0.7,
                         "on_surface": false, "axial_range": [-10, 0]}}}
```

* `point` and `axis` define the cylinder axis, `radius` its radius. `on_surface: false` selects everything
  inside, not only nodes on the cylinder surface.
* `axial_range` limits it along the axis: the distance from `point`, positive in the direction of `axis` (which
  need not have unit length). `[-10, 0]` and `[0, 10]` split the axle into a left and a right part.
* The `SURFACELOAD_*` SubModelParts get `SurfaceLoadCondition3D3N` on the selected triangles.

Supports and loads at the same place are meant for different load cases: choose in the Kratos project
parameters which ones to use together.

[`submodelparts_cage.json`](submodelparts_cage.json) selects the control points of the supports. They lie
outside the surface, so the cylinders at the steering tube and the seat post have a radius of 1.5 instead of
0.9.

## Result

In `models/bici_frame_shell/`: 8999 nodes, 18000 triangles, smallest angle 19.5°.

```
SubModelPart                                   FE nodes  conditions  cage nodes  influence
DISPLACEMENT_FIXED_REAR_WHEEL                        54           0           2
DISPLACEMENT_FIXED_AXLE_LEFT                         82           0          10
DISPLACEMENT_FIXED_AXLE_RIGHT                        83           0          10
DISPLACEMENT_FIXED_STEERING_TUBE_TOP                 43           0          12
DISPLACEMENT_FIXED_STEERING_TUBE_BOTTOM              33           0          12
DISPLACEMENT_FIXED_SEATPOST                          37           0          12
SURFACELOAD_AXLE_LEFT                                82         135           0
SURFACELOAD_AXLE_RIGHT                               83         137           0
SURFACELOAD_STEERING_TUBE_TOP                        43          42           0
SURFACELOAD_SEATPOST                                 37          37           0
```

## The warning about inverted elements

The run prints

```
[fe] warning: 14 elements are inverted w.r.t. the limit surface normal
```

All of them are at the two ends of the steering tube (z ≈ 14 and z ≈ 18.5), where the surface turns around a
rim with a radius of only about 0.15. Elements of size 0.27 cut across this rim, so their normal differs by
more than 90° from the surface normal at their center. The mesh itself is fine: every element has the same
orientation as its neighbours. A finer mesh reduces the number (3 with the default `--h-ratio 0.1`); to remove
them, make the rim less sharp in the cage or mesh finer.
