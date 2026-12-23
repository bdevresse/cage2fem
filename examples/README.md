# Examples

Each example is one command that turns a control cage into Kratos mdpa files: the FE mesh on the limit
surface, the control polygon, and their SubModelParts for supports and loads. Run them from the repository
folder; the results go to `models/<name>_<type>/` (not tracked by git).

| Example | Input | Shows | Needs | Time |
|---|---|---|---|---|
| [01_t_joint_shell](01_t_joint_shell/README.md) | `blender/t_joint_FIX_LOAD_BOUND.blend` | Supports, loads and a design-space bound as named objects in Blender | Blender | 15 s |
| [02_t_joint_solid](02_t_joint_solid/README.md) | the same file | A tetrahedral solid from the same cage | Blender, tetgen | 20 s |
| [03_t_joint_config](03_t_joint_config/README.md) | `blender/t_joint.blend` + JSON configs | Supports and loads by coordinates | Blender | 15 s |
| [04_bike_frame](04_bike_frame/README.md) | `blender/bici_frame.blend` + JSON configs | A larger open shell, cylinder selections | Blender | 25 s |
| [05_python_cages](05_python_cages/README.md) | `05_python_cages/cages/*.json` | Cages made in Python, no Blender; vertex groups; point, line and surface loads | – | 1–20 s each |

Times are for one run on a laptop with 16 threads.

## Before you start

* Python packages: `pip install -r requirements.txt` (`numpy`, `scipy`, `pymeshlab`; `tetgen` for solids).
* Blender 4.5 for examples 01–04. `mesh_from_blender.py` finds it in the `PATH`, in `$BLENDER` or in
  `~/Downloads/blender-*/`; otherwise pass `--blender /path/to/blender`.
* Check that everything works: `python -m pytest tests/test_examples.py` runs all commands of these READMEs
  (the Blender examples are skipped if Blender is not found).

## What a run writes

For `python mesh_from_blender.py <name> --type shell` (or `solid`), in `models/<name>_<type>/`:

| File | Content |
|---|---|
| `<name>_shell.mdpa` or `<name>_solid.mdpa` | FE mesh (`ShellThinElement3D3N` or `SmallDisplacementElement3D4N`) with the SubModelParts. Node id *i+1* belongs to row *i* of `P` |
| `<name>_cage.mdpa` | Control polygon: one node per control point (ids from 0), faces as `SurfaceCondition3D3N`/`3D4N`, with the SubModelParts of the control points |
| `<name>_bound_<object>.mdpa` | One surface per `BOUND_` object of the Blender file |
| `aux/P.npz` | The sparse map `x_fem = P · x_cage` |
| `aux/report.json` | Mesh quality, distance to the limit surface, conditioning of `P` |
| `aux/fe_surface.obj` | FE surface for viewing (Blender, ParaView, MeshLab) |
| `aux/solid_initial.vtu` | Solid only: the tetrahedra for ParaView |

At the end, the console shows a table of the SubModelParts with their number of FE nodes, load conditions,
control points, and for supports the `_INFLUENCE` control points (all control points that move a supported FE
node). Check that no SubModelPart is empty or much larger than expected.

## Using an example for your own model

* **Named objects (01, 02):** add a closed volume called `FIX_<name>` or `LOAD_<name>`, or any surface called
  `BOUND_<name>`, to your Blender file, in Object Mode. No config is needed.
* **By coordinates (03, 04, 05):** copy the JSON configs and change the selections. The format is described at
  the top of [`scripts/mdpa_submodelparts.py`](../scripts/mdpa_submodelparts.py); `python
  scripts/mdpa_submodelparts.py <file>.mdpa --info` prints the bounding box of a mesh.
* **Mesh size:** `--h-ratio` sets the FE edge length relative to the median cage edge (default 0.1), `--h` sets
  it absolutely. Selections must fit the mesh: a load band narrower than an element selects no triangle.
