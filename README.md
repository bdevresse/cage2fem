# Cage2FEM
Automated pipeline for converting Blender subdivision control cages into finite element meshes on limit surfaces, with Kratos Multiphysics MDPA export and automated SubModelPart generation for boundary conditions and loading.

Two kinds of FE mesh can be generated:
* **shell**: triangles with `ShellThinElement3D3N` (`ShellThick…`, `…Corotational…` are also accepted)
* **solid**: tetrahedra with `SmallDisplacementElement3D4N` that fit the surface mesh exactly (closed cages only)

This setup is for performing shape optimization with the control points as design variables, and the FEM model for analysis.
The FE mesh lives on the limit surface and is tied to the cage by one sparse matrix

```
x_fem = P · x_cage          g_cage = Pᵀ · g_fem        (g_fem = Kratos SHAPE_SENSITIVITY)
```

Row *i* of `P` holds the local-support subdivision basis functions of the cage
evaluated at FE node *i* (16 entries on regular patches, a 1–2 ring around
extraordinary vertices and boundaries). Blender and MeshLab are only pre-processing;
the optimization loop is `P`, `Pᵀ` and Kratos.

## Install / requirements (see requirements.txt)
* required: Python ≥ 3.9, `numpy`, `scipy`, `pymeshlab` (remeshing)
* optional: `tetgen` (solid meshes), `meshio` (more mesh formats), `pytest`
* Blender for `.blend` files (tested with version 4.5). Cages in `.json` need no Blender.
* tests: `python -m pytest tests` (a few minutes; the tests with Blender are skipped if Blender is not found)

```
pip install -r requirements.txt
```

## Quick start

```
python mesh_from_blender.py t_joint_FIX_LOAD_BOUND --type shell
python mesh_from_blender.py path/to/model.blend --type solid --h-ratio 0.1
python mesh_from_blender.py hypar --type shell
```
This runs all the steps of the [workflow](#the-workflow-step-by-step) and adds the SubModelParts, without a setup
script per model. The input is a `.blend` file or a cage `.json`; a name without a path is looked up in
`blender/` and in `examples/05_python_cages/cages/`.

## Examples

Running examples, each with a README that explains the input, the command and the result:

| Example | Shows |
|---|---|
| [01_t_joint_shell](examples/01_t_joint_shell/README.md) | Supports, loads and a design-space bound as named objects in Blender |
| [02_t_joint_solid](examples/02_t_joint_solid/README.md) | A tetrahedral solid from the same cage |
| [03_t_joint_config](examples/03_t_joint_config/README.md) | Supports and loads by coordinates, with JSON configs |
| [04_bike_frame](examples/04_bike_frame/README.md) | A larger open shell, selections with cylinders |
| [05_python_cages](examples/05_python_cages/README.md) | Nine cages made in Python, no Blender; vertex groups; point, line and surface loads |

See [examples/README.md](examples/README.md) for the output files and how to adapt an example to your model.

## Input

### Blender file

The objects in the Blender file are recognized by their name:

| Blender object | Result |
|---|---|
| `Cage` | control polygon |
| `FIX_<name>` (closed volume) | SubModelPart `DISPLACEMENT_FIXED_<name>`: all nodes inside |
| `LOAD_<name>` (closed volume) | SubModelPart `SURFACELOAD_<name>`: `SurfaceLoadCondition3D3N` on all surface triangles inside |
| `BOUND_<name>` (any surface) | its own mdpa, e.g. for design space limits; normals must point to the allowed side |

For example, place a cylinder over an axle and name it `FIX_AXLE`. Modifiers of these objects are applied, also if they are hidden.

> [!IMPORTANT]
> Add these objects in **Object Mode**. In Edit Mode, Blender adds them to the cage mesh instead.

Modeling the cage (Blender 4.5):
* Manifold polygon mesh, **open or closed**, triangles and quads (n-gons are not supported by the mdpa output).
  **Face orientation (normals) = shell normal.** Apply object transforms (Ctrl-A); the export multiplies by
  the scene unit scale (SI meters).
* Subdivision Surface modifier settings: Catmull-Clark, *Use Limit Surface* on, **Boundary Smooth =
  Keep Corners** (a boundary vertex with one face is a sharp corner, boundaries are smooth
  cubic B-spline curves), **no creases** (creases are not supported for now).

### Cage as JSON

A cage `.json` (format `subdivfe-cage`) holds the vertices, the faces and optional vertex and face groups. It is
written by `blender/export_cage.py`, by `Cage.save()`, or for the built-in shapes of `subdivfe.shapes` (plate,
hypar, barrel vault, cube sphere, torus, icosahedron, L-plate, plate with hole, …) by
`python scripts/make_test_cages.py`. It has no `FIX_`/`LOAD_`/`BOUND_` objects; vertex groups become node
SubModelParts, face groups element SubModelParts. See [05_python_cages](examples/05_python_cages/README.md).

### SubModelParts by coordinates

`--submodelparts` (FE mesh) and `--submodelparts-cage` (control polygon) take a JSON config:

```
python mesh_from_blender.py t_joint --type shell \
    --submodelparts examples/03_t_joint_config/submodelparts_fem.json \
    --submodelparts-cage examples/03_t_joint_config/submodelparts_cage.json
```
* The control polygon has its own config, because its points lie outside the surface and often need a larger selection.
* A config lists one entry per SubModelPart. `select` can be a `box`, `plane`, `sphere`, `cylinder` and more, also combined:
  ```json
  {"submodelparts": [
    {"name": "DISPLACEMENT_FIXED_Left",
     "select": {"box": {"min": [-4.1, null, null], "max": [-3.6, null, null]}}},
    {"name": "SURFACELOAD_Pressure", "entities": "conditions", "properties_id": 1,
     "condition": "SurfaceLoadCondition3D3N",
     "select": {"box": {"min": [null, null, 3.4], "max": [null, null, 3.8]}}}
  ]}
  ```
  The full format is described at the top of [`scripts/mdpa_submodelparts.py`](scripts/mdpa_submodelparts.py).
* Configs also cover what named objects cannot do, such as point and line loads or exact planes. Both can be
  combined, as long as the names differ.
* To add SubModelParts to an existing mdpa without meshing again, run
  `python scripts/mdpa_submodelparts.py model.mdpa -c config.json`.

## Output

In `models/<name>_<type>/`:
* `<name>_shell.mdpa` or `<name>_solid.mdpa`: FE mesh with SubModelParts.
  A solid also has `Solid` (all elements) and `Skin` (surface nodes and `SurfaceCondition3D3N`). Its surface nodes come first,
  so node id *i+1* ↔ row *i* of `P` also holds here. `FIX_` volumes also select nodes inside the material.
  Tets with all four nodes on the surface are split with an inner node. Otherwise a flat one could invert when the
  surface moves in an optimization, and mesh motion could not prevent it.
* `<name>_cage.mdpa`: control polygon with the same SubModelParts. They contain the control points whose limit position is inside
  the volume. `DISPLACEMENT_FIXED_<name>_INFLUENCE` contains every control point that moves at least one of the fixed FE nodes.
* `<name>_bound_<name>.mdpa`: one for each `BOUND_` object.
* `aux/`: `P.npz`, `report.json` (mesh quality) and meshes for viewing.

Useful options: `--h-ratio` or `--h` (element size), `--uniform LEVEL` (no remeshing), `--tet-size` (coarser or finer inside),
`--element`, `--blender` (path to Blender). See `python mesh_from_blender.py --help` for all of them.

> [!NOTE]
> **Mesh vs cage resolution.**
> `P` must have full column rank, otherwise some cage modes do not move the FE mesh (zero gradient, singular
> Hessian). In `report.json`, or in the console report, check σ_min(P), the condition number and "weak" cage
> vertices. A typical safe ratio is FE edge ≲ ½ cage edge to ensure a fine enough FE discretization.

## The workflow step by step

`mesh_from_blender.py` runs these steps in one go. [`full_workflow.sh`](full_workflow.sh) runs them one by one
for a shell (settings at its top; make a copy first: `cp full_workflow.sh my_workflow.sh`), e.g. to use another
mesher.

### 1. Export the cage from Blender
```
blender -b model.blend -P blender/export_cage.py -- --object Cage --out cage.json
```
Writes `cage.json` and `cage.mdpa` (control polygon). `Cage` is the name of the object. The script can also be
run in Blender's Scripting workspace with the cage object active. To look at a cage `.json` in Blender:
`blender/import_cage.py`.

### 2. Validation against Blender's OpenSubdiv
```
blender -b -P blender/limit_reference.py -- cage.json --level 3 --out bl.json
python scripts/check_against_blender.py cage.json bl.json      # expects MATCH
```
Blender evaluates with the limit-surface option, so its level-L vertices are the dyadic limit
points that `UniformMesh(level=L)` produces. This is the check for boundary/corner
conventions. It performs a quality assessment and evaluates the FE positions relative to the limit surface.

### 3. Build the FE mesh
```
python scripts/build_fe_model.py cage.json out/ --mode uniform --level 3          # A
python scripts/build_fe_model.py cage.json out/ --mode remesh  --h-ratio 0.1      # B (pymeshlab)
python scripts/build_fe_model.py cage.json out/ --mode export-dense               # B by hand
python scripts/build_fe_model.py cage.json out/ --mode from-mesh --mesh remeshed.obj
```
* **A `uniform`** – cage is refined uniformly `--level` times, and vertices are at exact limit positions, then each quad is
  split along its shorter diagonal. No remesher; element size follows the cage (needs a
  reasonably uniform cage). Nodes sit at dyadic parameters, so `P = L·S` (global sparse
  refinement/limit operators) (*reference for tests*).
* **B `remesh` / `from-mesh`** – the dense limit surface (`--dense-level`, default 4) is remeshed.
  Every remeshed node is tied back to the cage: the parametric coordinates (u,v) are evaluated for its closest point on the limit surface → the new mesh is fitted to the limit points (Gauss–Newton polish) through exact limit evaluation of (u,v); **the resulting node positions in the mdpa are `P·V`, and thus exactly on the limit surface**.
* Any other mesher (Gmsh size fields, CGAL, Mmg, Instant Meshes/QuadriFlow+triangulation) works through `from-mesh`.

Outputs: `model.mdpa`, `P.npz`, `fe_topology.npz`, `fe_meta.json`, `cage.json`, `fe_mesh.obj`, `report.json` (element quality, projection distances, conditioning of `P`).
Element name via `--element` (`ShellThinElement3D3N` default); `--thickness/--young/--poisson/--density` write
them into `Begin Properties 1` (material models normally live in `StructuralMaterials.json`). Node id *i+1* ↔
row *i* of `P`. SubModelParts: `boundary`, one per cage vertex group (nodes) and per face group (elements +
their nodes). Names are sanitised to `[A-Za-z0-9_]`.

### 4. Add the SubModelParts
```
python scripts/mdpa_submodelparts.py out/model.mdpa -c submodelparts_fem.json -o model_shell.mdpa
python scripts/mdpa_submodelparts.py cage.mdpa -c submodelparts_cage.json -o model_cage.mdpa
```
`python scripts/mdpa_submodelparts.py model.mdpa --info` shows the bounding box and the existing SubModelParts.

## Mathematical notes
* Regular patches (interior, boundary, corner) are bicubic B-splines; boundary rows use ghost
  points `2p₁−p₂`, which reproduces the Catmull–Clark boundary rules exactly.
* Extraordinary vertices: recursive isolation by local subdivision (sparse algebra only);
  exactly-at-vertex points use the closed-form limit stencil `(n²v+4Σe+Σd)/(n(n+5))`;
  depth cap 26 (error ~1e-8·edge).
> [!Note]
> Limitations:
> * no creases/semi-sharp edges
> * no smooth corners (corners are sharp)
> * cages may only contain triangular and quadrilateral faces (Kratos does not support higher n-gons)
> * linear triangles and tetrahedra only in the FE mesh
> * solid meshes only for closed cages
