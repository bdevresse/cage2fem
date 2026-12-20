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
the optimization loop is `P`, `Pᵀ,` and Kratos.

## Install / requirements (see requirements.txt)
* required: Python ≥ 3.9, `numpy`, `scipy`
* optional: `pymeshlab` (automated remeshing), `meshio` (more mesh formats), `tetgen` (solid meshes), `pytest`
* Blender for the cage scripts (tested with version 4.5)
* tests: `python -m pytest tests` (the full-workflow tests are skipped if Blender is not found)

## Quick start

```
python mesh_from_blender.py t_joint_FIX_LOAD_BOUND --type shell
python mesh_from_blender.py path/to/model.blend --type solid --h-ratio 0.1
```
This runs all the steps of the [workflow](#workflow) below and adds the SubModelParts, without a setup script per model.
A name without a path is looked up in `blender/`. The objects in the Blender file are recognized by their name:

| Blender object | Result |
|---|---|
| `Cage` | control polygon |
| `FIX_<name>` (closed volume) | SubModelPart `DISPLACEMENT_FIXED_<name>`: all nodes inside |
| `LOAD_<name>` (closed volume) | SubModelPart `SURFACELOAD_<name>`: `SurfaceLoadCondition3D3N` on all surface triangles inside |
| `BOUND_<name>` (any surface) | its own mdpa, e.g. for design space limits; normals must point to the allowed side |

For example, place a cylinder over an axle and name it `FIX_AXLE`. Modifiers of these objects are applied, also if they are hidden.

> [!IMPORTANT]
> Add these objects in **Object Mode**. In Edit Mode, Blender adds them to the cage mesh instead.

Output in `models/<blend name>_<type>/`:
* `<blend name>_shell.mdpa` or `<blend name>_solid.mdpa`: FE mesh with SubModelParts.
  A solid also has `Solid` (all elements) and `Skin` (surface nodes and `SurfaceCondition3D3N`). Its surface nodes come first,
  so node id *i+1* ↔ row *i* of `P` also holds here. `FIX_` volumes also select nodes inside the material.
  Tets with all four nodes on the surface are split with an inner node. Otherwise a flat one could invert when the
  surface moves in an optimization, and mesh motion could not prevent it.
* `<blend name>_cage.mdpa`: control polygon with the same SubModelParts. They contain the control points whose limit position is inside
  the volume. `DISPLACEMENT_FIXED_<name>_INFLUENCE` contains every control point that moves at least one of the fixed FE nodes.
* `<blend name>_bound_<name>.mdpa`: one for each `BOUND_` object.
* `aux/`: `P.npz`, `report.json` (mesh quality) and meshes for viewing.

Useful options: `--h-ratio` or `--h` (element size), `--uniform LEVEL` (no remeshing), `--tet-size` (coarser or finer inside),
`--blender` (path to Blender). See `python mesh_from_blender.py --help` for all of them.

### Ways to create SubModelParts, with examples

| | How | Example |
|---|---|---|
| **A** | Named objects in Blender, as above | `blender/t_joint_FIX_LOAD_BOUND.blend` |
| **B** | By coordinates, with `--submodelparts` and `--submodelparts-cage` | `blender/t_joint.blend` and `examples/kratos_setup/t_joint_model/t_joint_submodelparts_*.json` |
| **C** | `full_workflow.sh` with a Python setup script per model (shell only) | `examples/kratos_setup/*_model/*_mdpa_setup.py` |

**A** (use `--type solid` for a solid):
```
python mesh_from_blender.py t_joint_FIX_LOAD_BOUND --type shell
```
**B** (the same config works for `--type solid`):
```
python mesh_from_blender.py t_joint --type shell \
    --submodelparts examples/kratos_setup/t_joint_model/t_joint_submodelparts_fem.json \
    --submodelparts-cage examples/kratos_setup/t_joint_model/t_joint_submodelparts_cage.json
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
  The full format is described at the top of `examples/kratos_setup/mdpa_submodelparts.py`.
* B also covers what A cannot do, such as point and line loads or planes. A and B can be combined, as long as the names differ.
* To add SubModelParts to an existing mdpa without meshing again, run `mdpa_submodelparts.py model.mdpa -c config.json`.

## Workflow

> [!NOTE]
> The steps below can also be run one by one. A template is available in the shell script `full_workflow.sh` and can be run from the terminal.
> You may create your own workflow by creating a copy first: `cp full_workflow.sh my_workflow.sh`

### 1. Modeling the cage in Blender (v4.5 supported)
* Manifold polygon mesh, **open or closed**, triangles and quads supported by Kratos, n-gons not yet.
  **Face orientation (normals) = shell normal.** Apply object transforms (Ctrl-A) or keep
  `APPLY_WORLD_MATRIX`; the export multiplies by the scene unit scale (SI meters).
* Subdivision Surface modifier settings: Catmull-Clark, *Use Limit Surface* on, **Boundary Smooth =
  Keep Corners** (a boundary vertex with one face is a sharp corner, boundaries are smooth
  cubic B-spline curves), **no creases** (creases are not supported for now).
  
[//]: # (Vertex groups → FE **node groups** \(supports, point loads\). A node belongs to a group if it
  lies on a *boundary cage edge whose both end vertices are in the group*, is snapped to a
  group vertex, or \(isolated group vertices\) is the node nearest to its limit position.)
[//]: # (Material slots \(more than one\) → FE **element groups** \(load regions, thickness zones\).)
* Export: open `blender/export_cage.py` in the Scripting workspace (cage object should be active) and
  run it, or run it from the terminal
  ```
  blender -b model.blend -P blender/export_cage.py -- --object Cage --out cage.json
  ```
  **NOTE**: `Cage`is the name of the object.
* You can visualize the exported cages in Blender: `blender/import_cage.py`.
* Pure-Python cages without Blender can also be generated from `subdivfe.shapes` (have a look at the examples plate, hypar, barrel vault, cube
  sphere, torus, icosahedron, L-plate, plate with hole …); `python scripts/make_test_cages.py cages/`.

  
### 2. Validation against Blender's OpenSubdiv
```
blender -b -P blender/limit_reference.py -- cage.json --level 3 --out bl.json
python scripts/check_against_blender.py cage.json bl.json      # expects MATCH
```
Blender evaluates with the limit-surface option, so its level-L vertices are the dyadic limit
points that `UniformMesh(level=L)` produces. This is the check for boundary/corner
conventions. It performs a quality assessment and evaluates the FE positions relative to the limit surface.

### 3. Build the FE model (`model.mdpa`)
```
python scripts/build_fe_model.py cage.json out/ --mode uniform --level 3          # A
python scripts/build_fe_model.py cage.json out/ --mode remesh  --h-ratio 0.5      # B (pymeshlab)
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

> [!NOTE]
> **Mesh vs cage resolution.**
> `P` must have full column rank, otherwise some cage modes do not move the FE mesh (zero gradient, singular Hessian). In `report.json`, or in the console report, check out
σ_min(P), the condition number and "weak" cage vertices. A typical safe ratio is FE edge ≲ ½
cage edge to ensure a fine enough FE discretization. <!-- Gradients `Pᵀ g_fem` are exact discrete chain-rule sums, mesh-independent up to
discretization error; no area weighting is needed. -->

### 4. mdpa / Kratos
* Element name via `--element` (`ShellThinElement3D3N` default; `ShellThick…`, `…Corotational…`
  are accepted). Property id 1; `--thickness/--young/--poisson/--density` write them into
  `Begin Properties 1` (material models normally live in `StructuralMaterials.json`).
* Node id *i+1* ↔ row *i* of `P`. SubModelParts: `boundary`, one per cage vertex group (nodes)
  and per face group (elements + their nodes). Names are sanitised to `[A-Za-z0-9_]`.
* To generate SubModelParts manually, use `mdpa_submodelparts.py` in `examples/kratos_setup/`.
  **Note:** when running `full_workflow.sh` make sure the folder and python script exist with the correct naming convention:
  ```
  <blender_file_name>_model/<blender_file_name>_mdpa_setup.py
  ```
  See the template file `mdpa_setup_template.py` and existing examples. For usage instructions see `mdpa_submodelparts.py`

<!--### 5. The loop
```python
from subdivfe.optimize import CageMapper, optimize_cage, SubprocessEvaluator
mapper = CageMapper.load("out/")                       # P, V0, tris, groups
X = mapper.fem_coordinates(V)                          # (n,3)  = P @ V
g_cage = mapper.pull_back(g_fem)                       # Pᵀ g_fem
mapper.check_gradient(my_evaluate, V=V_probe)          # FD check of analysis + mapping
V, res, hist = optimize_cage(mapper, cage, my_evaluate, laplacian_weight=1e-6,
                             move_limit=0.2, out_dir="iters/")   # L-BFGS-B, cage_iter_XXXX.json
```
* `my_evaluate(X_fem) -> (J, g_fem)`. For Kratos either use `SubprocessEvaluator` (rewrites
  `model.mdpa`, runs your script, reads `response.json`; see `examples/kratos_response_dump.py`)
  or in-process `subdivfe.kratos_io.set_coordinates / read_nodal_vector / selfcheck`.
* The mesh never changes in the loop (node numbering is fixed). If mesh quality degrades after
  large shape changes: export the current cage, rebuild with `build_fe_model.py` (new `P`,
  same design variables, optimiser state stays valid).
* `femodel.refine_cage_design(model)` refines the *cage* one Catmull–Clark step while keeping
  the FE mesh: nested design spaces, `P_fine·R = P`, `V_fine = R·V` (coarse-to-fine design).
* A small cage Laplacian regulariser (`laplacian_weight`) damps cage-vertex oscillations that
  the smoothing map barely shows to the analysis.
* `examples/toy_optimization.py`: complete loop with a stand-in analysis.-->

<!--## Package map
`cage` (topology, JSON) · `refine` (CC as sparse operator, limit stencils) · `uniform`
(global refinement, param tracking) · `localmesh` / `limit` (exact evaluation at any
(face,s,u,v), derivatives, `assemble` → P) · `dense` / `locate` (dense limit mesh, closest
point, Newton) · `femodel` (build, groups, conditioning, multilevel) · `mdpa` · `meshing` ·
`meshio_simple` · `optimize` · `kratos_io` · `shapes`.

Location convention: quad face → `s = 0`, (u,v) over the whole quad (u from vertex 0→1, v from
0→3); n-gon (n≠4) → `s = k` is the sub-quad at corner k after one CC step.-->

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
> * linear triangles and tetrahedra only in the FE mesh
> * solid meshes only for closed cages

<!--## Verification status
Tested here (numpy/scipy only, 105 tests): refinement operator, limit evaluator (affine
reproduction, bilinear single quad, vertex stencil vs recursion, continuity across faces
incl. n-gon sub-quads, nested identity, derivatives vs FD, irregular boundaries), node
location/projection/snapping/orientation/groups, mdpa round trip, IO, gradient chain,
optimisation loop, CLI.
**Not run here (no Blender / PyMeshLab / Kratos in the sandbox):** the Blender scripts, the
PyMeshLab wrapper, `kratos_io.py`, loading the mdpa in Kratos. Written against the documented
APIs; run `check_against_blender.py` and `kratos_io.selfcheck` first.-->
