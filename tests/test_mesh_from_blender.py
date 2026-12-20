"""Full run of mesh_from_blender.py on small .blend files created here.
Skipped without Blender; the solid tests also need tetgen."""
import json
import os
import shlex
import subprocess

import numpy as np
import pytest

import mesh_from_blender as mfb
from mdpa_submodelparts import Mdpa

try:
    BLENDER = mfb.find_blender(None)
except mfb.WorkflowError:
    BLENDER = None
pytestmark = pytest.mark.skipif(BLENDER is None, reason="Blender not found")

# 2x2x2 cage around the origin (subdivided cube), FIX_ at the bottom, LOAD_ at the top
MAKE_BLEND = """
import bpy, sys
out, open_cage, open_fix = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)

def box(name, size, z, cuts=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, z))
    o = bpy.context.object
    o.name, o.scale = name, size
    if cuts:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.subdivide(number_cuts=cuts)
        bpy.ops.object.mode_set(mode="OBJECT")
    return o

def open_up(o):
    me = o.data
    faces = [tuple(p.vertices) for p in me.polygons][1:]
    verts = [tuple(v.co) for v in me.vertices]
    me.clear_geometry()
    me.from_pydata(verts, [], faces)

cage = box("Cage", (2, 2, 2), 0, cuts=2)
fix = box("FIX_bottom", (3, 3, 1), -1.1)
box("LOAD_top", (3, 3, 1), 1.1)
limit = box("BOUND_floor", (4, 4, 0.5), -2)
limit.modifiers.new("bevel", "BEVEL")       # 8 -> 24 vertices, only if modifiers are applied
limit.hide_viewport = True
box("Other", (1, 1, 1), 9)
if open_cage == "1":
    open_up(cage)
if open_fix == "1":
    open_up(fix)
bpy.ops.wm.save_as_mainfile(filepath=out)
"""


@pytest.fixture
def make_blend(tmp_path):
    def make(open_cage=False, open_fix=False):
        script, blend = tmp_path / "make.py", tmp_path / "box.blend"
        script.write_text(MAKE_BLEND)
        subprocess.run([BLENDER, "-b", "--python-exit-code", "1", "-P", str(script), "--",
                        str(blend), str(int(open_cage)), str(int(open_fix))],
                       check=True, capture_output=True)
        return str(blend)
    return make


def run(blend, out, *args):
    return mfb.main([blend, "--out", str(out), "--uniform", "2", "--blender", BLENDER, *args])


def check_parts(m):
    fix = m.submodelparts["DISPLACEMENT_FIXED_bottom"]
    z = {n: c[2] for n, c in m.nodes.items()}
    assert set(fix.nodes) == {n for n in z if z[n] <= -0.6 + 1e-9}
    load = m.submodelparts["SURFACELOAD_top"]
    assert load.conditions and all(z[n] >= 0.6 - 1e-9 for n in load.nodes)
    conds = {cid: conn for cid, _, conn in m.conditions["SurfaceLoadCondition3D3N"]}
    for cid in load.conditions:                         # outward normals
        a, b, c = (np.array(m.nodes[n]) for n in conds[cid])
        assert np.dot(np.cross(b - a, c - a), a + b + c) > 0


def test_shell(make_blend, tmp_path, capsys):
    out = tmp_path / "shell"
    assert run(make_blend(), out, "--type", "shell") == 0
    assert "ignored ['Other']" in capsys.readouterr().out
    m = Mdpa.read(out / "box_shell.mdpa")
    assert list(m.elements) == ["ShellThinElement3D3N"]
    check_parts(m)

    cage = Mdpa.read(out / "box_cage.mdpa")
    inside = set(cage.submodelparts["DISPLACEMENT_FIXED_bottom"].nodes)
    influence = set(cage.submodelparts["DISPLACEMENT_FIXED_bottom_INFLUENCE"].nodes)
    assert inside and inside < influence <= set(cage.nodes)

    bound = Mdpa.read(out / "box_bound_floor.mdpa")
    assert not bound.elements and list(bound.conditions) == ["SurfaceCondition3D3N"]
    assert len(bound.nodes) == 24


def test_solid(make_blend, tmp_path):
    pytest.importorskip("tetgen")
    out = tmp_path / "solid"
    assert run(make_blend(), out, "--type", "solid") == 0
    m = Mdpa.read(out / "box_solid.mdpa")
    assert list(m.elements) == ["SmallDisplacementElement3D4N"]
    check_parts(m)
    n_skin = len(m.submodelparts["Skin"].nodes)
    assert m.submodelparts["Skin"].nodes == list(range(1, n_skin + 1))
    assert len(m.submodelparts["Skin"].conditions) == len(m.conditions["SurfaceCondition3D3N"])
    assert len(m.submodelparts["Solid"].nodes) == len(m.nodes) > n_skin


def test_solid_needs_closed_cage(make_blend, tmp_path, capsys):
    assert run(make_blend(open_cage=True), tmp_path / "o", "--type", "solid") == 1
    assert "needs a closed cage" in capsys.readouterr().err


def test_fix_needs_closed_volume(make_blend, tmp_path, capsys):
    assert run(make_blend(open_fix=True), tmp_path / "o", "--type", "shell") == 1
    assert "'FIX_bottom' is not a closed volume" in capsys.readouterr().err


def readme_command(text):
    """Arguments of the README command that contains `text`, so the documented examples are run."""
    with open(os.path.join(mfb.HERE, "README.md"), encoding="utf-8") as fh:
        lines = fh.read().replace("\\\n", " ").splitlines()
    cmd, = {ln for ln in lines if ln.startswith("python mesh_from_blender.py") and text in ln}
    return shlex.split(cmd)[2:]


@pytest.mark.parametrize("kind", ["shell", "solid"])
def test_readme_examples_agree(tmp_path, monkeypatch, kind):
    """Named objects (A) and --submodelparts configs (B) give the same SubModelParts."""
    if kind == "solid":
        pytest.importorskip("tetgen")
    monkeypatch.chdir(mfb.HERE)
    a, b = tmp_path / "a", tmp_path / "b"
    for out, text in ((a, "t_joint_FIX_LOAD_BOUND"), (b, "--submodelparts-cage")):
        blend, *args = readme_command(text)
        assert run(blend, out, *args, "--type", kind) == 0       # the last --type wins
    assert (a / "t_joint_FIX_LOAD_BOUND_bound_Floor.mdpa").exists()
    for file in (kind, "cage"):
        A = Mdpa.read(a / f"t_joint_FIX_LOAD_BOUND_{file}.mdpa")
        B = Mdpa.read(b / f"t_joint_{file}.mdpa")
        assert A.nodes == B.nodes
        names = ["DISPLACEMENT_FIXED_Left", "DISPLACEMENT_FIXED_Right"]
        if file == "cage":                  # the config selects a larger range here
            assert (set(A.submodelparts["SURFACELOAD_Pressure"].nodes)
                    < set(B.submodelparts["SURFACELOAD_Pressure"].nodes))
        else:
            names.append("SURFACELOAD_Pressure")
            assert A.conditions == B.conditions
        for n in names:
            assert A.submodelparts[n].nodes == B.submodelparts[n].nodes
            assert A.submodelparts[n].conditions == B.submodelparts[n].conditions


def write_config(path, name, select, **kw):
    path.write_text(json.dumps({"submodelparts": [{"name": name, "select": select, **kw}]}))
    return str(path)


def test_objects_and_config_combined(make_blend, tmp_path):
    cfg = write_config(tmp_path / "c.json", "PointLoad_Top", entities="conditions",
                       condition="PointLoadCondition3D1N", properties_id=1,
                       select={"submodelpart": "SURFACELOAD_top", "plane": {"axis": "z", "value": "max"}})
    out = tmp_path / "o"
    assert run(make_blend(), out, "--type", "shell", "--submodelparts", cfg) == 0
    m = Mdpa.read(out / "box_shell.mdpa")
    check_parts(m)
    top = m.submodelparts["PointLoad_Top"]
    assert len(top.conditions) == len(top.nodes) > 0
    assert set(top.nodes) <= set(m.submodelparts["SURFACELOAD_top"].nodes)
    assert "PointLoad_Top" not in Mdpa.read(out / "box_cage.mdpa").submodelparts


@pytest.mark.parametrize("name, select, message", [
    ("DISPLACEMENT_FIXED_bottom", {"node_ids": [1]}, "is used twice"),
    ("New", {"all": [{"bxo": {}}]}, "unknown selector 'bxo'"),
])
def test_config_errors_stop_before_meshing(make_blend, tmp_path, capsys, name, select, message):
    cfg = write_config(tmp_path / "c.json", name, select)
    assert run(make_blend(), tmp_path / "o", "--type", "shell", "--submodelparts", cfg) == 1
    captured = capsys.readouterr()
    assert message in captured.err and "Meshing" not in captured.out
