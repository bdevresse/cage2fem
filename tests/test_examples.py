"""Run every `python mesh_from_blender.py ...` command of the example READMEs, and full_workflow.sh.

The commands are taken from the READMEs, so the documented examples are the ones that are tested. Each run
must succeed and every SubModelPart of the written mdpa files must contain something. The examples that read
a .blend file are skipped without Blender, the solids without tetgen.
"""
import glob
import os
import shlex
import shutil
import subprocess

import numpy as np
import pytest

import mesh_from_blender as mfb
from mdpa_submodelparts import Mdpa
from subdivfe import Cage
from subdivfe.mdpa import write_cage_mdpa

try:
    BLENDER = mfb.find_blender(None)
except mfb.WorkflowError:
    BLENDER = None
try:
    import tetgen  # noqa: F401
    HAS_TETGEN = True
except ImportError:
    HAS_TETGEN = False

READMES = sorted(glob.glob(os.path.join(mfb.HERE, "examples", "*", "README.md")))


def commands():
    """(readme folder, arguments) of every mesh_from_blender.py command in the example READMEs."""
    found = []
    for readme in READMES:
        with open(readme, encoding="utf-8") as fh:
            lines = fh.read().replace("\\\n", " ").splitlines()
        for ln in lines:
            if ln.startswith("python mesh_from_blender.py "):
                found.append((os.path.basename(os.path.dirname(readme)), shlex.split(ln)[2:]))
    return found


COMMANDS = commands()


def test_every_example_has_a_command():
    assert {folder for folder, _ in COMMANDS} == {
        os.path.basename(os.path.dirname(r)) for r in READMES}


@pytest.mark.parametrize("folder, args", COMMANDS,
                         ids=[f"{f}:{' '.join(a[:3])}" for f, a in COMMANDS])
def test_example(folder, args, tmp_path, monkeypatch):
    monkeypatch.chdir(mfb.HERE)                     # the commands are run from the repository folder
    source = mfb.find_blend(args[0])
    if source.endswith(".blend") and BLENDER is None:
        pytest.skip("Blender not found")
    if "solid" in args and not HAS_TETGEN:
        pytest.skip("tetgen not installed")
    assert mfb.main([*args, "--out", str(tmp_path)]) == 0
    files = glob.glob(str(tmp_path / "*.mdpa"))
    assert len(files) >= 2                          # FE mesh and control polygon
    for f in files:
        for name, smp in Mdpa.read(f).submodelparts.items():
            assert smp.nodes, f"{os.path.basename(f)}: SubModelPart {name} is empty"


@pytest.mark.skipif(BLENDER is None, reason="Blender not found")
def test_cage_mdpa_like_blender(tmp_path, monkeypatch):
    """A cage from .json is written to mdpa as blender/export_cage.py writes it from Blender."""
    monkeypatch.chdir(mfb.HERE)
    assert mfb.main(["t_joint", "--type", "shell", "--uniform", "1", "--out", str(tmp_path)]) == 0
    cage = Cage.load(str(tmp_path / "aux" / "cage.json"))
    write_cage_mdpa(tmp_path / "from_json.mdpa", cage.V, cage.faces)
    a, b = Mdpa.read(tmp_path / "aux" / "cage.mdpa"), Mdpa.read(tmp_path / "from_json.mdpa")
    assert a.nodes.keys() == b.nodes.keys()
    assert np.allclose([a.nodes[k] for k in a.nodes], [b.nodes[k] for k in a.nodes])
    assert a.conditions == b.conditions


@pytest.mark.skipif(BLENDER is None or shutil.which("bash") is None, reason="Blender or bash not found")
def test_full_workflow_script(tmp_path):
    env = dict(os.environ, BLENDER=BLENDER, OUT=str(tmp_path))
    r = subprocess.run(["bash", "full_workflow.sh"], cwd=mfb.HERE, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    assert "MATCH" in r.stdout
    for f in ("t_joint_shell.mdpa", "t_joint_cage.mdpa"):
        smps = Mdpa.read(tmp_path / f).submodelparts
        assert set(smps) >= {"DISPLACEMENT_FIXED_Left", "DISPLACEMENT_FIXED_Right", "SURFACELOAD_Pressure"}
        assert all(s.nodes for s in smps.values())
