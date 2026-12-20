import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from subdivfe import shapes  # noqa: E402
from subdivfe.mdpa import read_mdpa_simple  # noqa: E402
from subdivfe.meshing import jittered_coarse_mesh  # noqa: E402
from subdivfe.meshio_simple import write_obj, write_ply  # noqa: E402
from subdivfe.optimize import CageMapper, optimize_cage  # noqa: E402
from subdivfe.femodel import uniform_fe_model  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_fe_model  # noqa: E402


@pytest.fixture
def cage_file(tmp_path):
    c = shapes.bumpy(shapes.hypar(5, 5, 3.0, 3.0, 0.4), 0.01, 3)
    c.name = "hy"
    p = tmp_path / "cage.json"
    c.save(str(p))
    return str(p), c


def test_cli_uniform(tmp_path, cage_file):
    path, cage = cage_file
    out = str(tmp_path / "o")
    rc = build_fe_model.main([path, out, "--mode", "uniform", "--level", "2",
                              "--thickness", "0.05", "--young", "2.1e11"])
    assert rc == 0
    r = read_mdpa_simple(os.path.join(out, "model.mdpa"))
    assert r["element"] == "ShellThinElement3D3N"
    assert len(r["nodes"]) > 100
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["conditioning"]["full_column_rank"]
    assert os.path.exists(os.path.join(out, "P.npz"))


def test_cli_dense_export_and_from_mesh(tmp_path, cage_file):
    path, cage = cage_file
    out = str(tmp_path / "o")
    assert build_fe_model.main([path, out, "--mode", "export-dense", "--dense-level", "3"]) == 0
    assert os.path.exists(os.path.join(out, "dense_surface.obj"))
    # emulate MeshLab output (OBJ and PLY) with a coarser jittered mesh
    X, tris = jittered_coarse_mesh(cage, 2, 0.005, seed=1)
    for ext, writer in (("obj", write_obj), ("ply", write_ply)):
        mesh = str(tmp_path / f"remeshed.{ext}")
        writer(mesh, X, tris)
        o2 = str(tmp_path / f"o_{ext}")
        rc = build_fe_model.main([path, o2, "--mode", "from-mesh", "--mesh", mesh,
                                  "--dense-level", "4", "--element", "ShellThinElement3D3N"])
        assert rc == 0
        r = read_mdpa_simple(os.path.join(o2, "model.mdpa"))
        assert len(r["nodes"]) == len(X)
        assert {"left", "right", "bottom", "top", "boundary"} <= set(r["submodelparts"])


def test_cli_remesh_without_pymeshlab_is_informative(tmp_path, cage_file):
    try:
        import pymeshlab  # noqa: F401
        pytest.skip("pymeshlab installed")
    except ImportError:
        pass
    path, _ = cage_file
    with pytest.raises(ImportError, match="pymeshlab"):
        build_fe_model.main([path, str(tmp_path / "o"), "--mode", "remesh"])


def test_optimization_loop_recovers_target():
    cage_t = shapes.hypar(4, 4, 2.0, 2.0, 0.5)
    cage0 = shapes.plate(4, 4, 2.0, 2.0)
    m = uniform_fe_model(cage0, 2, verbose=None)
    mapper = CageMapper.from_model(m)
    Xt = mapper.fem_coordinates(cage_t.V)

    def analysis(X):
        r = X - Xt
        return 0.5 * float(np.sum(r * r)), r

    Vp = cage0.V + 0.05 * np.random.default_rng(1).standard_normal(cage0.V.shape)
    assert mapper.check_gradient(analysis, V=Vp, n=12, verbose=None) < 1e-6
    V, res, hist = optimize_cage(mapper, cage0, analysis, maxiter=200, verbose=None,
                                 options={"ftol": 1e-16, "gtol": 1e-10})
    assert hist[-1]["J"] < 1e-8 * hist[0]["J"]
