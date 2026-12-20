"""Locate / FE model / mdpa / IO / gradient chain."""
import os

import numpy as np
import pytest
import scipy.sparse as sp

from subdivfe import LimitEvaluator, UniformMesh, shapes
from subdivfe.cage import Cage
from subdivfe.dense import DenseSurface
from subdivfe.femodel import (FEModel, build_fe_model, conditioning, refine_cage_design,
                              uniform_fe_model)
from subdivfe.locate import Locator, closest_points_on_triangles
from subdivfe.mdpa import read_mdpa_simple, write_mdpa
from subdivfe.meshing import jittered_coarse_mesh
from subdivfe.meshio_simple import read_mesh, write_obj, write_ply

quiet = lambda *a, **k: None


def test_closest_point_on_triangle_regions():
    A = np.array([[0.0, 0, 0]] * 7)
    B = np.array([[1.0, 0, 0]] * 7)
    C = np.array([[0.0, 1, 0]] * 7)
    P = np.array([[0.2, 0.2, 1], [-1, -1, 0], [2, -1, 0], [-1, 2, 0],
                  [0.5, -1, 0], [-1, 0.5, 0], [1, 1, 0.3]], float)
    cp, bary = closest_points_on_triangles(P, A, B, C)
    exp = np.array([[0.2, 0.2, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0],
                    [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]])
    np.testing.assert_allclose(cp, exp, atol=1e-12)
    np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("name,cage", [
    ("hypar", shapes.bumpy(shapes.hypar(4, 4), 0.02, 1)),
    ("lplate", shapes.bumpy(shapes.l_plate(2), 0.02, 2)),
    ("sphere", shapes.bumpy(shapes.cube_sphere(2), 0.02, 3)),
    ("ico", shapes.bumpy(shapes.icosahedron(), 0.02, 4)),
    ("holed", shapes.bumpy(shapes.holed_plate(3), 0.02, 5)),
])
def test_locate_recovers_dyadic_nodes_exactly(name, cage):
    X, tris = jittered_coarse_mesh(cage, 2, 0.0)
    m = build_fe_model(cage, X, tris, dense_level=4, polish=0, verbose=quiet)
    Xf = m.positions()
    assert np.abs(Xf - X).max() < 1e-9
    np.testing.assert_allclose(np.asarray(m.P.sum(axis=1)).ravel(), 1.0, atol=1e-12)


def test_remesh_surrogate_projection_and_boundary():
    cage = shapes.bumpy(shapes.hypar(5, 4, 2.0, 1.5, 0.3), 0.02, 5)
    X0, tris = jittered_coarse_mesh(cage, 2, 0.0)
    X, _ = jittered_coarse_mesh(cage, 2, 0.01, seed=3)       # off-surface jitter
    rng = np.random.default_rng(0)
    # random winding flips: orientation must be restored from the cage normals
    flip = rng.random(len(tris)) < 0.5
    tris_in = tris.copy()
    tris_in[flip] = tris_in[flip][:, [0, 2, 1]]
    m = build_fe_model(cage, X, tris_in, dense_level=5, polish=3, verbose=quiet)
    Xf = m.positions()
    # on the limit surface: distance to a much finer dense surface is tiny
    fine = Locator(DenseSurface(cage, 6))
    d = fine.locate_surface(Xf)["dist"]
    assert d.max() < 2e-4 * cage.median_edge_length()
    # near the input (jitter 1% of an edge, dense chord error small)
    assert np.linalg.norm(Xf - X, axis=1).max() < 0.1 * cage.median_edge_length()
    # boundary nodes exactly on the cage boundary (one coordinate 0/1)
    b = np.array(m.node_groups["boundary"])
    uv = m.loc[b, 2:]
    onb = (np.isclose(uv, 0).any(axis=1) | np.isclose(uv, 1).any(axis=1))
    assert onb.all()
    # consistent orientation: all element normals agree with the cage
    n = np.cross(Xf[m.tris[:, 1]] - Xf[m.tris[:, 0]], Xf[m.tris[:, 2]] - Xf[m.tris[:, 0]])
    assert (n[:, 2] > 0).all()
    # corners snapped to the cage corners
    for x in np.nonzero(cage.corner)[0]:
        i = np.nonzero(m.node_vertex == x)[0]
        assert len(i) == 1
        np.testing.assert_allclose(Xf[i[0]], LimitEvaluator(cage).position(
            *LimitEvaluator(cage).vertex_location(int(x))), atol=1e-12)


def test_vertex_groups_become_node_groups():
    cage = shapes.plate(4, 4, 2.0, 2.0)
    X, tris = jittered_coarse_mesh(cage, 2, 0.0)
    m = build_fe_model(cage, X, tris, dense_level=4, polish=0, verbose=quiet)
    Xf = m.positions()
    left = np.array(m.node_groups["left"])
    assert len(left) >= 9
    np.testing.assert_allclose(Xf[left, 0], 0.0, atol=1e-12)
    # every boundary node with x == 0 belongs to the group
    allleft = np.nonzero(np.isclose(Xf[:, 0], 0.0, atol=1e-12))[0]
    assert set(allleft) == set(left)
    # element groups
    west = np.array(m.elem_groups["west"])
    cx = Xf[m.tris[west]].mean(axis=1)[:, 0]
    assert (cx < 1.0 + 1e-9).all() and len(west) == len(m.tris) // 2


def test_uniform_model_matches_global_operator_and_groups():
    cage = shapes.bumpy(shapes.plate(3, 3, 3.0, 3.0), 0.02, 1)
    m = uniform_fe_model(cage, 2, verbose=quiet)
    um = UniformMesh(cage, 2)
    np.testing.assert_allclose(m.positions(), um.limit_positions(), atol=1e-13)
    assert set(m.node_groups) >= {"left", "right", "bottom", "top", "boundary"}
    left = m.node_groups["left"]
    assert len(left) == 3 * 4 + 1
    np.testing.assert_allclose(m.positions()[left, 0], m.positions()[left[0], 0], atol=0.2)
    # element count: 2 triangles per quad
    assert len(m.tris) == 2 * len(um.faces)


def test_gradient_chain_rule_finite_difference():
    cage = shapes.bumpy(shapes.hypar(4, 4), 0.02, 1)
    m = uniform_fe_model(cage, 2, verbose=quiet)
    rng = np.random.default_rng(0)
    W = rng.standard_normal((m.n_nodes, 3))

    def J(V):                      # arbitrary smooth functional of the FE nodes
        X = m.P @ V
        return float(np.sum(np.sin(X) * W) + 0.5 * np.sum(X ** 2))

    X = m.positions()
    gfem = np.cos(X) * W + X
    g = m.cage_gradient(gfem)
    V0 = cage.V.copy()
    for _ in range(5):
        i, j = rng.integers(cage.nv), rng.integers(3)
        h = 1e-6
        Vp, Vm = V0.copy(), V0.copy()
        Vp[i, j] += h
        Vm[i, j] -= h
        fd = (J(Vp) - J(Vm)) / (2 * h)
        assert abs(fd - g[i, j]) < 1e-6 * (1 + abs(fd))


def test_conditioning_detects_too_coarse_fe_mesh():
    cage = shapes.plate(8, 8)
    coarse_cage = shapes.plate(2, 2)
    X, tris = jittered_coarse_mesh(coarse_cage, 1, 0.0)         # 5x5 nodes << 9x9 cage
    m = build_fe_model(cage, X, tris, dense_level=3, polish=0, verbose=quiet)
    c = conditioning(m.P)
    assert not c["full_column_rank"]
    fine = uniform_fe_model(cage, 1, verbose=quiet)
    assert conditioning(fine.P)["full_column_rank"]


def test_mdpa_roundtrip(tmp_path):
    cage = shapes.plate(2, 2)
    m = uniform_fe_model(cage, 1, verbose=quiet)
    X = m.positions()
    p = tmp_path / "a.mdpa"
    write_mdpa(str(p), X, m.tris, properties={"THICKNESS": 0.01},
               node_groups=m.node_groups, elem_groups=m.elem_groups)
    r = read_mdpa_simple(str(p))
    np.testing.assert_allclose(r["nodes"], X, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(r["elements"] - 1, m.tris)
    assert r["element"] == "ShellThinElement3D3N"
    assert set(r["submodelparts"]) == set(m.node_groups) | set(m.elem_groups)
    left = r["submodelparts"]["left"]["nodes"]
    assert [i - 1 for i in left] == m.node_groups["left"]
    txt = p.read_text()
    assert "Begin Properties 1" in txt and "THICKNESS 0.01" in txt


def test_mesh_io_roundtrip(tmp_path):
    cage = shapes.torus(5, 4)
    um = UniformMesh(cage, 1)
    X = um.limit_positions()
    tris = um.triangles(X)[0]
    write_obj(str(tmp_path / "m.obj"), X, tris)
    write_ply(str(tmp_path / "b.ply"), X, tris, binary=True)
    write_ply(str(tmp_path / "a.ply"), X, tris, binary=False)
    for f in ("m.obj", "b.ply", "a.ply"):
        V2, F2 = read_mesh(str(tmp_path / f))
        np.testing.assert_allclose(V2, X, atol=1e-9)
        np.testing.assert_array_equal(F2, tris)


def test_cage_json_roundtrip(tmp_path):
    cage = shapes.plate(3, 2)
    cage.save(str(tmp_path / "c.json"))
    c2 = Cage.load(str(tmp_path / "c.json"))
    np.testing.assert_allclose(c2.V, cage.V)
    assert c2.faces == cage.faces and c2.vertex_groups == cage.vertex_groups


def test_fe_model_save_load(tmp_path):
    cage = shapes.bumpy(shapes.hypar(3, 3), 0.02, 1)
    m = uniform_fe_model(cage, 2, verbose=quiet)
    m.save(str(tmp_path / "m"))
    m2 = FEModel.load(str(tmp_path / "m"))
    np.testing.assert_allclose(m2.positions(), m.positions(), atol=1e-14)
    assert m2.node_groups == m.node_groups


@pytest.mark.parametrize("cage", [shapes.bumpy(shapes.hypar(3, 3), 0.02, 1),
                                  shapes.bumpy(shapes.l_plate(2), 0.02, 2),
                                  shapes.bumpy(shapes.icosahedron(), 0.02, 3)])
def test_multilevel_cage_refinement_keeps_fe_mesh(cage):
    m = uniform_fe_model(cage, 2, verbose=quiet)
    mf, R = refine_cage_design(m)
    np.testing.assert_allclose(mf.positions(R @ cage.V), m.positions(), atol=1e-11)
    np.testing.assert_allclose((mf.P @ R).toarray(), m.P.toarray(), atol=1e-11)
    # new cage has a strictly larger design space and the FE map keeps full rank
    assert mf.cage.nv > cage.nv
    g = np.random.default_rng(0).standard_normal((m.n_nodes, 3))
    np.testing.assert_allclose(R.T @ mf.cage_gradient(g), m.cage_gradient(g), atol=1e-10)
    assert mf.node_groups == m.node_groups


def test_refined_cage_keeps_vertex_and_face_groups():
    cage = shapes.plate(3, 2, 3.0, 2.0)                 # flat, no bump: exact checks
    m = uniform_fe_model(cage, 2, verbose=quiet)
    mf, R = refine_cage_design(m)
    Vf = mf.cage.V
    for name, coord, val in (("left", 0, 0.0), ("right", 0, 3.0),
                             ("bottom", 1, 0.0), ("top", 1, 2.0)):
        g = mf.cage.vertex_groups[name]
        assert len(g) == 2 * len(cage.vertex_groups[name]) - 1   # old vertices + edge points
        np.testing.assert_allclose(Vf[g][:, coord], val, atol=1e-12)
    assert sum(len(v) for v in mf.cage.face_groups.values()) == mf.cage.nf
