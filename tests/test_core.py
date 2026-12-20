"""Core numerics: refinement operator, limit evaluator, nested spaces."""
import numpy as np
import pytest

from subdivfe import LimitEvaluator, UniformMesh, shapes
from subdivfe.cage import Cage, CageError
from subdivfe.refine import refine_topology
from subdivfe.uniform import CORNERS_ARR

SHAPES = {
    "plate": lambda: shapes.bumpy(shapes.plate(4, 3, 2.0, 1.5), 0.05, 1),
    "hypar": lambda: shapes.hypar(5, 5),
    "vault": lambda: shapes.barrel_vault(5, 4),
    "cube": lambda: shapes.cube(),
    "cube_sphere": lambda: shapes.bumpy(shapes.cube_sphere(2), 0.03, 2),
    "torus": lambda: shapes.torus(6, 5),
    "ico": lambda: shapes.bumpy(shapes.icosahedron(), 0.03, 3),
    "prism": lambda: shapes.bumpy(shapes.pentagon_prism(), 0.03, 4),
    "disk5": lambda: shapes.bumpy(shapes.ngon_disk(5), 0.02, 5),
    "disk3": lambda: shapes.bumpy(shapes.ngon_disk(3), 0.02, 6),
    "disk7": lambda: shapes.bumpy(shapes.ngon_disk(7), 0.02, 7),
    "lplate": lambda: shapes.bumpy(shapes.l_plate(2), 0.03, 8),
    "holed": lambda: shapes.bumpy(shapes.holed_plate(3), 0.03, 9),
}


@pytest.fixture(params=sorted(SHAPES))
def cage(request):
    return SHAPES[request.param]()


def test_refinement_rows_sum_to_one(cage):
    t = cage.topology
    res = refine_topology(cage.faces, cage.nv, t.bedge, t.corner)
    assert res.valid.all()
    s = np.asarray(res.R.sum(axis=1)).ravel()
    np.testing.assert_allclose(s, 1.0, atol=1e-13)
    # all children are quads, count = sum of face sizes
    assert len(res.faces) == sum(len(f) for f in cage.faces)
    assert all(len(f) == 4 for f in res.faces)


def test_euler_characteristic_preserved():
    c = shapes.cube_sphere(2)
    um = UniformMesh(c, 2)
    V = um.nv
    F = len(um.faces)
    E = (4 * F + len(um.bedge)) // 2
    assert V - E + F == 2


def test_orientation_check():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float)
    with pytest.raises(CageError):
        Cage(V, [(0, 1, 2, 3), (1, 4, 5, 2)][::1] and [(0, 1, 2, 3), (4, 1, 2, 5)])
    c = Cage(V, [(0, 1, 2, 3), (4, 1, 2, 5)], fix_orientation=True)
    assert c.nf == 2


def test_dyadic_points_match_global_operator(cage):
    """Recursive evaluator at all corners of all level-2 faces equals the
    global limit-of-refinement operator L S (independent code paths for
    regular patches / closed-form vertex stencils)."""
    ev = LimitEvaluator(cage)
    um = UniformMesh(cage, 2)
    cp = um.face_corner_params()
    Pg = um.P
    worst = 0.0
    rng = np.random.default_rng(0)
    pick = rng.choice(len(um.faces), size=min(60, len(um.faces)), replace=False)
    for j in pick:
        for c in range(4):
            u, v = cp[j, c]
            ids, w = ev.weights(int(um.face_base[j]), int(um.face_s[j]), u, v)
            row = np.zeros(cage.nv)
            row[ids] = w
            vtx = um.faces[j][c]
            ref = Pg[vtx].toarray().ravel()
            worst = max(worst, np.abs(row - ref).max())
    assert worst < 1e-12


def test_nested_refinement_identity(cage):
    """Same limit point on cage and once-refined cage: w_coarse = w_fine @ S."""
    t = cage.topology
    res = refine_topology(cage.faces, cage.nv, t.bedge, t.corner)
    fine = cage.copy_with(res.R @ cage.V)
    fine = Cage(fine.V, res.faces, name="fine")
    ev_c, ev_f = LimitEvaluator(cage), LimitEvaluator(fine)
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(80):
        f = int(rng.integers(cage.nf))
        s = 0 if len(cage.faces[f]) == 4 else int(rng.integers(len(cage.faces[f])))
        u, v = rng.random(2)
        ids, w = ev_c.weights(f, s, u, v)
        rc = np.zeros(cage.nv)
        rc[ids] = w
        ff, fs, fu, fv = ev_c.refined_location(f, s, u, v, res.children)
        ids2, w2 = ev_f.weights(ff, fs, fu, fv)
        rf = np.zeros(fine.nv)
        rf[ids2] = w2
        worst = max(worst, np.abs(rc - rf @ res.R.toarray()).max())
    assert worst < 1e-11


def test_partition_of_unity_and_locality(cage):
    ev = LimitEvaluator(cage)
    rng = np.random.default_rng(4)
    for _ in range(60):
        f = int(rng.integers(cage.nf))
        s = 0 if len(cage.faces[f]) == 4 else int(rng.integers(len(cage.faces[f])))
        u, v = rng.random(2)
        ids, w = ev.weights(f, s, u, v)
        assert abs(w.sum() - 1) < 1e-12
        assert len(ids) <= 40
        # support is within the star of the face
        star = {x for x in ids}
        allowed = {x for vv in cage.faces[f] for fi in cage.topology.vert_faces[vv]
                   for x in cage.faces[fi]}
        assert star <= allowed


def _edge_loc(face, a, b, t):
    """Location (s,u,v) of the point at fraction t from a to b on edge (a,b)
    of ``face`` (cage face parameter domain)."""
    m = len(face)
    ia, ib = face.index(a), face.index(b)
    if m == 4:
        uv = (1 - t) * CORNERS_ARR[ia] + t * CORNERS_ARR[ib]
        return 0, uv[0], uv[1]
    if (ia + 1) % m == ib:                       # edge runs a -> b in the face
        return (ia, 2 * t, 0.0) if t <= 0.5 else (ib, 0.0, 2 * (1 - t))
    r = 1 - t                                    # edge runs b -> a
    return (ib, 2 * r, 0.0) if r <= 0.5 else (ia, 0.0, 2 * t)


def test_continuity_across_faces(cage):
    """A point on a shared cage edge evaluated from both adjacent faces
    (different local frames, n-gon sub-quads) must coincide."""
    ev = LimitEvaluator(cage)
    topo = cage.topology
    rng = np.random.default_rng(5)
    keys = [k for k, fl in topo.edge_faces.items() if len(fl) == 2]
    worst = 0.0
    for k in rng.choice(len(keys), size=min(60, len(keys)), replace=False):
        a, b = keys[k]
        t = rng.random()
        pts = []
        for fi in topo.edge_faces[(a, b)]:
            s, u, v = _edge_loc(cage.faces[fi], a, b, t)
            pts.append(ev.position(fi, s, u, v))
        worst = max(worst, np.linalg.norm(pts[0] - pts[1]))
    assert worst < 1e-10


def test_derivatives_finite_difference(cage):
    ev = LimitEvaluator(cage)
    rng = np.random.default_rng(6)
    h = 1e-6
    worst = 0.0
    for _ in range(40):
        f = int(rng.integers(cage.nf))
        s = 0 if len(cage.faces[f]) == 4 else int(rng.integers(len(cage.faces[f])))
        u, v = 0.1 + 0.8 * rng.random(2)
        x, xu, xv = ev.frame(f, s, u, v)
        xp = ev.position(f, s, u + h, v)
        xm = ev.position(f, s, u - h, v)
        yp = ev.position(f, s, u, v + h)
        ym = ev.position(f, s, u, v - h)
        worst = max(worst, np.abs((xp - xm) / (2 * h) - xu).max(),
                    np.abs((yp - ym) / (2 * h) - xv).max())
    assert worst < 1e-5


def test_near_extraordinary_vertex_matches_closed_form():
    for c in (shapes.bumpy(shapes.cube_sphere(2), 0.03, 2),
              shapes.bumpy(shapes.icosahedron(), 0.03, 3),
              shapes.bumpy(shapes.ngon_disk(5), 0.02, 5)):
        ev = LimitEvaluator(c)
        um = UniformMesh(c, 1)
        # cage vertex limit positions from the global operator
        Pg = um.P
        # level-1 vertex 'x' for old vertex x is index x (vertex points keep index)
        for x in range(c.nv):
            row = Pg[x].toarray().ravel()
            f, s, u, v = ev.vertex_location(x)
            for eps in (0.0, 1e-8):
                uu = eps if u == 0 else 1 - eps
                vv = eps if v == 0 else 1 - eps
                ids, w = ev.weights(f, s, uu, vv)
                r = np.zeros(c.nv)
                r[ids] = w
                assert np.abs(r - row).max() < 1e-6


def test_cube_corner_limit():
    c = shapes.cube()
    ev = LimitEvaluator(c)
    p = ev.position(*ev.vertex_location(0))
    np.testing.assert_allclose(p, 0.5 * c.V[0], atol=1e-13)


def test_nested_cage_refinement_for_optimization():
    """P_coarse = P_fine @ S for the *same* FE nodes (multilevel design)."""
    c = shapes.bumpy(shapes.hypar(4, 4), 0.01, 9)
    ev_c = LimitEvaluator(c)
    t = c.topology
    res = refine_topology(c.faces, c.nv, t.bedge, t.corner)
    fine = Cage(res.R @ c.V, res.faces, name="fine")
    ev_f = LimitEvaluator(fine)
    rng = np.random.default_rng(1)
    locs_c = np.array([[rng.integers(c.nf), 0, *rng.random(2)] for _ in range(50)])
    locs_f = np.array([ev_c.refined_location(int(f), 0, u, v, res.children)
                       for f, _, u, v in locs_c], dtype=float)
    Pc = ev_c.assemble(locs_c)
    Pf = ev_f.assemble(locs_f)
    np.testing.assert_allclose((Pf @ res.R).toarray(), Pc.toarray(), atol=1e-11)
    # gradient chaining: g_coarse = S^T g_fine
    g_fem = rng.standard_normal((50, 3))
    np.testing.assert_allclose(res.R.T @ (Pf.T @ g_fem), Pc.T @ g_fem, atol=1e-10)
