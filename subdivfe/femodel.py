"""FE model on the limit surface: nodes tied to cage parameters, mapping
matrix P, element/node groups, quality and conditioning diagnostics."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .cage import Cage, _orient_consistently
from .dense import DenseSurface
from .limit import LimitEvaluator
from .locate import Locator, newton_polish
from .uniform import UniformMesh


@dataclass
class FEModel:
    cage: Cage
    tris: np.ndarray                  # (m,3) 0-based node ids, oriented like the cage
    loc: np.ndarray                   # (n,4) f, s, u, v of every node
    P: sp.csr_matrix                  # (n, nv_cage)  x_fem = P x_cage
    node_tag: list                    # cage boundary edge (a,b) a node lies on, or None
    node_vertex: np.ndarray           # cage vertex id a node coincides with, or -1
    tri_face: np.ndarray              # (m,) cage face each element lies in
    node_groups: dict = field(default_factory=dict)   # name -> sorted node ids
    elem_groups: dict = field(default_factory=dict)   # name -> sorted element ids
    info: dict = field(default_factory=dict)

    # --------------------------------------------------------------
    @property
    def n_nodes(self):
        return self.P.shape[0]

    def positions(self, V=None):
        return self.P @ (self.cage.V if V is None else V)

    def cage_gradient(self, g_fem):
        """Chain rule: dJ/dx_cage = P^T dJ/dx_fem, g_fem shape (n,3)."""
        return self.P.T @ g_fem

    # --------------------------------------------------------------
    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        sp.save_npz(os.path.join(directory, "P.npz"), self.P)
        np.savez(os.path.join(directory, "fe_topology.npz"), tris=self.tris,
                 loc=self.loc, node_vertex=self.node_vertex, tri_face=self.tri_face)
        meta = {"node_groups": self.node_groups, "elem_groups": self.elem_groups,
                "node_tag": [list(t) if t is not None else None for t in self.node_tag],
                "info": self.info}
        with open(os.path.join(directory, "fe_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        self.cage.save(os.path.join(directory, "cage.json"))

    @classmethod
    def load(cls, directory):
        cage = Cage.load(os.path.join(directory, "cage.json"), fix_orientation=False)
        P = sp.load_npz(os.path.join(directory, "P.npz")).tocsr()
        d = np.load(os.path.join(directory, "fe_topology.npz"))
        with open(os.path.join(directory, "fe_meta.json")) as fh:
            meta = json.load(fh)
        return cls(cage, d["tris"], d["loc"], P,
                   [tuple(t) if t is not None else None for t in meta["node_tag"]],
                   d["node_vertex"], d["tri_face"], meta["node_groups"],
                   meta["elem_groups"], meta["info"])


# ------------------------------------------------------------------ helpers
def triangle_quality(X, tris):
    a, b, c = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
    e = np.stack([b - a, c - b, a - c], axis=1)
    L = np.linalg.norm(e, axis=2)
    ang = np.empty((len(tris), 3))
    for i in range(3):
        u, w = -e[:, (i - 1) % 3], e[:, i]
        cosang = np.einsum("ij,ij->i", u, w) / np.maximum(L[:, (i - 1) % 3] * L[:, i], 1e-300)
        ang[:, i] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return dict(min_angle=float(ang.min()), max_angle=float(ang.max()),
                min_area=float(area.min()), max_area=float(area.max()),
                edge_min=float(L.min()), edge_mean=float(L.mean()),
                edge_max=float(L.max()))


def conditioning(P, weak_ratio=1e-2):
    """Diagnostics of the cage->FE map.

    sigma_min(P) > 0 is needed so every cage mode changes the FE geometry.
    ``weak_cols`` lists cage vertices whose column norm is tiny compared with
    the median (FE mesh too coarse there: the optimiser sees almost no
    gradient for them)."""
    n, m = P.shape
    col2 = np.asarray(P.multiply(P).sum(axis=0)).ravel()
    out = {"n_fem": int(n), "n_cage": int(m),
           "nnz_per_row_mean": float(P.nnz / n), "nnz_per_row_max": int(np.diff(P.indptr).max()),
           "nnz_per_col_mean": float(P.nnz / m)}
    med = np.median(col2)
    weak = np.nonzero(col2 < weak_ratio * med)[0]
    out["weak_cols"] = weak.tolist()
    PtP = (P.T @ P).tocsc()
    try:
        if m <= 3000:
            w = np.linalg.eigvalsh(PtP.toarray())
            smin, smax = float(np.sqrt(max(w[0], 0.0))), float(np.sqrt(w[-1]))
        else:
            smax = float(np.sqrt(spla.eigsh(PtP, k=1, which="LA", return_eigenvectors=False)[0]))
            smin = float(np.sqrt(max(spla.eigsh(PtP, k=1, sigma=-1e-10, which="LM",
                                                 return_eigenvectors=False)[0], 0.0)))
        out["sigma_min"], out["sigma_max"] = smin, smax
        out["cond"] = smax / smin if smin > 0 else float("inf")
        out["full_column_rank"] = bool(smin > 1e-9 * smax)
    except Exception as exc:  # singular factorisation etc.
        out["sigma_min"], out["cond"], out["full_column_rank"] = 0.0, float("inf"), False
        out["note"] = f"eigen-decomposition failed: {exc}"
    return out


# ------------------------------------------------------------------ builders
def _limit_positions_of_vertices(ev, cage, ids):
    out = []
    for x in ids:
        out.append(ev.position(*ev.vertex_location(int(x))))
    return np.array(out)


def build_fe_model(cage: Cage, X_fe, tris, dense_level: int = 4, polish: int = 2,
                   snap_corners: bool = True, snap_group_vertices: bool = True,
                   snap_tol: float = 0.6, locate_tol=None, verbose=print):
    """Tie an external triangle mesh (X_fe, tris) to the cage limit surface.

    X_fe, tris : triangle mesh from a remesher (MeshLab, ...), roughly on the
                 limit surface.  Nodes are projected onto the exact limit
                 surface; connectivity and node numbering are kept.
    """
    X_fe = np.asarray(X_fe, dtype=float)
    tris = np.asarray(tris, dtype=np.int64)
    n = len(X_fe)
    log = verbose or (lambda *a, **k: None)
    log(f"[fe] {n} nodes, {len(tris)} triangles; dense level {dense_level}")
    dense = DenseSurface(cage, dense_level)
    loc_ = Locator(dense)
    ev = LimitEvaluator(cage)

    # boundary nodes of the FE mesh
    ecount = {}
    for t in tris:
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            key = (a, b) if a < b else (b, a)
            ecount[key] = ecount.get(key, 0) + 1
    bnodes = np.zeros(n, dtype=bool)
    for (a, b), c in ecount.items():
        if c == 1:
            bnodes[a] = bnodes[b] = True
    if bnodes.any() and cage.is_closed:
        raise ValueError("FE mesh has free edges but the cage is a closed surface")
    if not bnodes.any() and not cage.is_closed:
        log("[fe] warning: cage has a boundary but the FE mesh has none")

    locs = np.zeros((n, 4))
    dist = np.zeros(n)
    node_tag = [None] * n
    res = loc_.locate_surface(X_fe)
    locs[:, 0], locs[:, 1] = res["f"], res["s"]
    locs[:, 2:] = res["uv"]
    dist[:] = res["dist"]
    if bnodes.any():
        ib = np.nonzero(bnodes)[0]
        rb = loc_.locate_boundary(X_fe[ib])
        locs[ib, 0], locs[ib, 1] = rb["f"], rb["s"]
        locs[ib, 2:] = rb["uv"]
        dist[ib] = rb["dist"]
        for j, i in enumerate(ib):
            node_tag[i] = tuple(rb["tag"][j])
    if polish > 0:
        locs, moved = newton_polish(ev, cage.V, locs, X_fe, skip=bnodes, iters=polish)
        log(f"[fe] Newton polish moved {moved} nodes")

    # snap nodes onto cage vertices (corners / group vertices on the boundary)
    node_vertex = -np.ones(n, dtype=np.int64)
    h_local = np.zeros(n)
    for t in tris:
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            L = np.linalg.norm(X_fe[a] - X_fe[b])
            h_local[a] = max(h_local[a], L)
            h_local[b] = max(h_local[b], L)
    snap_ids = set()
    if snap_corners:
        snap_ids |= {int(x) for x in np.nonzero(cage.corner)[0]}
    if snap_group_vertices:
        bverts = {a for e in cage.bedge for a in e}
        for g in cage.vertex_groups.values():
            snap_ids |= {x for x in g if x in bverts}
    n_snapped = 0
    if snap_ids and bnodes.any():
        from scipy.spatial import cKDTree
        ib = np.nonzero(bnodes)[0]
        tree = cKDTree(X_fe[ib])
        taken = set()
        order = sorted(snap_ids)
        targets = _limit_positions_of_vertices(ev, cage, order)
        for x, tx in zip(order, targets):
            d, j = tree.query(tx)
            i = int(ib[j])
            if d <= snap_tol * h_local[i] and i not in taken:
                taken.add(i)
                f, s, u, v = ev.vertex_location(x)
                locs[i] = (f, s, u, v)
                node_vertex[i] = x
                node_tag[i] = None
                n_snapped += 1
            else:
                log(f"[fe] warning: cage boundary vertex {x} not snapped "
                    f"(nearest boundary node {d:.3g} away, h={h_local[i]:.3g})")
        log(f"[fe] snapped {n_snapped} nodes onto cage vertices")

    P = ev.assemble(locs)
    X = P @ cage.V

    # orientation: make the winding consistent (BFS), then follow the cage normal
    # (majority vote); remaining negative elements are inverted by snapping/remeshing
    tris = np.array(_orient_consistently([tuple(int(i) for i in t) for t in tris]),
                    dtype=np.int64)
    cent = X[tris].mean(axis=1)
    rc = loc_.locate_surface(cent)
    nfe = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    dots = np.einsum("ij,ij->i", nfe, dense.tri_normal[rc["tri"]])
    if (dots < 0).sum() > len(dots) / 2:
        tris = tris[:, [0, 2, 1]]
        dots = -dots
        log("[fe] reversed element winding to follow the cage normals")
    n_inverted = int((dots <= 0).sum())
    if n_inverted:
        log(f"[fe] warning: {n_inverted} elements are inverted w.r.t. the limit surface "
            f"normal (too coarse / bad remesh near boundary or snapped corners?)")
    tri_face = rc["f"].astype(np.int64)

    # groups
    elem_groups = {name: np.nonzero(np.isin(tri_face, fl))[0].tolist()
                   for name, fl in cage.face_groups.items()}
    node_groups = {}
    if bnodes.any():
        node_groups["boundary"] = np.nonzero(bnodes)[0].tolist()
    from scipy.spatial import cKDTree
    xtree = cKDTree(X)
    for name, vs in cage.vertex_groups.items():
        vs = set(vs)
        sel = set()
        covered = set()
        for i in range(n):
            tg = node_tag[i]
            if tg is not None and tg[0] in vs and tg[1] in vs:
                sel.add(i)
                covered.update(tg)
            if node_vertex[i] in vs:
                sel.add(i)
                covered.add(int(node_vertex[i]))
        loose = [x for x in vs if x not in covered]
        if loose:
            pts = _limit_positions_of_vertices(ev, cage, loose)
            _, near = xtree.query(pts)
            sel.update(int(i) for i in np.atleast_1d(near))
        node_groups[name] = sorted(sel)

    info = {"n_nodes": n, "n_elements": len(tris), "dense_level": dense_level,
            "projection_distance_max": float(dist.max()),
            "projection_distance_mean": float(dist.mean()),
            "snapped_nodes": n_snapped, "inverted_elements": n_inverted,
            "final_deviation_from_input_max": float(np.linalg.norm(X - X_fe, axis=1).max()),
            "quality": triangle_quality(X, tris)}
    cond = conditioning(P)
    info["n_weak_cage_vertices"] = len(cond["weak_cols"])
    info["weak_cage_vertices_first20"] = cond["weak_cols"][:20]
    info["conditioning"] = {k: v for k, v in cond.items() if k != "weak_cols"}
    if info["quality"]["edge_min"] < 1e-8 * info["quality"]["edge_max"]:
        log("[fe] warning: degenerate (zero-length) element edges")
    if not cond["full_column_rank"] or cond["weak_cols"]:
        log(f"[fe] warning: cage->FE map is rank deficient / weak for "
            f"{len(cond['weak_cols'])} cage vertices - FE mesh too coarse relative "
            f"to the cage (use a smaller target edge length)")
    return FEModel(cage, tris, locs, P, node_tag, node_vertex, tri_face,
                   node_groups, elem_groups, info)


def uniform_fe_model(cage: Cage, level: int = 3, verbose=print):
    """Option A: the uniformly refined cage, limit-projected, quads split into
    triangles.  Exact parameters (dyadic points), no projection needed."""
    log = verbose or (lambda *a, **k: None)
    um = UniformMesh(cage, level)
    X = um.limit_positions()
    tris, tri_face, quad, corners = um.triangles(X)
    P = um.P
    ev = LimitEvaluator(cage)
    cp = um.face_corner_params()
    n = um.nv
    locs = np.zeros((n, 4))
    seen = np.zeros(n, dtype=bool)
    Q = np.array(um.faces)
    for j in range(len(Q)):
        for c in range(4):
            vtx = Q[j, c]
            if not seen[vtx]:
                seen[vtx] = True
                locs[vtx] = (um.face_base[j], um.face_s[j], *cp[j, c])
    node_tag = [None] * n
    for j, q in enumerate(um.faces):
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            tag = um.bedge.get((a, b) if a < b else (b, a))
            if tag is not None:
                node_tag[a] = node_tag[a] or tag
                node_tag[b] = node_tag[b] or tag
    node_vertex = -np.ones(n, dtype=np.int64)
    node_vertex[:cage.nv] = np.arange(cage.nv)          # old vertex points keep index
    # nodes on a cage vertex are not "on an edge"
    for x in range(cage.nv):
        node_tag[x] = None
    # boundary nodes lying strictly inside a cage edge keep the edge tag;
    # fix tags of nodes that border two cage edges (only cage vertices do)
    bn = set()
    for key in um.bedge:
        bn.update(key)
    elem_groups = {name: np.nonzero(np.isin(tri_face, fl))[0].tolist()
                   for name, fl in cage.face_groups.items()}
    node_groups = {"boundary": sorted(bn)} if bn else {}
    for name, vs in cage.vertex_groups.items():
        vs = set(vs)
        sel = set(x for x in vs)                       # nodes at the vertices themselves
        for i in range(cage.nv, n):
            tg = node_tag[i]
            if tg is not None and tg[0] in vs and tg[1] in vs:
                sel.add(i)
        node_groups[name] = sorted(sel)
    cond = conditioning(P)
    info = {"n_nodes": n, "n_elements": len(tris), "level": level,
            "quality": triangle_quality(X, tris),
            "n_weak_cage_vertices": len(cond["weak_cols"]),
            "conditioning": {k: v for k, v in cond.items() if k != "weak_cols"}}
    log(f"[fe] uniform level {level}: {n} nodes, {len(tris)} triangles")
    return FEModel(cage, tris, locs, P, node_tag, node_vertex, tri_face,
                   node_groups, elem_groups, info)


def refine_cage_design(model: FEModel):
    """Multilevel design: one Catmull-Clark step of the *cage* while the FE mesh
    (nodes, elements, groups) stays untouched.

    The refined cage spans a larger design space that contains the old one
    (nested spaces): ``V_fine = R @ V_coarse`` reproduces exactly the same limit
    surface and ``P_fine @ R == P``.  Returns (fine_model, R); chain gradients
    to the coarse cage with ``R.T @ g_fine`` if needed.  ``tri_face`` of the
    fine model still refers to the parent (coarse) faces.
    """
    from .refine import refine_topology
    cage = model.cage
    topo = cage.topology
    res = refine_topology(cage.faces, cage.nv, topo.bedge, topo.corner)
    nv = cage.nv
    from .refine import build_adjacency
    eidx = build_adjacency(cage.faces, nv).edge_index      # edge point id = nv + eidx
    vg = {}
    for name, vs in cage.vertex_groups.items():
        vs = set(vs)
        new = set(vs)
        for key in topo.bedge:                       # boundary edge points
            if key[0] in vs and key[1] in vs:
                new.add(nv + eidx[key])
        vg[name] = sorted(new)
    fg = {}
    for name, fl in cage.face_groups.items():
        fl = set(fl)
        fg[name] = [j for j, p in enumerate(res.parent) if int(p) in fl]
    fine = Cage(res.R @ cage.V, res.faces, vg, fg, name=cage.name + "_refined",
                meta=dict(cage.meta))
    ev_c, ev_f = LimitEvaluator(cage), LimitEvaluator(fine)
    locs_f = np.array([ev_c.refined_location(int(f), int(s), u, v, res.children)
                       for f, s, u, v in model.loc], dtype=float)
    P_f = ev_f.assemble(locs_f)
    err = abs(P_f @ res.R - model.P).max()
    if err > 1e-9:
        raise RuntimeError(f"nested refinement identity violated ({err:.2e})")
    nvf = np.full(model.n_nodes, -1, dtype=np.int64)
    ok = model.node_vertex >= 0
    nvf[ok] = model.node_vertex[ok]                  # vertex points keep their index
    fine_model = FEModel(fine, model.tris, locs_f, P_f, model.node_tag, nvf,
                         model.tri_face, model.node_groups, model.elem_groups,
                         dict(model.info, refined_from=cage.name))
    return fine_model, res.R
