"""Optimisation-loop glue: cage coordinates are the design variables,
``x_fem = P x_cage`` and ``g_cage = P^T g_fem``.

``evaluate(X_fem) -> (J, g_fem)`` is the only analysis hook: g_fem is the
(n,3) gradient of the response w.r.t. the FE node coordinates (for Kratos the
adjoint ``SHAPE_SENSITIVITY`` field), in mdpa node order.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from .cage import Cage
from .mdpa import write_mdpa


class CageMapper:
    """Cage <-> FE node mapping (everything the loop needs, no geometry code)."""

    def __init__(self, P, V0, tris=None, node_groups=None, elem_groups=None):
        self.P = P.tocsr()
        self.PT = self.P.T.tocsr()
        self.V0 = np.array(V0, dtype=float)
        self.tris = tris
        self.node_groups = node_groups or {}
        self.elem_groups = elem_groups or {}

    @classmethod
    def from_model(cls, model):
        return cls(model.P, model.cage.V, model.tris, model.node_groups, model.elem_groups)

    @classmethod
    def load(cls, directory):
        from .femodel import FEModel
        return cls.from_model(FEModel.load(directory))

    def fem_coordinates(self, V):
        return self.P @ np.asarray(V).reshape(-1, 3)

    def pull_back(self, g_fem):
        """dJ/dx_cage = P^T dJ/dx_fem."""
        return self.PT @ np.asarray(g_fem).reshape(-1, 3)

    def check_gradient(self, evaluate, V=None, n=6, h=1e-6, seed=0, verbose=print):
        """Finite-difference check of the full chain (analysis + mapping)."""
        V = self.V0 if V is None else np.asarray(V)
        J0, g = evaluate(self.fem_coordinates(V))
        gc = self.pull_back(g)
        rng = np.random.default_rng(seed)
        worst = 0.0
        n_nonzero = 0
        for _ in range(n):
            i, j = int(rng.integers(len(V))), int(rng.integers(3))
            Vp, Vm = V.copy(), V.copy()
            Vp[i, j] += h
            Vm[i, j] -= h
            fd = (evaluate(self.fem_coordinates(Vp))[0] - evaluate(self.fem_coordinates(Vm))[0]) / (2 * h)
            err = abs(fd - gc[i, j]) / (1e-12 + abs(fd) + abs(gc[i, j]))
            worst = max(worst, err)
            n_nonzero += abs(fd) > 1e-9
            if verbose:
                verbose(f"  d/dV[{i},{j}]  adjoint+map {gc[i, j]: .8e}   FD {fd: .8e}")
        if n_nonzero == 0:
            raise RuntimeError("all sampled finite-difference derivatives are zero - "
                               "evaluate at a point where the gradient is non-trivial")
        return worst


def laplacian_operator(cage: Cage):
    """L = I - D^-1 A (graph Laplacian of the cage); E = 1/2 |L V|^2 is a mild
    fairness regulariser that damps cage-vertex oscillations (the cage->surface
    map is smoothing, so high-frequency cage modes are nearly invisible to the
    analysis and make the problem ill-conditioned)."""
    rows, cols = [], []
    for (a, b) in cage.topology.edge_faces:
        rows += [a, b]
        cols += [b, a]
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(cage.nv, cage.nv)).tocsr()
    d = np.asarray(A.sum(axis=1)).ravel()
    return sp.identity(cage.nv) - sp.diags(1.0 / d) @ A


def optimize_cage(mapper: CageMapper, cage: Cage, evaluate, free=None, method="L-BFGS-B",
                  maxiter=100, laplacian_weight=0.0, move_limit=None, out_dir=None,
                  options=None, verbose=print):
    """Minimise J(P x_cage) (+ optional cage fairness) over the cage vertices.

    free        : bool mask (nv,) or (nv,3) of design vertices/components (default all)
    move_limit  : box constraint |V - V0| <= move_limit on the free variables
    out_dir     : writes cage_iter_XXXX.json (import into Blender with
                  blender/import_cage.py) and history.json
    """
    V0 = mapper.V0.copy()
    nv = len(V0)
    if free is None:
        mask = np.ones((nv, 3), dtype=bool)
    else:
        free = np.asarray(free, dtype=bool)
        mask = np.repeat(free[:, None], 3, axis=1) if free.ndim == 1 else free
    L = laplacian_operator(cage) if laplacian_weight > 0 else None
    hist = []
    state = {"it": 0}

    def unpack(z):
        V = V0.copy()
        V[mask] = z
        return V

    cache = {}

    def fun(z):
        key = np.asarray(z, dtype=float).tobytes()
        if key in cache:                      # callback re-uses the last analysis
            return cache[key]
        V = unpack(z)
        J, g_fem = evaluate(mapper.fem_coordinates(V))
        G = mapper.pull_back(g_fem)
        if L is not None:
            LV = L @ V
            J = J + 0.5 * laplacian_weight * float(np.sum(LV ** 2))
            G = G + laplacian_weight * (L.T @ LV)
        if len(cache) > 8:
            cache.pop(next(iter(cache)))
        cache[key] = (J, G[mask])
        return cache[key]

    def cb(z):
        V = unpack(z)
        J, G = fun(z)
        hist.append({"iter": state["it"], "J": float(J), "gnorm": float(np.linalg.norm(G))})
        if verbose:
            verbose(f"iter {state['it']:4d}  J = {J:.10e}  |g| = {np.linalg.norm(G):.3e}")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            cage.copy_with(V).save(os.path.join(out_dir, f"cage_iter_{state['it']:04d}.json"))
        state["it"] += 1

    z0 = V0[mask]
    bounds = None
    if move_limit is not None:
        bounds = [(v - move_limit, v + move_limit) for v in z0]
    cb(z0)
    res = minimize(fun, z0, jac=True, method=method, bounds=bounds, callback=cb,
                   options={"maxiter": maxiter, **(options or {})})
    V = unpack(res.x)
    if out_dir:
        with open(os.path.join(out_dir, "history.json"), "w") as fh:
            json.dump(hist, fh, indent=1)
    return V, res, hist


class SubprocessEvaluator:
    """Runs an external analysis (e.g. your Kratos primal+adjoint script).

    Each call writes ``work_dir/model.mdpa`` with the new node coordinates, runs
    ``command`` (list of strings, cwd=work_dir) and reads
    ``work_dir/response.json``  ->  {"value": J, "gradient": [[gx,gy,gz], ...]}
    where gradient rows follow the mdpa node ids 1..n (e.g. dumped from
    SHAPE_SENSITIVITY after the adjoint solve, see examples/kratos_response_dump.py).
    """

    def __init__(self, tris, work_dir, command, element="ShellThinElement3D3N",
                 properties=None, node_groups=None, elem_groups=None):
        self.tris, self.work_dir, self.command = tris, work_dir, list(command)
        self.element, self.properties = element, properties
        self.node_groups, self.elem_groups = node_groups, elem_groups
        os.makedirs(work_dir, exist_ok=True)

    def __call__(self, X):
        write_mdpa(os.path.join(self.work_dir, "model.mdpa"), X, self.tris,
                   element=self.element, properties=self.properties,
                   node_groups=self.node_groups, elem_groups=self.elem_groups)
        resp = os.path.join(self.work_dir, "response.json")
        if os.path.exists(resp):
            os.remove(resp)
        subprocess.run(self.command, cwd=self.work_dir, check=True)
        with open(resp) as fh:
            r = json.load(fh)
        return float(r["value"]), np.array(r["gradient"], dtype=float)
