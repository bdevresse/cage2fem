#!/usr/bin/env python3
"""End-to-end demo of the loop with a stand-in 'analysis' (no Kratos needed).

Starting from a flat plate cage we fit the FE mesh of a target hypar:
J(x_fem) = 1/2 sum |x_fem - x_target|^2.  The analysis hook returns (J, dJ/dx_fem);
the cage gradient is P^T g_fem, optimised with L-BFGS.  Replace `analysis` by your
Kratos primal+adjoint call (see kratos_response_dump.py).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

from subdivfe import shapes  # noqa: E402
from subdivfe.femodel import uniform_fe_model  # noqa: E402
from subdivfe.optimize import CageMapper, optimize_cage  # noqa: E402

cage_target = shapes.hypar(6, 6, 4.0, 4.0, 0.7)
cage0 = shapes.plate(6, 6, 4.0, 4.0)
model = uniform_fe_model(cage0, level=2, verbose=None)
mapper = CageMapper.from_model(model)
X_target = mapper.fem_coordinates(cage_target.V)


def analysis(X):
    r = X - X_target
    return 0.5 * float(np.sum(r * r)), r            # J, dJ/dx_fem


rng = np.random.default_rng(0)
V_probe = cage0.V + 0.05 * rng.standard_normal(cage0.V.shape)
print("gradient check (adjoint + mapping vs finite differences): worst relative error "
      f"{mapper.check_gradient(analysis, V=V_probe, n=12, verbose=None):.2e}")
V, res, hist = optimize_cage(mapper, cage0, analysis, free=None,
                             maxiter=60, laplacian_weight=1e-6,
                             out_dir=os.path.join(os.path.dirname(__file__), "toy_out"),
                             verbose=lambda s: None)
print(f"J: {hist[0]['J']:.4e} -> {hist[-1]['J']:.4e} in {len(hist) - 1} iterations; "
      f"max cage error to target {np.abs(V - cage_target.V).max():.2e}")
