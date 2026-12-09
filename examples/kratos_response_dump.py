"""Snippet for YOUR Kratos script (run by optimize.SubprocessEvaluator).

The contract: read ``model.mdpa`` from the current directory, solve primal +
adjoint for the response you optimise, then dump the value and the gradient with
respect to the node coordinates in node-id order:

    {"value": J, "gradient": [[gx, gy, gz], ...]}

For the shape gradient of a linear static shell response this is the
SHAPE_SENSITIVITY nodal field after the adjoint analysis
(StructuralMechanicsApplication adjoint + ShapeOptimizationApplication
conventions - check the sign/scaling conventions of your response function on a
small model with ``CageMapper.check_gradient``).
"""
import json

import KratosMultiphysics as KM   # noqa: F401  (available in your Kratos environment)


def dump_response(model_part, value, path="response.json"):
    nodes = sorted(model_part.Nodes, key=lambda n: n.Id)
    grad = [list(n.GetSolutionStepValue(KM.SHAPE_SENSITIVITY)) for n in nodes]
    with open(path, "w") as fh:
        json.dump({"value": float(value), "gradient": grad}, fh)


# ---- in your driver, after the primal and adjoint solves --------------------
#   response_value = primal_analysis_response.CalculateValue(model_part)   # e.g. strain energy
#   ... run adjoint analysis, which fills SHAPE_SENSITIVITY on the nodes ...
#   dump_response(model_part, response_value)
