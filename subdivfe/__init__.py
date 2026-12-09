"""subdivfe - Catmull-Clark control cage -> FE shell mesh on the limit surface
(Kratos mdpa) with the exact linear map  x_fem = P x_cage."""
from .cage import Cage, CageError
from .limit import LimitEvaluator
from .uniform import UniformMesh

__version__ = "0.1.0"
__all__ = ["Cage", "CageError", "LimitEvaluator", "UniformMesh"]
