"""Maximum-volume polytopes inscribed in the unit sphere of R^4.

See papers/ for the mathematics and README.md for the commands.
"""

from .analysis import (
    ConvexPosition,
    GaugeFrame,
    SymmetryDetector,
    SymmetryReport,
    free_parameter_count,
)
from .combinatorics import CombinatoricsError, OrientedComplex, simplex
from .geometry import hull_volume
from .optimality import OptimalityConditions
from .volume import VolumeFunctional

__all__ = [
    "CombinatoricsError",
    "ConvexPosition",
    "GaugeFrame",
    "OptimalityConditions",
    "OrientedComplex",
    "SymmetryDetector",
    "SymmetryReport",
    "VolumeFunctional",
    "free_parameter_count",
    "hull_volume",
    "simplex",
]
