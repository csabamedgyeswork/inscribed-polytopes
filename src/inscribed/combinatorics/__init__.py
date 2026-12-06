"""Combinatorial types of simplicial spheres: oriented complexes and builders."""

from .builders import simplex
from .complex import (
    ClosureError,
    CombinatoricsError,
    Facet,
    OrientationError,
    OrientedComplex,
    TopologyError,
    permutation_parity,
)
from .orientation import orient, parse_facets

__all__ = [
    "ClosureError",
    "CombinatoricsError",
    "Facet",
    "OrientationError",
    "OrientedComplex",
    "TopologyError",
    "orient",
    "parse_facets",
    "permutation_parity",
    "simplex",
]
