"""Sum-of-squares certificates for the signed volume: bases, symmetry reduction, the conic
search and exact rounding.

Needs the ``sos`` extra (scs) for the numerical search; the exact verifier lives in
:mod:`inscribed.certify` and has no solver dependency.
"""

from .basis import MomentOrbits, ParityBlocks
from .convexity import DEFAULT_ROUTES, ROUTE_REGISTRY, ROUTES, ConicSolution, ConvexitySearch, Route
from .reduction import ReducedProgram, SymmetryReduction
from .rounding import IntegerRounder
from .search import CertificateSearch
from .symmetry import Symmetry, SymmetryGroup, TypeAutomorphisms
from .types import enumerated_types

__all__ = [
    "DEFAULT_ROUTES",
    "ROUTES",
    "ROUTE_REGISTRY",
    "CertificateSearch",
    "ConicSolution",
    "ConvexitySearch",
    "IntegerRounder",
    "MomentOrbits",
    "ParityBlocks",
    "ReducedProgram",
    "Route",
    "Symmetry",
    "SymmetryGroup",
    "SymmetryReduction",
    "TypeAutomorphisms",
    "enumerated_types",
]
