"""Moment relaxations and exact sum-of-squares certificates for the signed volume.

Needs the ``sos`` extra (cvxpy, clarabel, scs) for the numerical search; the
exact verifier lives in :mod:`inscribed.certify` and has no solver dependency.
"""

from .basis import MomentOrbits, ParityBlocks
from .convexity import DEFAULT_ROUTES, ROUTE_REGISTRY, ROUTES, ConicSolution, ConvexitySearch, Route
from .reduction import ReducedProgram, SymmetryReduction
from .relaxation import MomentRelaxation, RelaxationResult, SolverSettings
from .rounding import CertificateRounder, IntegerRounder
from .search import CertificateSearch, FloatCertificate
from .store import CertificateStore
from .symmetry import Symmetry, SymmetryGroup, TypeAutomorphisms
from .types import enumerated_types

__all__ = [
    "DEFAULT_ROUTES",
    "ROUTES",
    "ROUTE_REGISTRY",
    "CertificateRounder",
    "IntegerRounder",
    "ConicSolution",
    "ConvexitySearch",
    "CertificateSearch",
    "CertificateStore",
    "FloatCertificate",
    "MomentOrbits",
    "MomentRelaxation",
    "ParityBlocks",
    "ReducedProgram",
    "RelaxationResult",
    "Route",
    "SolverSettings",
    "Symmetry",
    "SymmetryGroup",
    "SymmetryReduction",
    "TypeAutomorphisms",
    "enumerated_types",
]
