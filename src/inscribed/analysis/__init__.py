"""Post-hoc analysis: validation, symmetry and gauge fixing."""

from .gauge import GaugeFrame, free_parameter_count, gauge_dimension
from .symmetry import SymmetryDetector, SymmetryReport
from .validation import (
    Composite,
    ConvexPosition,
    Gauge,
    PropertyZ,
    ValidationReport,
    Validator,
)

__all__ = [
    "Composite",
    "ConvexPosition",
    "Gauge",
    "GaugeFrame",
    "PropertyZ",
    "SymmetryDetector",
    "SymmetryReport",
    "ValidationReport",
    "Validator",
    "free_parameter_count",
    "gauge_dimension",
]
