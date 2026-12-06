"""Sources of combinatorial types: Firsching's realisations of the simplicial 4-polytopes."""

from .base import DATA_DIR, ROOT, ComplexSource, TypeRecord
from .firsching import FirschingSource

__all__ = [
    "DATA_DIR",
    "ROOT",
    "ComplexSource",
    "FirschingSource",
    "TypeRecord",
]
