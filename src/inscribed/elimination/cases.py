"""The cases of the campaign: d = 4 with n = 7, 8, 9, 10 vertices.

Each case pins the SHA-256 of Firsching's list, the volume bound every rival is certified
below, and the maximisers, the types that are not eliminated. The bound must lie below the
exact volume of a maximiser.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..store import certificate_dir
from .maximisers import Maximiser


@dataclass(frozen=True)
class Case:
    n: int
    bound: Fraction
    maximisers: tuple[Maximiser, ...]
    data_sha256: str
    d: int = 4

    @property
    def prefix(self) -> str:
        return f"firsching-{self.n}"

    @property
    def results(self) -> Path:
        return certificate_dir(self.d, self.n)

    @property
    def archive(self) -> Path:
        return Path.home() / "Desktop" / f"inscribed-certificates-d{self.d}-n{self.n:02d}"


CASES = {case.n: case for case in (
    Case(7, Fraction(41, 100), (Maximiser.cycle_join(3, 4),),
         "7330dc63010087ec4c9849c5d521a89cc7cb95e41a0c35491aac6b728d251586"),
    Case(8, Fraction(13, 20), (Maximiser.cycle_join(4, 4),),
         "c93aacabfba74b5dd384c6a95d079d9ca6cf2f51c6bd2425a90c9030ae954a0e"),
    Case(9, Fraction(39, 50), (Maximiser.cycle_join(4, 5),),
         "a15bcf242b2a2ff36610e125194bdeb0d671b286c29bbdd21c9a182c03cd5f76"),
    Case(10, Fraction(471, 500), (Maximiser.cycle_join(5, 5),),
         "9a770e1534d987931cef533e3728d79e41d235ab42ad0e8d5e01254607c7442a"),
)}
