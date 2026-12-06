"""The SOS target gamma - D on the product of spheres and the bases of its certificate.

A certificate of ``gamma - D = sum_B v_B^T Q_B v_B + sum_i h_i (|p_i|^2 - 1)`` uses the
parity blocks B of monomials of degree at most ``level`` and multipliers h_i in the even
block of degree at most ``2 * level - 2``.
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial

from ..certify import Polynomial, SignedVolume
from ..combinatorics import OrientedComplex
from .basis import ParityBlocks


class CertificateSearch:
    """The target polynomial and the Gram and multiplier bases for one type and bound."""

    def __init__(self, cx: OrientedComplex, gamma: Fraction, level: int = 2):
        self.cx, self.gamma, self.level = cx, gamma, level
        self.d, self.n = cx.d, cx.n
        self.basis = ParityBlocks(cx.d, cx.n, level)
        self.multiplier_basis = ParityBlocks(cx.d, cx.n, 2 * level - 2).blocks[0]
        self.target = Polynomial({(): gamma}) - SignedVolume(cx).polynomial

    @classmethod
    def for_volume_bound(cls, cx: OrientedComplex, bound: Fraction,
                         level: int = 2) -> CertificateSearch:
        """The search for volume at most ``bound``, that is D at most ``bound * d!``."""
        return cls(cx, bound * factorial(cx.d), level)
