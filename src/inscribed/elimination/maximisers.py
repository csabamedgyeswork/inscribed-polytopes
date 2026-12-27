"""The types a campaign does not eliminate, each given by an explicit inscribed polytope.

A ``Maximiser`` is a configuration of rational points exactly on the unit sphere. Its exact
hull fixes a combinatorial type, recognised in a catalogue by canonical form, so any type can
be one, not only joins of cycles. Its exact volume is a rational lower bound on the maximum
volume, so a campaign at a bound below it shows that no other type attains the maximum. A
case may have several maximisers: the rivals are then the types matching none of them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import factorial, pi, tan

from .catalogue import ExactHull, canonical_form

DENOMINATOR = 10**6


def _determinant(rows: list[list[Fraction]]) -> Fraction:
    a = [row[:] for row in rows]
    out = Fraction(1)
    for k in range(len(a)):
        pivot = next((r for r in range(k, len(a)) if a[r][k] != 0), None)
        if pivot is None:
            return Fraction(0)
        if pivot != k:
            a[k], a[pivot] = a[pivot], a[k]
            out = -out
        out *= a[k][k]
        for i in range(k + 1, len(a)):
            factor = a[i][k] / a[k][k]
            for j in range(k, len(a)):
                a[i][j] -= factor * a[k][j]
    return out


def circle_point(angle: float, denominator: int = DENOMINATOR) -> tuple[Fraction, Fraction]:
    """A rational point exactly on the unit circle near the given angle, with t a rational
    approximation of tan(angle / 2): ((1 - t^2) / (1 + t^2), 2t / (1 + t^2))."""
    t = Fraction(tan(angle / 2)).limit_denominator(denominator)
    return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)


def sphere_point(x: Sequence[float], denominator: int = DENOMINATOR) -> tuple[Fraction, ...]:
    """A rational point exactly on the unit sphere near x: the stereographic coordinates
    u = x' / (1 - x_d) are rounded, and (2u, |u|^2 - 1) / (|u|^2 + 1) is exact."""
    u = [Fraction(c / (1 - x[-1])).limit_denominator(denominator) for c in x[:-1]]
    s = sum((c * c for c in u), Fraction(0))
    return (*(2 * c / (s + 1) for c in u), (s - 1) / (s + 1))


@dataclass(frozen=True)
class Maximiser:
    name: str
    points: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        if any(sum(x * x for x in p) != 1 for p in self.points):
            raise ValueError(f"{self.name}: a point is not exactly on the unit sphere")

    @property
    def n(self) -> int:
        return len(self.points)

    @cached_property
    def facets(self) -> tuple[tuple[int, ...], ...]:
        return ExactHull(list(self.points)).facets()

    @cached_property
    def form(self) -> tuple[int, ...]:
        return canonical_form(self.facets, self.n)

    @cached_property
    def volume(self) -> Fraction:
        """Exactly: the sum over facets of the simplices with the centroid, an interior
        point."""
        d = len(self.points[0])
        c = [sum((p[i] for p in self.points), Fraction(0)) / self.n for i in range(d)]
        total = sum((abs(_determinant([[self.points[v][i] - c[i] for i in range(d)]
                                       for v in f])) for f in self.facets), Fraction(0))
        return total / factorial(d)

    def matches(self, facets: Iterable[Iterable[int]], n: int) -> bool:
        return n == self.n and canonical_form(facets, n) == self.form

    def describe(self) -> dict:
        return {"name": self.name, "volume": str(self.volume),
                "volume_float": float(self.volume)}

    @classmethod
    def near(cls, name: str, points: Sequence[Sequence[float]],
             denominator: int = DENOMINATOR) -> Maximiser:
        """The rational inscribed configuration nearest a numerical one; no point may be the
        pole (0, ..., 0, 1)."""
        return cls(name, tuple(sphere_point(p, denominator) for p in points))

    @classmethod
    def cycle_join(cls, m: int, k: int, denominator: int = DENOMINATOR) -> Maximiser:
        """Near-regular m- and k-gons in orthogonal planes, vertices 0..m-1 and m..m+k-1:
        the join of an m-cycle and a k-cycle, of volume near (mk/24) sin(2pi/m) sin(2pi/k)."""
        def polygon(size: int) -> list[tuple[Fraction, Fraction]]:
            return [circle_point(2 * pi * j / size + 0.1, denominator) for j in range(size)]

        zero = Fraction(0)
        points = [(x, y, zero, zero) for x, y in polygon(m)]
        points += [(zero, zero, x, y) for x, y in polygon(k)]
        return cls(f"join of a {m}-cycle and a {k}-cycle", tuple(points))

    @classmethod
    def triangle_diameters(cls, denominator: int = DENOMINATOR) -> Maximiser:
        """A near-regular triangle in the plane of e_1, e_2 and the diameters [-e_k, e_k],
        k = 3, 4, 5, vertices 0..2 and 3..8: the direct sum of a triangle and three segments,
        of volume near sqrt(3)/10."""
        zero, one = Fraction(0), Fraction(1)
        points: list[tuple[Fraction, ...]] = [
            (x, y, zero, zero, zero)
            for x, y in (circle_point(2 * pi * j / 3 + 0.1, denominator) for j in range(3))]
        for k in range(2, 5):
            for sign in (one, -one):
                points.append(tuple(sign if i == k else zero for i in range(5)))
        return cls("direct sum of a triangle and three segments", tuple(points))


@dataclass(frozen=True)
class BelowMaximiser:
    """The verifier threshold: a certified bound is below the volume of some maximiser, so
    the type it bounds is not optimal. A class rather than a closure so that it pickles."""

    maximisers: tuple[Maximiser, ...]

    def __call__(self, bound: Fraction) -> bool:
        return any(bound < m.volume for m in self.maximisers)
