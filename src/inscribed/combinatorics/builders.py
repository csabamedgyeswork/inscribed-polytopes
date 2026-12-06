"""Canonical small complexes used across tests and scripts."""

from __future__ import annotations

from .complex import OrientedComplex


def simplex(d: int) -> OrientedComplex:
    """Boundary of the ``d``-simplex: ``d + 1`` vertices in ``R^d``."""
    verts = tuple(range(d + 1))
    facets = []
    for k in range(d + 1):
        f = verts[:k] + verts[k + 1 :]
        if k % 2 == 1:
            f = f[:-2] + (f[-1], f[-2])
        facets.append(f)
    return OrientedComplex(d=d, n=d + 1, facets=tuple(facets))
