"""Exact integer arithmetic for the checks, done with numpy int64 on numbers small enough that
no partial sum can overflow.

``exact_matmul`` multiplies integer matrices exactly by splitting every entry into signed
limbs; ``integer_identity`` decides whether the identity of a certificate holds, scaling all
its rationals to integers over their common denominator. Both are exact: they give the same
answer as Python integers and Fractions, and refuse (return None) rather than risk an
overflow.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache
from math import lcm

import numpy as np

from .certificate import ExactCertificate
from .polynomial import Monomial, SignedVolume

_SAFE = 2**40
_TERMS = 2**22


def _limb_bits(inner: int) -> int:
    """The largest L with inner * 2^(2L) < 2^63: every sum of products of two L-bit limbs
    over the inner dimension fits in int64."""
    return (62 - inner.bit_length()) // 2


def _limbs(a: np.ndarray, bits: int) -> list[np.ndarray]:
    """Signed limbs a = sum_p limbs[p] 2^(bits p), each with |limb| < 2^bits, as int64."""
    sign = np.where(a < 0, -1, 1).astype(object)
    mag = np.abs(a).astype(object)
    mask = (1 << bits) - 1
    out = []
    while True:
        out.append((sign * (mag & mask)).astype(np.int64))
        mag = mag >> bits
        if not mag.any():
            return out


def exact_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b exactly, as an object array of Python integers, for integer matrices of any size
    of entry."""
    bits = _limb_bits(a.shape[1])
    out = np.zeros((a.shape[0], b.shape[1]), dtype=object)
    for p, x in enumerate(_limbs(a, bits)):
        for q, y in enumerate(_limbs(b, bits)):
            out += (x @ y).astype(object) * (1 << (bits * (p + q)))
    return out


@lru_cache(maxsize=8)
def _rows(blocks: tuple[tuple[Monomial, ...], ...], multiplier_basis: tuple[Monomial, ...],
          d: int, n: int):
    """Monomial rows of every Gram entry and of every term h_i beta (|p_i|^2 - 1)."""
    rows: dict[Monomial, int] = {}

    def row(m) -> int:
        return rows.setdefault(tuple(sorted(m)), len(rows))

    gram_rows = []
    for block in blocks:
        k = len(block)
        index = np.empty((k, k), dtype=np.int64)
        for i in range(k):
            for j in range(i, k):
                index[i, j] = index[j, i] = row(block[i] + block[j])
        gram_rows.append(index)
    sphere_rows = np.array([[row(beta + (d * i + k, d * i + k)) for k in range(d)] + [row(beta)]
                            for i in range(n) for beta in multiplier_basis], dtype=np.int64)
    return rows, gram_rows, sphere_rows


def integer_identity(cert: ExactCertificate,
                     extra: Sequence[tuple[Fraction, dict[Monomial, Fraction]]] = ()
                     ) -> bool | None:
    """Whether gamma - D - sum v^T Q v - sum h_i (|p_i|^2 - 1) - sum w P vanishes, for the
    (w, P) in ``extra``, computed over the common denominator of all the data; None if a
    scaled number reaches 2^40, so that the int64 sums could not be trusted."""
    if (len(cert.grams) != len(cert.blocks) or len(cert.multipliers) != cert.n
            or any(len(row) != len(cert.multiplier_basis) for row in cert.multipliers)
            or any(len(g) != len(b) or any(len(row) != len(b) for row in g)
                   for g, b in zip(cert.grams, cert.blocks))):
        return None
    signed_volume = SignedVolume.from_facets(cert.facets, cert.d).polynomial.terms
    scalars = [cert.gamma] + [w * c for w, poly in extra for c in poly.values()]
    dens = {x.denominator for g in cert.grams for row in g for x in row}
    dens |= {x.denominator for row in cert.multipliers for x in row}
    dens |= {x.denominator for x in scalars} | {c.denominator for c in signed_volume.values()}
    scale = lcm(*dens)

    def scaled(values) -> np.ndarray | None:
        out = np.array([x.numerator * (scale // x.denominator) for x in values], dtype=object)
        return out.astype(np.int64) if not out.size or np.abs(out).max() < _SAFE else None

    grams: list[np.ndarray] = []
    for gram in cert.grams:
        flat = scaled([x for row in gram for x in row])
        if flat is None:
            return None
        grams.append(flat)
    h = scaled([x for row in cert.multipliers for x in row])
    if h is None:
        return None
    if sum(g.size for g in grams) + (cert.d + 1) * h.size >= _TERMS:
        return None
    rows, gram_rows, sphere_rows = _rows(tuple(tuple(b) for b in cert.blocks),
                                         tuple(cert.multiplier_basis), cert.d, cert.n)
    residual = np.zeros(len(rows), dtype=np.int64)
    for g, index in zip(grams, gram_rows):
        np.subtract.at(residual, index.ravel(), g)
    signs = np.array([1] * cert.d + [-1], dtype=np.int64)
    np.subtract.at(residual, sphere_rows.ravel(), (h[:, None] * signs).ravel())

    outside: dict[Monomial, Fraction] = {}
    polynomial: dict[Monomial, Fraction] = {(): cert.gamma}
    for m, c in signed_volume.items():
        polynomial[m] = polynomial.get(m, Fraction(0)) - c
    for w, poly in extra:
        for m, c in poly.items():
            polynomial[m] = polynomial.get(m, Fraction(0)) - w * c
    for m, c in polynomial.items():
        v = c * scale
        if abs(v) >= _SAFE:
            return None
        if m in rows:
            residual[rows[m]] += int(v)
        elif v:
            outside[m] = outside.get(m, Fraction(0)) + v
    return not residual.any() and not any(outside.values())
