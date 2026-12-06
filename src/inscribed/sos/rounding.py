"""Round a floating-point certificate to rationals, then repair the identity exactly."""

from __future__ import annotations

from fractions import Fraction
from functools import cache

import numpy as np

from ..certify import Polynomial
from .basis import ParityBlocks
from .search import CertificateSearch

_INT64_SAFE = 2**40
_INT64_TERMS = 2**22


class IntegerRounder:
    """The rounding and repair of ``ConvexitySearch.round_exact`` without convexity terms, on
    integer numerators over N = 2 * denominator: every rounded entry is k / denominator and
    every repair share is r or r / 2 with r a multiple of 1 / denominator. It gives the same
    rational certificate entry for entry. The index maps depend only on (d, n, level)."""

    def __init__(self, d: int, n: int, level: int = 2, denominator: int = 10**9):
        self.d, self.n, self.denominator, self.scale = d, n, denominator, 2 * denominator
        basis = ParityBlocks(d, n, level)
        multiplier_basis = ParityBlocks(d, n, 2 * level - 2).blocks[0]
        self.position = basis.position
        rows: dict[tuple[int, ...], int] = {}

        def row(m: tuple[int, ...]) -> int:
            return rows.setdefault(tuple(sorted(m)), len(rows))

        self.gram_rows = []
        for block in basis.blocks:
            k = len(block)
            index = np.empty((k, k), dtype=np.int64)
            for i in range(k):
                for j in range(i, k):
                    index[i, j] = index[j, i] = row(block[i] + block[j])
            self.gram_rows.append(index)
        sphere_rows, signs = [], [1] * d + [-1]
        for i in range(n):
            for beta in multiplier_basis:
                sphere_rows.append([row(beta + (d * i + k, d * i + k)) for k in range(d)]
                                   + [row(beta)])
        self.sphere_rows = np.array(sphere_rows, dtype=np.int64)
        self.sphere_signs = np.array(signs, dtype=np.int64)
        self.rows = rows
        self.monomials = [m for m, _ in sorted(rows.items(), key=lambda item: item[1])]

    @classmethod
    @cache
    def shared(cls, d: int, n: int, level: int = 2, denominator: int = 10**9) -> IntegerRounder:
        return cls(d, n, level, denominator)

    def _target(self, target: Polynomial) -> np.ndarray | None:
        out = np.zeros(len(self.rows), dtype=np.int64)
        for m, c in target.terms.items():
            v = c * self.denominator
            if v.denominator != 1 or abs(2 * v) >= _INT64_SAFE or tuple(m) not in self.rows:
                return None
            out[self.rows[tuple(m)]] = 2 * int(v)
        return out

    def residual(self, target: np.ndarray, grams: list[np.ndarray], h: np.ndarray) -> np.ndarray:
        """N (gamma - D - sum v^T Q v - sum h_i (|p_i|^2 - 1)) per monomial row. Every entry
        is below 2^40 and there are fewer than 2^22 terms in all, so the int64 sums are exact;
        every entry is even, so the residual is too."""
        out = target.copy()
        for gram, index in zip(grams, self.gram_rows):
            np.subtract.at(out, index.ravel(), gram.ravel())
        np.subtract.at(out, self.sphere_rows.ravel(),
                       (h.ravel()[:, None] * self.sphere_signs).ravel())
        return out

    def round(self, search: CertificateSearch, grams: list[np.ndarray], h: np.ndarray
              ) -> tuple[list[list[list[Fraction]]], list[list[Fraction]]] | None:
        """The repaired Gram blocks and multipliers as Fractions, or None if some number does
        not fit, in which case the caller rounds with Fractions."""
        target = self._target(search.target)
        q = [2 * np.rint((g + g.T) / 2 * self.denominator) for g in grams]
        hq = 2 * np.rint(h * self.denominator)
        if (target is None or max(np.abs(x).max() for x in q + [hq]) >= _INT64_SAFE
                or sum(x.size for x in q) + (self.d + 1) * hq.size >= _INT64_TERMS):
            return None
        q = [x.astype(np.int64) for x in q]
        hq = hq.astype(np.int64)
        residual = self.residual(target, q, hq)
        for r in np.flatnonzero(residual):
            monomial = self.monomials[r]
            half = len(monomial) // 2
            block_a, i = self.position[monomial[:half]]
            block_b, j = self.position[monomial[half:]]
            if block_a != block_b:
                raise RuntimeError(f"residual monomial {monomial} fits no Gram block")
            v = int(residual[r])
            if i == j:
                q[block_a][i, i] += v
            else:
                q[block_a][i, j] += v // 2
                q[block_a][j, i] += v // 2
        if max(np.abs(x).max() for x in q) >= _INT64_SAFE:
            return None

        def fractions(matrix):
            return [[Fraction(int(x), self.scale) for x in row] for row in matrix.tolist()]

        return [fractions(x) for x in q], fractions(hq)
