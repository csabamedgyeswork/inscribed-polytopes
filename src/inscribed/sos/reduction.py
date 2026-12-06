"""The symmetry-reduced conic program of the bare route, shared by every type of a case.

Let G be the signed coordinate permutations of determinant one, acting on every vertex
alike. Each g in G leaves D, every |p_i|^2 and the parity-block basis invariant, the last up
to a signed permutation P_g of each block. So if (Q, h, t) is feasible, so is
(P_g^T Q P_g, g h, t), and the average over G is a feasible G-invariant point with the same
margin t: the optimum is attained by invariant Gram matrices. An invariant Q commutes with
P_g for every g fixing a block, so it is block diagonal on the joint +-1 eigenspaces of
commuting involutions of the block's stabiliser, and two eigenspaces mapped onto each other
by some g carry the same reduced block. Writing Q_B = sum U S U^T over those spaces is
therefore a smaller parametrisation that still contains the optimum, and every point of it
is a valid Gram matrix of the original program.

Nothing here is trusted: the solution is expanded back to the full parity blocks and then
rounded and checked exactly like any other. Everything depends only on (d, n, level), so
the program is built once per process and only the right-hand side changes with the type.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

import numpy as np
import scipy.sparse as sp
import scs

from ..certify import Polynomial
from .basis import ParityBlocks
from .symmetry import Symmetry, SymmetryGroup, closure

_R2 = np.sqrt(2.0)


@dataclass(frozen=True)
class SignedPermutation:
    """The matrix P with P e_i = sign[i] e_index[i]."""

    index: np.ndarray
    sign: np.ndarray

    @classmethod
    def identity(cls, k: int) -> SignedPermutation:
        return cls(np.arange(k), np.ones(k, dtype=np.int64))

    def __matmul__(self, other: SignedPermutation) -> SignedPermutation:
        return SignedPermutation(self.index[other.index], self.sign[other.index] * other.sign)

    def __eq__(self, other) -> bool:
        return (np.array_equal(self.index, other.index)
                and np.array_equal(self.sign, other.sign))

    def __hash__(self) -> int:
        return hash((self.index.tobytes(), self.sign.tobytes()))

    def apply(self, columns: np.ndarray) -> np.ndarray:
        out = np.zeros_like(columns)
        out[self.index] = self.sign[:, None] * columns
        return out

    def is_scalar(self) -> bool:
        return (np.array_equal(self.index, np.arange(len(self.index)))
                and len(set(self.sign.tolist())) == 1)


class CoordinateGroup:
    """G acting on the parity blocks: for each element and block, the target block and the
    signed permutation between them."""

    def __init__(self, basis: ParityBlocks, n: int, d: int):
        generators = SymmetryGroup.coordinate_generators(n, d)
        self.elements = sorted(closure(generators, Symmetry.identity(n, d)),
                               key=lambda g: (g.coords, g.signs))
        self.actions: list[list[tuple[int, SignedPermutation]]] = []
        for g in self.elements:
            row = []
            for block in basis.blocks:
                images = [g.apply(m, d) for m in block]
                targets = {basis.position[image][0] for image, _ in images}
                if len(targets) != 1:
                    raise RuntimeError(f"{g} does not map a parity block onto one block")
                row.append((targets.pop(), SignedPermutation(
                    np.array([basis.position[image][1] for image, _ in images]),
                    np.array([s for _, s in images], dtype=np.int64))))
            self.actions.append(row)

    def __len__(self) -> int:
        return len(self.elements)

    def stabiliser(self, block: int) -> list[SignedPermutation]:
        return [row[block][1] for row in self.actions if row[block][0] == block]

    def maps(self, block: int, target: int) -> list[SignedPermutation]:
        return [row[block][1] for row in self.actions if row[block][0] == target]


def eigenspaces(involutions: list[SignedPermutation], k: int) -> list[np.ndarray]:
    """Orthonormal bases of the nonzero joint +-1 eigenspaces of commuting signed
    involutions. Each basis vector is a normalised orbit sum, so the bases are orthonormal."""
    spaces = []
    for chi in product((1, -1), repeat=len(involutions)):
        vectors, seen = [], set()
        for i in range(k):
            v = np.zeros((k, 1))
            v[i] = 1.0
            for p, c in zip(involutions, chi):
                v = (v + c * p.apply(v)) / 2
            support = tuple(np.flatnonzero(np.abs(v[:, 0]) > 1e-12))
            if support and support not in seen:
                seen.add(support)
                vectors.append(v[:, 0] / np.linalg.norm(v))
        if vectors:
            spaces.append(np.array(vectors).T)
    if sum(u.shape[1] for u in spaces) != k:
        raise RuntimeError("the eigenspaces do not span the block")
    return spaces


def split(stabiliser: list[SignedPermutation], k: int) -> list[np.ndarray]:
    """Eigenspaces of commuting involutions chosen greedily to minimise sum of size^3."""
    identity = SignedPermutation.identity(k)
    candidates = list(dict.fromkeys(
        p for p in stabiliser if p @ p == identity and not p.is_scalar()))
    chosen: list[SignedPermutation] = []
    best = k ** 3
    while True:
        pick = None
        for p in candidates:
            if any(p @ c != c @ p for c in chosen):
                continue
            cost = sum(u.shape[1] ** 3 for u in eigenspaces(chosen + [p], k))
            if cost < best:
                pick, best = p, cost
        if pick is None:
            return eigenspaces(chosen, k)
        chosen.append(pick)


@dataclass(frozen=True)
class ReducedCone:
    """One reduced Gram block S shared by every copy: Q_block += U S U^T for each copy."""

    size: int
    copies: tuple[tuple[int, np.ndarray], ...]


class SymmetryReduction:
    """The reduced cones of the parity blocks of degree ``level`` in d*n variables."""

    def __init__(self, d: int, n: int, level: int = 2):
        self.d, self.n, self.level = d, n, level
        self.basis = ParityBlocks(d, n, level)
        self.group = CoordinateGroup(self.basis, n, d)
        spaces = [(b, u) for b, block in enumerate(self.basis.blocks)
                  for u in split(self.group.stabiliser(b), len(block))]
        self.cones = self._tie(spaces)

    def _tie(self, spaces: list[tuple[int, np.ndarray]]) -> list[ReducedCone]:
        """Group the spaces into orbits; a copy's basis is the image of its orbit's first."""
        cones, used = [], [False] * len(spaces)
        for s, (block, u) in enumerate(spaces):
            if used[s]:
                continue
            copies = [(block, u)]
            for t in range(s + 1, len(spaces)):
                target, v = spaces[t]
                if used[t] or v.shape[1] != u.shape[1]:
                    continue
                for p in self.group.maps(block, target):
                    image = p.apply(u)
                    with np.errstate(all="ignore"):
                        inside = np.allclose(v @ (v.T @ image), image)
                    if inside:
                        copies.append((target, image))
                        used[t] = True
                        break
            cones.append(ReducedCone(u.shape[1], tuple(copies)))
        return cones

    @property
    def sizes(self) -> list[int]:
        return [c.size for c in self.cones]


@dataclass(frozen=True)
class ReducedSolution:
    margin: float
    iterations: int
    status: str
    grams: list[np.ndarray]
    h: np.ndarray


class ReducedProgram:
    """maximise t subject to gamma - D = sum_B v_B^T Q_B v_B + sum_i h_i (|p_i|^2 - 1) with
    Q_B = sum U S U^T, every S - t I positive semidefinite and t <= 1. A, the cones and c are
    the same for every type of the case; ``solve`` only sets b."""

    def __init__(self, reduction: SymmetryReduction, *, max_iters: int = 50_000):
        self.reduction, self.max_iters = reduction, max_iters
        d, n = reduction.d, reduction.n
        blocks = [[tuple(m) for m in b] for b in reduction.basis.blocks]
        self.multiplier_basis = ParityBlocks(d, n, 2 * reduction.level - 2).blocks[0]
        mbasis = [tuple(m) for m in self.multiplier_basis]
        rows: dict[tuple[int, ...], int] = {}

        def row(m: tuple[int, ...]) -> int:
            return rows.setdefault(tuple(sorted(m)), len(rows))

        monomial = []
        for block in blocks:
            k = len(block)
            index = np.empty((k, k), dtype=np.int64)
            for i in range(k):
                for j in range(i, k):
                    index[i, j] = index[j, i] = row(block[i] + block[j])
            monomial.append(index)

        er: list[np.ndarray] = []
        ec: list[np.ndarray] = []
        ev: list[np.ndarray] = []
        col = 0
        self.svec: list[tuple[int, int]] = []
        for cone in reduction.cones:
            pairs = [(i, j) for j in range(cone.size) for i in range(j, cone.size)]
            for index_of_block, u in cone.copies:
                support = [np.flatnonzero(np.abs(u[:, r]) > 1e-12) for r in range(cone.size)]
                for p, (i, j) in enumerate(pairs):
                    a, b = support[i], support[j]
                    weight = np.outer(u[a, i], u[b, j]) * (1.0 if i == j else _R2)
                    er.append(monomial[index_of_block][np.ix_(a, b)].ravel())
                    ec.append(np.full(weight.size, col + p))
                    ev.append(weight.ravel())
            self.svec.append((col, cone.size))
            col += len(pairs)
        self.h_col = col
        for i in range(n):
            for slot, beta in enumerate(mbasis):
                c = col + i * len(mbasis) + slot
                sphere = [row(beta + (d * i + k, d * i + k)) for k in range(d)]
                er.append(np.array(sphere + [row(beta)]))
                ec.append(np.full(d + 1, c))
                ev.append(np.array([1.0] * d + [-1.0]))
        col += n * len(mbasis)
        self.t_col = col
        nx = col + 1

        a_eq = sp.csr_matrix((np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))),
                             shape=(len(rows), nx))
        a_eq.sum_duplicates()
        a_eq.data[np.abs(a_eq.data) < 1e-12] = 0
        a_eq.eliminate_zeros()
        self.rows = rows
        self.live = np.flatnonzero(np.diff(a_eq.indptr))
        a_eq = a_eq[self.live]
        self.nz = a_eq.shape[0]

        psd, r = [], 0
        for start, k in self.svec:
            idx = 0
            for j in range(k):
                for i in range(j, k):
                    psd.append((r + idx, start + idx, -1.0))
                    if i == j:
                        psd.append((r + idx, self.t_col, 1.0))
                    idx += 1
            r += k * (k + 1) // 2
        pr, pc, pv = zip(*psd)
        a_psd = sp.csr_matrix((pv, (pr, pc)), shape=(r, nx))
        a_lin = sp.csr_matrix(([1.0], ([0], [self.t_col])), shape=(1, nx))
        self.a = sp.vstack([a_eq, a_lin, a_psd]).tocsc()
        self.cones = {"z": self.nz, "l": 1, "s": [k for _, k in self.svec]}
        self.c = np.zeros(nx)
        self.c[self.t_col] = -1.0

    @classmethod
    @cache
    def shared(cls, d: int, n: int, level: int = 2) -> ReducedProgram:
        """One program per (d, n, level) and process."""
        return cls(SymmetryReduction(d, n, level))

    def rhs(self, target: Polynomial) -> np.ndarray:
        full = np.zeros(len(self.rows))
        for m, c in target.terms.items():
            full[self.rows[tuple(m)]] = float(c)
        if np.setdiff1d(np.flatnonzero(full), self.live).size:
            raise RuntimeError("the target has a monomial no reduced column reaches")
        b = np.zeros(self.a.shape[0])
        b[:self.nz] = full[self.live]
        b[self.nz] = 1.0
        return b

    def solve(self, target: Polynomial, eps: float) -> ReducedSolution:
        """SCS, single-threaded from a cold start; deterministic for a fixed build. The solver
        is built afresh each time: one reused through ``update`` carries state between solves
        and does not reproduce a fresh solve bit for bit."""
        solver = scs.SCS({"A": self.a, "b": self.rhs(target), "c": self.c}, self.cones,
                         eps_abs=eps, eps_rel=eps, max_iters=self.max_iters, verbose=False)
        sol = solver.solve(warm_start=False)
        grams, h = self.expand(sol["x"])
        return ReducedSolution(float(sol["x"][self.t_col]), int(sol["info"]["iter"]),
                               str(sol["info"]["status"]), grams, h)

    def expand(self, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """The full Gram blocks Q_B = sum U S U^T and the multipliers h."""
        blocks = self.reduction.basis.blocks
        grams = [np.zeros((len(b), len(b))) for b in blocks]
        for (start, k), cone in zip(self.svec, self.reduction.cones):
            s = np.zeros((k, k))
            idx = start
            for j in range(k):
                for i in range(j, k):
                    s[i, j] = s[j, i] = x[idx] if i == j else x[idx] / _R2
                    idx += 1
            for block, u in cone.copies:
                # Accelerate's BLAS raises spurious floating-point warnings on finite input
                with np.errstate(all="ignore"):
                    grams[block] += u @ s @ u.T
        h = x[self.h_col:self.t_col].reshape(self.reduction.n, len(self.multiplier_basis))
        return grams, h
