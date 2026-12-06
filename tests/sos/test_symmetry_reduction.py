"""Tests for inscribed.sos.reduction and the routes of inscribed.sos.convexity: the reduced
cones partition every parity block, the reduced program reaches the optimum of the full one,
its certificates pass the exact checks, the integer rounding equals the Fraction rounding,
and the routes are tried in order."""

from __future__ import annotations

import gzip
import json
import unittest
from fractions import Fraction

import numpy as np

from inscribed.certify import ConvexityVerifier, ExactCertificate, cyclic_types
from inscribed.combinatorics import OrientedComplex
from inscribed.elimination import AtMost, prove
from inscribed.sos import (
    DEFAULT_ROUTES,
    ROUTE_REGISTRY,
    ROUTES,
    ConvexitySearch,
    ReducedProgram,
    SymmetryReduction,
)
from inscribed.sos.convexity import route
from inscribed.store import certificate_dir

STORED = ExactCertificate.from_json(json.loads(gzip.decompress(
    (certificate_dir(4, 7) / "cyclic-4-7.certificate.json.gz").read_bytes())))
CYCLIC = OrientedComplex(4, 7, tuple(tuple(f) for f in STORED.facets))
BOUND = STORED.volume_bound


class TestSymmetryReduction(unittest.TestCase):
    def test_cone_sizes(self):
        for n, sizes in ((7, [29, 28, 7, 28, 21, 21]), (10, [56, 55, 10, 55, 45, 45])):
            reduction = SymmetryReduction(4, n)
            self.assertEqual(len(reduction.group), 192)
            self.assertEqual(reduction.sizes, sizes)

    def test_copies_partition_every_block(self):
        """Every copy has orthonormal columns, and on each block the projections of its
        copies add up to the identity: Q = sum U S U^T loses no direction."""
        reduction = SymmetryReduction(4, 7)
        blocks = reduction.basis.blocks
        total = [np.zeros((len(b), len(b))) for b in blocks]
        for cone in reduction.cones:
            for block, u in cone.copies:
                with np.errstate(all="ignore"):  # Accelerate warns spuriously on finite input
                    np.testing.assert_allclose(u.T @ u, np.eye(cone.size), atol=1e-12)
                    total[block] += u @ u.T
        for t in total:
            np.testing.assert_allclose(t, np.eye(len(t)), atol=1e-12)


class TestReducedProgram(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = ConvexitySearch(CYCLIC, BOUND, "cyclic-4-7")
        cls.verifier = ConvexityVerifier(resolvers=(cyclic_types,), threshold=AtMost(BOUND))

    def test_same_optimum_as_the_full_program(self):
        bare = self.search.solve("bare")
        fine = self.search.solve("sym-fine")
        self.assertGreater(bare.margin, 0)
        self.assertAlmostEqual(fine.margin, bare.margin, delta=1e-3)

    def test_shared_program(self):
        self.assertIs(ReducedProgram.shared(4, 7), ReducedProgram.shared(4, 7))

    def test_sym_certificate_passes(self):
        cc = self.search.round_exact(self.search.solve("sym"), "sym")
        self.assertEqual(cc.multipliers, ())
        self.assertTrue(self.verifier.check(cc).ok)

    def test_integer_rounding_equals_fraction_rounding(self):
        for name in ("sym", "bare"):
            solution = self.search.solve(name)
            fast = self.search.round_exact(solution, name)
            reference = self.search.round_fractions(solution, [])
            self.assertEqual(fast.digest(), reference.digest())

    def test_deterministic(self):
        first = self.search.round_exact(self.search.solve("sym"), "sym")
        again = self.search.round_exact(self.search.solve("sym"), "sym")
        self.assertEqual(first.digest(), again.digest())


class TestRoutes(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(ROUTES, ("sym", "sym-fine", "bare", "convex"))
        self.assertEqual(DEFAULT_ROUTES, ROUTES)
        self.assertEqual([name for name in ROUTES if route(name).convexity], ["convex"])
        self.assertEqual([name for name in ROUTES if ROUTE_REGISTRY[name].reduced],
                         ["sym", "sym-fine"])
        with self.assertRaises(ValueError):
            route("fast")

    def test_first_passing_route_wins(self):
        verifier = ConvexityVerifier(resolvers=(cyclic_types,), threshold=AtMost(BOUND))
        proof = prove(CYCLIC, "cyclic-4-7", BOUND, ("sym", "bare"), verifier)
        self.assertEqual(proof.route, "sym")
        self.assertEqual([name for name, _ in proof.attempts], ["sym"])

    def test_falls_back_in_order(self):
        """A threshold no certificate meets: every route is tried, in order, and none wins."""
        verifier = ConvexityVerifier(resolvers=(cyclic_types,),
                                     threshold=AtMost(Fraction(1, 10)))
        proof = prove(CYCLIC, "cyclic-4-7", BOUND, ("sym", "sym-fine", "bare"), verifier)
        self.assertIsNone(proof.certificate)
        self.assertEqual([name for name, _ in proof.attempts], ["sym", "sym-fine", "bare"])
