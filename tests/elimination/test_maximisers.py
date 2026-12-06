"""Tests for the maximisers: explicit rational inscribed polytopes whose type is not
eliminated and whose exact volume bounds the maximum from below, joins of cycles or not."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from fractions import Fraction
from math import pi, sin
from pathlib import Path

import numpy as np
import pytest

from inscribed.elimination import (
    CASES,
    BelowMaximiser,
    ConvexCampaign,
    Ledger,
    Maximiser,
    TypeCatalogue,
    is_cycle_join,
    winners,
)
from inscribed.elimination.catalogue import ExactHull, rational_points
from inscribed.elimination.maximisers import circle_point, sphere_point
from inscribed.enumeration import FirschingSource

LINES = FirschingSource()._lines(8)
CROSS, OTHER = 23, 26


def random_maximiser(seed: int = 1) -> Maximiser:
    """Eight random points on the sphere; with seed 1 of the type of firsching-8-26, with
    seed 2 of firsching-8-16, neither a join."""
    x = np.random.default_rng(seed).normal(size=(8, 4))
    return Maximiser.near("random", (x / np.linalg.norm(x, axis=1)[:, None]).tolist(), 1000)


class TestPoints(unittest.TestCase):
    def test_exactly_on_the_sphere(self):
        self.assertEqual(sum(c * c for c in circle_point(2.0)), 1)
        self.assertEqual(sum(c * c for c in sphere_point([0.5, -0.5, 0.5, -0.5])), 1)

    def test_off_the_sphere_is_rejected(self):
        with self.assertRaises(ValueError):
            Maximiser("bad", ((Fraction(1), Fraction(1), Fraction(0), Fraction(0)),))


class TestCycleJoin(unittest.TestCase):
    def test_volume_is_exact_and_near_the_regular_join(self):
        for m, k in [(3, 4), (4, 4), (4, 5), (5, 5)]:
            v = Maximiser.cycle_join(m, k).volume
            self.assertIsInstance(v, Fraction)
            self.assertAlmostEqual(float(v), m * k / 24 * sin(2 * pi / m) * sin(2 * pi / k),
                                   places=10)

    def test_type_is_the_join(self):
        m = Maximiser.cycle_join(4, 5)
        self.assertTrue(is_cycle_join(m.facets, 9, 4, 5))

    def test_matches_only_the_cross_polytope(self):
        m = Maximiser.cycle_join(4, 4)
        hits = [k for k, s in enumerate(LINES)
                if m.matches(ExactHull(rational_points(s)).facets(), 8)]
        self.assertEqual(hits, [CROSS])
        self.assertFalse(m.matches(ExactHull(rational_points(LINES[0])).facets(), 8))

    def test_pickles_with_its_type(self):
        m = Maximiser.cycle_join(3, 4)
        self.assertEqual(pickle.loads(pickle.dumps(m)).form, m.form)


class TestThreshold(unittest.TestCase):
    def test_below_some_maximiser(self):
        cross = Maximiser.cycle_join(4, 4)
        below = BelowMaximiser((cross,))
        self.assertTrue(below(Fraction(13, 20)))
        self.assertFalse(below(Fraction(2, 3)))
        self.assertTrue(BelowMaximiser((random_maximiser(), cross))(Fraction(13, 20)))
        self.assertFalse(BelowMaximiser((random_maximiser(),))(Fraction(13, 20)))

    def test_every_case_bound_is_below_its_maximiser(self):
        for n, case in CASES.items():
            with self.subTest(n=n):
                self.assertTrue(BelowMaximiser(case.maximisers)(case.bound))
                self.assertTrue(all(m.n == n for m in case.maximisers))

    def test_campaign_rejects_a_bound_above_every_maximiser(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalogue = TypeCatalogue(Path(tmp), "firsching-8", 4, 8)
            with self.assertRaises(ValueError):
                ConvexCampaign(catalogue, Ledger(Path(tmp), catalogue), Fraction(2, 3),
                               CASES[8].maximisers)


class TestSeveralMaximisers(unittest.TestCase):
    """A case whose maximisers are the cross-polytope and a type that is not a join: both
    are winners, and only the other types are rivals."""

    PICKS = [0, 1, OTHER, CROSS]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.catalogue = TypeCatalogue(self.root / "types", "firsching-8", 4, 8)
        self.catalogue.build([LINES[k] for k in self.PICKS], log=lambda _: None)
        self.maximisers = (Maximiser.cycle_join(4, 4), random_maximiser())

    def tearDown(self):
        self.tmp.cleanup()

    def test_audit_finds_both(self):
        audit = self.catalogue.audit(self.maximisers)
        self.assertEqual(audit["winners"], ["firsching-8-2", "firsching-8-3"])
        self.assertEqual(sorted(audit["maximisers"].values()),
                         [["firsching-8-2"], ["firsching-8-3"]])

    def test_audit_without_a_match_has_no_winners(self):
        audit = self.catalogue.audit((random_maximiser(2),))
        self.assertIsNone(audit["winners"])
        self.assertIsNone(winners(audit))

    def test_old_audit_form_is_read(self):
        self.assertEqual(winners({"winner": "firsching-10-11"}), ["firsching-10-11"])
        self.assertIsNone(winners({"winner": None}))

    @pytest.mark.slow
    def test_campaign_skips_both(self):
        campaign = ConvexCampaign(self.catalogue, Ledger(self.root / "ledger", self.catalogue),
                                  Fraction(13, 20), self.maximisers, workers=2,
                                  log=lambda _: None)
        self.assertEqual(campaign.run(self.catalogue.labels()), {"proved": 2, "winner": 2})
        audit = self.catalogue.audit(self.maximisers)
        self.assertEqual(campaign.rivals(audit), ["firsching-8-0", "firsching-8-1"])
        self.assertTrue(campaign.complete(audit))
