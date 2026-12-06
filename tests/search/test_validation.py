import unittest

import numpy as np

from inscribed.analysis import (
    Composite,
    ConvexPosition,
    Gauge,
    GaugeFrame,
    PropertyZ,
    ValidationReport,
    Validator,
)
from inscribed.catalog import OrthogonalPolygonPair
from inscribed.geometry import oriented_hull
from inscribed.optimality import OptimalityConditions
from inscribed.search import FixedTypeAscent, MultiStartSearch, RandomInitializer
from inscribed.volume import VolumeFunctional


class PairFixture(unittest.TestCase):
    """The n = 9 maximiser: a square and a regular pentagon in orthogonal planes."""

    def setUp(self):
        self.family = OrthogonalPolygonPair()
        self.pts = self.family.build(m=4, k=5)
        self.cx = oriented_hull(self.pts)


class TestConvexPosition(PairFixture):
    def test_accepts_the_maximiser(self):
        report = ConvexPosition(self.cx).check(self.pts)
        self.assertTrue(report.ok)
        self.assertGreater(report.metrics["min_support_margin"], 0.1)
        self.assertAlmostEqual(report.metrics["hull_volume"],
                               self.family.closed_form_volume(m=4, k=5), places=9)

    def test_rejects_points_whose_hull_is_another_type(self):
        """Relabelling a square vertex as a pentagon vertex keeps the hull but not the type."""
        relabelled = self.pts[[4, 1, 2, 3, 0, 5, 6, 7, 8]]
        self.assertFalse(ConvexPosition(self.cx).check(relabelled).ok)

    def test_without_complex_checks_convexity_only(self):
        self.assertTrue(ConvexPosition().check(self.pts).ok)


class TestOtherValidators(PairFixture):
    def test_property_z_validator(self):
        conditions = OptimalityConditions(VolumeFunctional.build(self.cx))
        self.assertTrue(PropertyZ(conditions).check(self.pts).ok)
        shifted = self.pts.copy()
        shifted[0] = np.array([0.6, 0.0, 0.8, 0.0])
        self.assertFalse(PropertyZ(conditions).check(shifted).ok)

    def test_gauge_validator(self):
        frame = GaugeFrame.default(self.cx)
        framed = frame.transform(self.pts)
        self.assertTrue(Gauge(frame).check(framed).ok)
        self.assertFalse(Gauge(frame).check(self.pts).ok)

    def test_composite_reports_first_failure(self):
        conditions = OptimalityConditions(VolumeFunctional.build(self.cx))
        frame = GaugeFrame.default(self.cx)
        both = Composite(ConvexPosition(self.cx), PropertyZ(conditions))
        self.assertTrue(both.check(self.pts).ok)
        bad = self.pts.copy()
        bad[0] = np.array([0.6, 0.0, 0.8, 0.0])
        self.assertFalse(both.check(bad).ok)
        framed = frame.transform(self.pts)
        self.assertTrue(Composite(Gauge(frame), ConvexPosition(self.cx)).check(framed).ok)


class RejectAll(Validator):
    def check(self, points: np.ndarray) -> ValidationReport:
        return ValidationReport(False, "rejected by stub", {})


class TestValidatorInjection(PairFixture):
    def test_rejecting_validator_stops_the_search(self):
        search = MultiStartSearch(
            FixedTypeAscent(self.cx), RandomInitializer(4, self.cx.n, seed=0), RejectAll()
        )
        with self.assertRaises(RuntimeError):
            search.run(10)

    def test_search_without_validator_accepts_everything(self):
        search = MultiStartSearch(FixedTypeAscent(self.cx),
                                  RandomInitializer(4, self.cx.n, seed=0))
        res = search.run(10)
        self.assertEqual(res.info["rejected"], 0)


if __name__ == "__main__":
    unittest.main()
