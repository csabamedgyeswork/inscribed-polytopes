import unittest

from inscribed.analysis import SymmetryDetector
from inscribed.catalog import CrossPolytope, OrthogonalPolygonPair, RegularSimplex


class TestSymmetryDetection(unittest.TestCase):
    def test_regular_simplex_group_order(self):
        self.assertEqual(SymmetryDetector().analyze(RegularSimplex().build(d=4)).order, 120)

    def test_cross_polytope_group_order(self):
        self.assertEqual(SymmetryDetector().analyze(CrossPolytope().build(d=4)).order, 384)

    def test_pentagon_square_pair(self):
        report = SymmetryDetector().analyze(OrthogonalPolygonPair().build(m=4, k=5))
        self.assertEqual(report.order, 8 * 10)
        self.assertEqual(report.orbit_sizes, [4, 5])

    def test_two_pentagons_swap(self):
        report = SymmetryDetector().analyze(OrthogonalPolygonPair().build(m=5, k=5))
        self.assertEqual(report.order, 2 * 10 * 10)
        self.assertEqual(report.orbit_sizes, [10])


if __name__ == "__main__":
    unittest.main()
