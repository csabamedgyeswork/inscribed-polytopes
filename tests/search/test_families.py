import math
import unittest

from inscribed.catalog import CrossPolytope, OrthogonalPolygonPair, RegularSimplex
from inscribed.geometry import hull_volume


class TestFamilies(unittest.TestCase):
    """closed_form_volume matches the hull of build across a parameter grid."""

    def test_regular_simplex(self):
        family = RegularSimplex()
        for d in range(3, 7):
            self.assertAlmostEqual(
                hull_volume(family.build(d=d)), family.closed_form_volume(d=d), places=10
            )

    def test_cross_polytope(self):
        family = CrossPolytope()
        for d in range(3, 6):
            self.assertAlmostEqual(
                hull_volume(family.build(d=d)), family.closed_form_volume(d=d), places=10
            )

    def test_orthogonal_polygon_pair(self):
        family = OrthogonalPolygonPair()
        for m in range(3, 9):
            for k in range(3, 9):
                with self.subTest(m=m, k=k):
                    self.assertAlmostEqual(
                        hull_volume(family.build(m=m, k=k)),
                        family.closed_form_volume(m=m, k=k),
                        places=10,
                    )


class TestOrthogonalPolygonPairValues(unittest.TestCase):
    def setUp(self):
        self.family = OrthogonalPolygonPair()

    def test_known_exact_values(self):
        f = self.family.closed_form_volume
        self.assertAlmostEqual(f(m=3, k=3), 9 / 32, places=13)
        self.assertAlmostEqual(f(m=3, k=4), math.sqrt(3) / 4, places=13)
        self.assertAlmostEqual(f(m=4, k=4), 2 / 3, places=13)
        self.assertAlmostEqual(
            f(m=4, k=5), 5 * math.sqrt(10 + 2 * math.sqrt(5)) / 24, places=13
        )
        self.assertAlmostEqual(f(m=5, k=5), (125 + 25 * math.sqrt(5)) / 192, places=13)

    def test_four_four_split_is_the_cross_polytope(self):
        self.assertAlmostEqual(
            self.family.closed_form_volume(m=4, k=4),
            CrossPolytope().closed_form_volume(d=4),
            places=13,
        )

    def test_degenerate_polygons_rejected(self):
        with self.assertRaises(ValueError):
            self.family.closed_form_volume(m=2, k=5)
        with self.assertRaises(ValueError):
            self.family.build(m=2, k=5)

    def test_best_splits(self):
        for n, split in ((6, (3, 3)), (7, (3, 4)), (8, (4, 4)), (9, (4, 5)), (10, (5, 5))):
            params = self.family.parameters_for(n, 4)
            self.assertEqual((params["m"], params["k"]), split)

    def test_family_saturates_below_the_ball(self):
        """Large balanced splits tend to pi^2/6, well under the ball's pi^2/2."""
        big = self.family.closed_form_volume(m=400, k=400)
        self.assertLess(big, math.pi**2 / 6 + 1e-6)
        self.assertGreater(big, math.pi**2 / 6 - 1e-3)

    def test_wrong_dimension_rejected(self):
        with self.assertRaises(ValueError):
            self.family.parameters_for(9, 3)


if __name__ == "__main__":
    unittest.main()
