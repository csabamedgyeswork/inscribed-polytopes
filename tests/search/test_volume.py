import math
import unittest

import numpy as np

from inscribed.algebra import generalized_cross
from inscribed.catalog import OrthogonalPolygonPair
from inscribed.combinatorics import simplex
from inscribed.enumeration import FirschingSource
from inscribed.geometry import oriented_hull
from inscribed.volume import VolumeFunctional


def pair(m: int = 4, k: int = 5):
    points = OrthogonalPolygonPair().build(m=m, k=k)
    return points, oriented_hull(points)


class TestGeneralizedCross(unittest.TestCase):
    def test_defining_identity(self):
        """x . gcross(v_1..v_{d-1}) == det(x, v_1, ..., v_{d-1})."""
        rng = np.random.default_rng(0)
        for d in range(3, 7):
            for _ in range(20):
                vs = rng.normal(size=(d - 1, d))
                x = rng.normal(size=d)
                lhs = float(x @ generalized_cross(vs))
                rhs = float(np.linalg.det(np.vstack([x, vs])))
                self.assertAlmostEqual(lhs, rhs, places=9)


class TestLinearity(unittest.TestCase):
    """d! * vol = n_i . p_i + C_i, for every vertex i."""

    def test_decomposition(self):
        rng = np.random.default_rng(2)
        complexes = [pair()[1], simplex(4), simplex(5)]
        complexes += [r.complex for r in FirschingSource().types(7)]
        for cx in complexes:
            form = VolumeFunctional.build(cx)
            pts = rng.normal(size=(cx.n, cx.d))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            total = form.value(pts)
            for v in range(cx.n):
                nv = form.vertex_normal(pts, v)
                rebuilt = float(nv @ pts[v]) / math.factorial(cx.d) + form.constant_term(pts, v)
                self.assertAlmostEqual(total, rebuilt, places=12)

    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(3)
        cx = pair()[1]
        form = VolumeFunctional.build(cx)
        pts = rng.normal(size=(cx.n, cx.d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        grad = form.gradient(pts)
        eps = 1e-6
        for v in range(cx.n):
            for j in range(cx.d):
                plus = pts.copy()
                plus[v, j] += eps
                minus = pts.copy()
                minus[v, j] -= eps
                fd = (form.value(plus) - form.value(minus)) / (2 * eps)
                self.assertAlmostEqual(fd, grad[v, j], places=6)


class TestPentagonSquarePair(unittest.TestCase):
    """The maximiser for n = 9: a square and a regular pentagon in orthogonal planes."""

    def setUp(self):
        self.pts, self.cx = pair()

    def test_points_on_unit_sphere(self):
        np.testing.assert_allclose(np.linalg.norm(self.pts, axis=1), 1.0, atol=1e-14)

    def test_facets_are_edge_pairs(self):
        self.assertEqual(len(self.cx.facets), 4 * 5)

    def test_volume_is_the_closed_form(self):
        self.assertAlmostEqual(VolumeFunctional.build(self.cx).value(self.pts),
                               5 * math.sqrt(10 + 2 * math.sqrt(5)) / 24, places=13)


if __name__ == "__main__":
    unittest.main()
