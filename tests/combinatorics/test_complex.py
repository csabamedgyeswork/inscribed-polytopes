import unittest

from inscribed.combinatorics import OrientedComplex, permutation_parity, simplex
from inscribed.enumeration import FirschingSource


class TestPermutationParity(unittest.TestCase):
    def test_known_parities(self):
        self.assertEqual(permutation_parity((0, 1, 2)), 1)
        self.assertEqual(permutation_parity((1, 0, 2)), -1)
        self.assertEqual(permutation_parity((1, 2, 0)), 1)
        self.assertEqual(permutation_parity((3, 1, 2, 0)), -1)


class TestValidation(unittest.TestCase):
    def test_firsching_types_are_valid(self):
        for n in (5, 6, 7, 8):
            for record in FirschingSource().types(n):
                with self.subTest(label=record.label):
                    record.complex.check()

    def test_simplex_boundary_valid_in_every_dimension(self):
        for d in range(3, 7):
            simplex(d).check()

    def test_euler_characteristic(self):
        for d in range(3, 7):
            expected = 1 + (-1) ** (d - 1)
            self.assertEqual(simplex(d).euler_characteristic(), expected)
        for record in FirschingSource().types(7):
            self.assertEqual(record.complex.euler_characteristic(), 0)

    def test_incoherent_orientation_rejected(self):
        cx = simplex(4)
        bad = list(cx.facets)
        bad[0] = bad[0][:-2] + (bad[0][-1], bad[0][-2])
        broken = OrientedComplex(d=4, n=5, facets=tuple(bad))
        self.assertFalse(broken.is_valid())

    def test_reversed_orientation_is_still_coherent(self):
        for record in FirschingSource().types(7):
            record.complex.reversed_orientation().check()

    def test_open_complex_rejected(self):
        cx = simplex(4)
        broken = OrientedComplex(d=4, n=5, facets=cx.facets[:-1])
        self.assertFalse(broken.is_valid())


if __name__ == "__main__":
    unittest.main()
