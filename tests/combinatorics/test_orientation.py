"""orient() turns an abstract facet list into a coherent sphere."""

import unittest
from itertools import product

from inscribed.combinatorics import (
    ClosureError,
    orient,
    parse_facets,
)
from inscribed.enumeration import FirschingSource


def _sorted_facets(cx):
    return sorted(tuple(sorted(f)) for f in cx.facets)


class TestOrient(unittest.TestCase):
    def test_sorted_cross_polytope(self):
        facets = list(product((0, 1), (2, 3), (4, 5), (6, 7)))
        cx = orient(facets)
        self.assertTrue(cx.is_valid())
        self.assertEqual((cx.d, cx.n), (4, 8))

    def test_open_complex_rejected(self):
        with self.assertRaises(ClosureError):
            orient([(0, 1, 2, 3)])

    def test_repeated_vertex_rejected(self):
        with self.assertRaises(ClosureError):
            orient([(0, 0, 1, 2), (0, 1, 2, 3)])

    def test_matches_firsching_up_to_global_sign(self):
        # The strongest check: re-orienting the sorted facets of every Firsching
        # type at n = 8 must recover that type, up to the undecidable global sign.
        for record in FirschingSource().types(8):
            cx = record.complex
            recovered = orient(_sorted_facets(cx))
            same = _sorted_facets(recovered) == _sorted_facets(cx)
            flipped = _sorted_facets(recovered) == _sorted_facets(cx.reversed_orientation())
            self.assertTrue(same or flipped, f"mismatch on {record.label}")


class TestParseFacets(unittest.TestCase):
    def test_json(self):
        self.assertEqual(parse_facets("[[0,1,2,3],[0,1,2,4]]"), [[0, 1, 2, 3], [0, 1, 2, 4]])

    def test_lines(self):
        self.assertEqual(parse_facets("0 1 2 3\n0 1 2 4\n"), [[0, 1, 2, 3], [0, 1, 2, 4]])

    def test_comments_and_blanks_ignored(self):
        self.assertEqual(parse_facets("# comment\n\n0 1 2 3\n"), [[0, 1, 2, 3]])

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            parse_facets("   \n  ")


if __name__ == "__main__":
    unittest.main()
