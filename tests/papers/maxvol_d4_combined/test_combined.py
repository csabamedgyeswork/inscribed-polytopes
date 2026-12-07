"""The claims of papers/maxvol-d4-combined checked against the committed results for
n = 7, 8, 9 and 10: the cycles printed in the lemmas on Firsching's data, the type C4(7), the
displays of V* and the values of beta, Tables 1 and 2, the remark on C4(10), and that every
artifact the paper cites exists. The checks over all types are in the tests of the earlier
papers and run with poetry run pytest -m slow.
"""

from __future__ import annotations

import json
import math
import re
import unittest
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import factorial
from pathlib import Path

import pytest
from tests.artifact_checks import ArtifactChecks
from tests.papers.maxvol_d4_n9.test_nine import join_facets

from inscribed.elimination import CASES, Ledger, TypeCatalogue, winners
from inscribed.elimination.catalogue import canonical_form
from inscribed.store import certificate_dir

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "maxvol-d4-combined"


@dataclass(frozen=True)
class Case:
    n: int
    word: str
    types: int
    winner: str
    cycles: tuple[tuple[int, ...], tuple[int, ...]]
    printed_cycles: tuple[str, ...]
    bound: Fraction
    vstar: str


SEVEN = Case(7, "seven", 5, "firsching-7-2", ((1, 5, 6), (0, 2, 4, 3)),
             (r"$3$-cycle $(1, 5, 6)$", r"$4$-cycle $(0, 2, 4, 3)$"), Fraction(41, 100),
             r"\frac{\sqrt{3}}{4} = 0.433012\ldots")
EIGHT = Case(8, "eight", 37, "firsching-8-23", ((0, 2, 1, 6), (3, 4, 5, 7)),
             (r"$4$-cycles $(0, 2, 1, 6)$ and $(3, 4, 5, 7)$",), Fraction(13, 20),
             r"\frac{2}{3} = 0.666666\ldots")
NINE = Case(9, "nine", 1142, "firsching-9-10", ((1, 3, 6, 4), (0, 2, 8, 7, 5)),
            (r"$(1, 3, 6, 4)$", r"$(0, 2, 8, 7, 5)$"), Fraction(39, 50),
            r"\frac{5}{24}\sqrt{10 + 2\sqrt{5}} = 0.792547\ldots")
TEN = Case(10, "ten", 162004, "firsching-10-11", ((0, 2, 7, 5, 6), (1, 4, 3, 8, 9)),
           (r"$(a_{0}, \ldots, a_{4}) = (0, 2, 7, 5, 6)$",
            r"$(b_{0}, \ldots, b_{4}) = (1, 4, 3, 8, 9)$"), Fraction(471, 500),
           r"\frac{25}{384}\bigl(10 + 2\sqrt{5}\bigr) = 0.942196\ldots")
ALL = (SEVEN, EIGHT, NINE, TEN)


def text(name: str = "*") -> str:
    """The sections of the paper with line breaks collapsed to single spaces."""
    sections = sorted((PAPER / "sections").glob(f"{name}.tex"))
    return re.sub(r"\s+", " ", " ".join(f.read_text() for f in sections))


def catalogue(n: int) -> TypeCatalogue:
    return TypeCatalogue(certificate_dir(4, n) / "types", f"firsching-{n}", 4, n)


def vstar(case: Case) -> float:
    """The bound of the pair corollary for the two cycles of the optimum."""
    m, k = (len(c) for c in case.cycles)
    return m * math.sin(2 * math.pi / m) * k * math.sin(2 * math.pi / k) / 24


def row(table: str) -> dict[int, list[str]]:
    """The rows of a tabular in computation.tex, by their first entry n."""
    body = text("computation").split(rf"\label{{{table}}}")[1].split(r"\bottomrule")[0]
    body = body.split(r"\midrule")[1]
    rows = [r.split("&") for r in body.split(r"\\") if r.strip()]
    return {int(r[0]): [c.strip() for c in r[1:]] for r in rows}


class TestCases(unittest.TestCase):
    """Each case section, against the committed catalogue, audit and case table."""

    def test_printed_cycles_give_the_winner(self):
        for case in ALL:
            with self.subTest(n=case.n):
                section = text(case.word)
                for printed in case.printed_cycles:
                    self.assertIn(printed, section)
                facets = {frozenset(f) for f in catalogue(case.n).facets(case.winner)}
                self.assertEqual(facets, join_facets(*map(list, case.cycles)))

    def test_winner_is_the_case_maximiser(self):
        for case in ALL:
            with self.subTest(n=case.n):
                audit = json.loads((certificate_dir(4, case.n) / "audit.json").read_text())
                self.assertEqual(winners(audit), [case.winner])
                self.assertEqual(audit["types"], case.types)
                (maximiser,) = CASES[case.n].maximisers
                self.assertTrue(maximiser.matches(catalogue(case.n).facets(case.winner),
                                                  case.n))
                self.assertEqual(CASES[case.n].bound, case.bound)

    def test_counts_and_labels(self):
        for case in ALL:
            with self.subTest(n=case.n):
                section = text(case.word)
                count = section.split(rf"\label{{thm:count{case.word}}}")[1]
                self.assertIn(f"${case.types}$", count.split(r"\end{theorem}")[0])
                self.assertIn(rf"\texttt{{firsching-{case.n}-0}} to "
                              rf"\texttt{{firsching-{case.n}-{case.types - 1}}}", section)
                self.assertEqual(len(catalogue(case.n)), case.types)

    def test_beta_is_printed(self):
        for case in ALL:
            with self.subTest(n=case.n):
                beta = factorial(4) * case.bound
                self.assertIn(rf"\beta = {beta.numerator}/{beta.denominator}",
                              text(case.word))
                self.assertIn(f"{case.bound.numerator}/{case.bound.denominator}",
                              text(case.word))

    def test_vstar_displays(self):
        for case in ALL:
            with self.subTest(n=case.n):
                section = text(case.word)
                self.assertTrue(section.lstrip().startswith(r"\section"))
                head = section.split(r"\begin{theorem}")[0]
                self.assertIn(rf"\label{{eq:vstar{case.word}}}", head)
                self.assertIn(case.vstar, head)
                digits = case.vstar.split("= ")[-1].removesuffix(r"\ldots")
                self.assertEqual(digits, f"{math.floor(vstar(case) * 1e6) / 1e6:.6f}")
                self.assertGreater(vstar(case), float(case.bound))

    def test_closed_forms(self):
        sp = pytest.importorskip("sympy")
        closed = {7: sp.sqrt(3) / 4, 8: sp.Rational(2, 3),
                  9: sp.Rational(5, 24) * sp.sqrt(10 + 2 * sp.sqrt(5)),
                  10: sp.Rational(25, 384) * (10 + 2 * sp.sqrt(5))}
        for case in ALL:
            m, k = (len(c) for c in case.cycles)
            exact = m * sp.sin(2 * sp.pi / m) * k * sp.sin(2 * sp.pi / k) / 24
            with self.subTest(n=case.n):
                self.assertEqual(sp.simplify(exact - closed[case.n]), 0)
                self.assertTrue(sp.simplify(exact - case.bound) > 0)

    def test_no_sharpness_claims(self):
        paper = text()
        self.assertNotIn("found numerically", paper)
        self.assertNotIn("Numerically", paper)
        self.assertNotIn("TODO", paper)


class TestSeven(unittest.TestCase):
    def test_firsching_7_0_is_gales_cyclic_polytope(self):
        def even(s):
            out = [i for i in range(7) if i not in s]
            return all(sum(i < k < j for k in s) % 2 == 0
                       for i in out for j in out if i < j)
        gale = [s for s in combinations(range(7), 4) if even(s)]
        self.assertEqual(len(gale), 14)
        self.assertEqual(canonical_form(catalogue(7).facets("firsching-7-0"), 7),
                         canonical_form(gale, 7))
        self.assertIn(r"the type of \texttt{firsching-7-0} is $C_{4}(7)$", text("seven"))


class TestCyclicTen(unittest.TestCase):
    """The remark on C4(10): at the two printed pentagons |D| = 24 V* > beta."""

    CYCLIC = "firsching-10-157156"
    PENTAGONS = ((0, 6, 2, 4, 7), (1, 9, 3, 5, 8))

    def test_printed(self):
        section = text("ten")
        self.assertIn(rf"\texttt{{{self.CYCLIC}}}", section)
        self.assertIn("$0, 6, 2, 4, 7$ and $1, 9, 3, 5, 8$", section)

    def test_pentagons_exceed_beta(self):
        sp = pytest.importorskip("sympy")
        point = {}
        for k, (a, b) in enumerate(zip(*self.PENTAGONS)):
            c, s = sp.cos(2 * sp.pi * k / 5), sp.sin(2 * sp.pi * k / 5)
            point[a], point[b] = (c, s, 0, 0), (0, 0, c, s)
        facets = catalogue(10).facets(self.CYCLIC)
        D = sum(sp.Matrix([point[j] for j in f]).T.det() for f in facets)
        pair = 24 * sp.Rational(25, 384) * (10 + 2 * sp.sqrt(5))
        self.assertEqual(sp.simplify(sp.Abs(D) - pair), 0)
        self.assertGreater(pair, factorial(4) * TEN.bound)


class TestTables(unittest.TestCase):
    """Tables 1 and 2 of the computation section, against the case table and the ledgers. The
    routes of Table 2 for n = 10 come from a later run than the committed ledger, which
    records the original route bare, so only its counts are checked."""

    def test_cases_table(self):
        rows = row("tab:cases")
        self.assertEqual(sorted(rows), [7, 8, 9, 10])
        for case in ALL:
            mn, winner, v, bound, gap = rows[case.n]
            with self.subTest(n=case.n):
                self.assertEqual(mn, "$({}, {})$".format(*(len(c) for c in case.cycles)))
                self.assertEqual(winner, rf"\texttt{{{case.winner}}}")
                self.assertEqual(v, f"${vstar(case):.6f}$")
                self.assertEqual(bound, f"${case.bound.numerator}/{case.bound.denominator}$")
                self.assertEqual(gap, f"${vstar(case) - float(case.bound):.4f}$")

    def test_computation_table(self):
        rows = row("tab:computation")
        for case in ALL:
            entries = Ledger(certificate_dir(4, case.n) / "ledger", catalogue(case.n)).entries()
            proved = [e for e in entries.values() if e.status == "proved"]
            routes = Counter(e.route for e in proved)
            printed = ", ".join(rf"\texttt{{{r}}} {c}" for r, c in
                                sorted(routes.items(), key=lambda rc: -rc[1]))
            types, route_cell = rows[case.n][:2]
            with self.subTest(n=case.n):
                self.assertEqual(int(types), case.types)
                self.assertEqual(len(proved), case.types - 1)
                self.assertNotIn(case.winner, {e.label for e in proved})
                if case.n == 10:
                    continue
                self.assertEqual(re.sub(r"\s+", " ", route_cell), printed)


class TestArtifactReferences(ArtifactChecks, unittest.TestCase):
    """Entries written as a bare \\item, such as Firsching's data, which is downloaded rather
    than committed, have no link into the pinned tree and are left out."""

    PAPER = "papers/maxvol-d4-combined"

    @classmethod
    def _citations(cls) -> set[str]:
        unlinked = set(re.findall(r"\\item\\label\{art:(\w+)\}", cls._main()))
        return super()._citations() - unlinked


if __name__ == "__main__":
    unittest.main()
