"""The claims of papers/maxvol-d4-combined checked against the committed results for
n = 7, 8, 9 and 10: the cycles printed in the lemmas on Firsching's data, the type C4(7), the
displays of V* and the values of beta, Tables 1 and 2, the remark on C4(10), and that every
artifact the paper cites exists. The lemma on Firsching's data is checked in full from his
rational vertices for every n; for n = 10 this is marked slow (poetry run pytest -m slow,
several minutes in INSCRIBED_WORKERS processes, default 5). Rebuilding certificates needs a
semidefinite solve per type: the slow run rebuilds INSCRIBED_SAMPLE of the n = 10 ones
(default 20), and all of them only if INSCRIBED_FULL_VERIFY is set, which takes hours.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
import re
import unittest
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import factorial
from multiprocessing import Pool
from pathlib import Path

import pytest
from tests.artifact_checks import ArtifactChecks

from inscribed.certify import ConvexityCertificate, ConvexityVerifier
from inscribed.elimination import CASES, ConvexCampaign, Ledger, TypeCatalogue, winners
from inscribed.combinatorics import OrientedComplex
from inscribed.elimination.catalogue import ExactHull, canonical_form, rational_points
from inscribed.elimination.convex import below_two_pentagons
from inscribed.enumeration import FirschingSource
from inscribed.store import certificate_dir

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "maxvol-d4-combined"
WORKERS = int(os.environ.get("INSCRIBED_WORKERS", "5"))
SAMPLE = int(os.environ.get("INSCRIBED_SAMPLE", "20"))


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
           (r"$5$-cycles $(0, 2, 7, 5, 6)$ and $(1, 4, 3, 8, 9)$",), Fraction(471, 500),
           r"\frac{25}{384}\bigl(10 + 2\sqrt{5}\bigr) = 0.942196\ldots")
ALL = (SEVEN, EIGHT, NINE, TEN)


def text(name: str = "*") -> str:
    """The sections of the paper with line breaks collapsed to single spaces."""
    sections = sorted((PAPER / "sections").glob(f"{name}.tex"))
    return re.sub(r"\s+", " ", " ".join(f.read_text() for f in sections))


def catalogue(n: int) -> TypeCatalogue:
    return TypeCatalogue(certificate_dir(4, n) / "types", f"firsching-{n}", 4, n)


def join_facets(cycle_a: list[int], cycle_b: list[int]) -> set[frozenset[int]]:
    """The facets of the join of two cycles."""
    m, k = len(cycle_a), len(cycle_b)
    return {frozenset({cycle_a[i], cycle_a[(i + 1) % m], cycle_b[j], cycle_b[(j + 1) % k]})
            for i in range(m) for j in range(k)}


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

    def test_hashes_agree(self):
        for case in ALL:
            with self.subTest(n=case.n):
                root = certificate_dir(4, case.n)
                sha = catalogue(case.n).sha256()
                manifest = json.loads((root / "manifest.json").read_text())
                self.assertEqual(json.loads((root / "audit.json").read_text())
                                 ["catalogue_sha256"], sha)
                self.assertEqual(manifest["catalogue_sha256"], sha)
                self.assertEqual(manifest["data_sha256"], CASES[case.n].data_sha256)
                self.assertEqual(Fraction(manifest["bound"]), case.bound)

    def test_canonical_form_is_invariant(self):
        """The direction the proof needs: relabelled types keep their canonical form, so
        distinct forms mean distinct types."""
        rng = random.Random(0)
        cat = catalogue(10)
        for label in rng.sample(cat.labels(), 200):
            facets = cat.facets(label)
            relabel = list(range(10))
            rng.shuffle(relabel)
            moved = [tuple(relabel[v] for v in f) for f in facets]
            with self.subTest(label=label):
                self.assertEqual(canonical_form(moved, 10), canonical_form(facets, 10))

    def test_ten_is_below_the_pair(self):
        """'beta < 25/16 (10 + 2 sqrt 5)', decided exactly: with t = 16 beta / 25 - 10,
        if and only if t < 0 or t^2 < 20."""
        t = Fraction(16, 25) * factorial(4) * TEN.bound - 10
        self.assertTrue(t < 0 or t * t < 20)
        self.assertTrue(below_two_pentagons(TEN.bound))
        self.assertFalse(below_two_pentagons(Fraction(943, 1000)))

    def test_no_sharpness_claims(self):
        paper = text()
        self.assertNotIn("found numerically", paper)
        self.assertNotIn("Numerically", paper)
        self.assertNotIn("TODO", paper)


def gale(n: int) -> list[tuple[int, ...]]:
    """The 4-subsets of range(n) that satisfy Gale's evenness condition."""
    def even(s):
        out = [i for i in range(n) if i not in s]
        return all(sum(i < k < j for k in s) % 2 == 0 for i in out for j in out if i < j)
    return [s for s in combinations(range(n), 4) if even(s)]


def _exact_check(job: tuple[str, tuple[tuple[int, ...], ...]]) -> bool:
    """The stored facets are exactly the 4-sets with every other vertex strictly on one
    side, tested over all of them, and each is stored with every A_{F,j} > 0."""
    line, stored = job
    hull = ExactHull(rational_points(line))
    n = hull.n
    found = {frozenset(f) for f in map(hull.oriented, combinations(range(n), 4))
             if f is not None}
    positive = all(hull.side(f, j) == 1 for f in stored for j in range(n) if j not in f)
    return found == {frozenset(f) for f in stored} and positive


def _is_sphere(job: tuple[int, tuple[tuple[int, ...], ...]]) -> bool:
    n, facets = job
    return OrientedComplex(d=4, n=n, facets=facets).is_valid()


def _form(job: tuple[int, tuple[tuple[int, ...], ...]]) -> tuple[int, ...]:
    n, facets = job
    return canonical_form(facets, n)


class FirschingData:
    """The lemma on Firsching's data for one case, from his rational vertices: the
    catalogue is the exact facets of every polytope, each is a coherently oriented
    simplicial sphere, and their canonical forms are pairwise distinct."""

    CASE: Case

    @classmethod
    def setUpClass(cls):
        n = cls.CASE.n
        path = FirschingSource().path(n)
        if not path.exists():
            raise unittest.SkipTest(f"{path} missing; run scripts/setup_data.py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != CASES[n].data_sha256:
            raise AssertionError(f"{path}: SHA-256 differs from Firsching's published list")
        cls.lines = FirschingSource()._lines(n)
        cls.catalogue = catalogue(n)
        cls.systems = [cls.catalogue.facets(label) for label in cls.catalogue.labels()]

    def _map(self, f, jobs: list) -> list:
        with Pool(WORKERS) as pool:
            return pool.map(f, jobs, chunksize=max(1, len(jobs) // (4 * WORKERS)))

    def test_printed(self):
        case = self.CASE
        lemma = text(case.word).split(rf"\label{{lem:data{case.word}}}")[1]
        lemma = lemma.split(r"\end{lemma}")[0]
        m, k = (len(c) for c in case.cycles)
        self.assertIn(r"represent every combinatorial type of simplicial $4$-polytope with "
                      rf"{case.word} vertices", lemma)
        self.assertIn("each exactly once", lemma)
        self.assertIn(rf"the type of \texttt{{{case.winner}}} is that of the polytope of "
                      rf"Lemma~\ref{{lem:freesum}} with $(m, l) = ({m}, {k})$", lemma)

    def test_catalogue_is_the_exact_facets_of_the_data(self):
        self.assertEqual(len(self.lines), self.CASE.types)
        ok = self._map(_exact_check, list(zip(self.lines, self.systems)))
        self.assertEqual([k for k, good in enumerate(ok) if not good], [])

    def test_simplicial_coherent_spheres(self):
        ok = self._map(_is_sphere, [(self.CASE.n, f) for f in self.systems])
        self.assertEqual([k for k, good in enumerate(ok) if not good], [])

    def test_pairwise_not_equivalent(self):
        forms = self._map(_form, [(self.CASE.n, f) for f in self.systems])
        self.assertEqual(len(set(forms)), self.CASE.types)
        audit = json.loads((certificate_dir(4, self.CASE.n) / "audit.json").read_text())
        self.assertTrue(audit["spheres"] and audit["pairwise_distinct"])
        self.assertEqual(audit["distinct_canonical_forms"], self.CASE.types)


class TestFirschingSeven(FirschingData, unittest.TestCase):
    CASE = SEVEN

    def test_firsching_7_0_is_gales_cyclic_polytope(self):
        section = text("seven")
        self.assertIn(r"the type of \texttt{firsching-7-0} is $C_{4}(7)$", section)
        self.assertIn(r"The $14$ facet vertex sets of \texttt{firsching-7-0}", section)
        self.assertEqual(len(gale(7)), 14)
        self.assertEqual(len(self.catalogue.facets("firsching-7-0")), 14)
        self.assertEqual(canonical_form(self.catalogue.facets("firsching-7-0"), 7),
                         canonical_form(gale(7), 7))


class TestFirschingEight(FirschingData, unittest.TestCase):
    CASE = EIGHT


class TestFirschingNine(FirschingData, unittest.TestCase):
    CASE = NINE


@pytest.mark.slow
class TestFirschingTen(FirschingData, unittest.TestCase):
    CASE = TEN


class TestCyclicTen(unittest.TestCase):
    """The remark on C4(10): only its certificate uses facet polynomials, its facets are
    Gale's, and at the two printed pentagons |D| = 24 V* > beta."""

    CYCLIC = "firsching-10-157156"
    PENTAGONS = ((0, 6, 2, 4, 7), (1, 9, 3, 5, 8))

    def test_printed(self):
        section = text("ten")
        self.assertIn(rf"\texttt{{{self.CYCLIC}}}", section)
        self.assertIn("$0, 6, 2, 4, 7$ and $1, 9, 3, 5, 8$", section)
        self.assertIn(r"its $35$ facet vertex sets are", section)

    def test_only_the_cyclic_type_needs_multipliers(self):
        entries = Ledger(certificate_dir(4, 10) / "ledger", catalogue(10)).entries()
        self.assertEqual([label for label, e in entries.items() if e.route == "convex"],
                         [self.CYCLIC])

    def test_is_gales_cyclic_polytope(self):
        self.assertEqual(len(gale(10)), 35)
        self.assertEqual(canonical_form(catalogue(10).facets(self.CYCLIC), 10),
                         canonical_form(gale(10), 10))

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

    def test_stored_certificate_verifies(self):
        """The one certificate with facet multipliers is stored and passes every exact check
        without a semidefinite solve."""
        cat = catalogue(10)
        root = certificate_dir(4, 10)
        raw = gzip.decompress((root / f"{self.CYCLIC}.convexity.json.gz").read_bytes())
        cc = ConvexityCertificate.from_json(json.loads(raw))
        self.assertEqual(cc.label, self.CYCLIC)
        self.assertEqual(cc.bound, TEN.bound)
        self.assertEqual(tuple(cc.certificate.facets), cat.facets(self.CYCLIC))
        self.assertTrue(cc.multipliers)
        self.assertEqual(cc.digest(), Ledger(root / "ledger", cat).entries()[self.CYCLIC].sha256)
        verifier = ConvexityVerifier(resolvers=(cat.resolver,), threshold=below_two_pentagons)
        report = verifier.check(cc)
        self.assertTrue(report.ok, report.failures())


class TestTables(unittest.TestCase):
    """Tables 1 and 2 of the computation section, against the case table and the ledgers."""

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
                self.assertEqual(re.sub(r"\s+", " ", route_cell), printed)


@pytest.mark.slow
class TestCertificates(unittest.TestCase):
    """The n = 10 certificates rebuilt from the catalogue and the recorded route pass every
    exact check, including coherence and the facets of the type."""

    @staticmethod
    def campaign() -> ConvexCampaign:
        cat = catalogue(10)
        return ConvexCampaign(cat, Ledger(certificate_dir(4, 10) / "ledger", cat), TEN.bound,
                              CASES[10].maximisers, workers=WORKERS, log=lambda _: None)

    def test_sample_rebuilds_and_verifies(self):
        c = self.campaign()
        entries = c.ledger.entries()
        proved = sorted(label for label in c.catalogue.labels()
                        if label != TEN.winner and c.done(entries.get(label), label))
        sample = random.Random(1).sample(proved, min(SAMPLE, len(proved)))
        result = c.verify(sample)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["missing"], [])
        self.assertEqual(len(result["match"]) + len(result["differ"]), len(sample))

    @unittest.skipUnless(os.environ.get("INSCRIBED_FULL_VERIFY"),
                         "set INSCRIBED_FULL_VERIFY=1 to rebuild every certificate (hours)")
    def test_every_rival_rebuilds_and_verifies(self):
        audit = json.loads((certificate_dir(4, 10) / "audit.json").read_text())
        self.assertTrue(self.campaign().complete(audit))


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
