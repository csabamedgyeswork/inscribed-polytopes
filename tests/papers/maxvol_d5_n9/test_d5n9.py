"""The claims of papers/maxvol-d5-n9 checked against the committed results: the lemma on the
data of Fukuda, Miyata and Moriyama from the committed catalogue (and from their file, if
data/ has it), the complex K and the volume of the polytope of the realisation lemma, the
printed bound and beta, the ledger, and that every artifact the paper cites exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from tests.artifact_checks import ArtifactChecks

from inscribed.combinatorics import OrientedComplex
from inscribed.elimination import D5N9, Ledger, TypeCatalogue
from inscribed.elimination.catalogue import canonical_form

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "maxvol-d5-n9"
RESULTS = ROOT / "results" / "certificates" / "d5-n09"
DATA = ROOT / "data" / "polytope_n9d5.txt"
TRIANGLE = (3, 4, 5)
PAIRS = ((0, 8), (1, 7), (2, 6))


def tex(name: str) -> str:
    return (PAPER / "sections" / f"{name}.tex").read_text()


def k_facets(a: tuple[int, ...], pairs: tuple[tuple[int, int], ...]) -> list[tuple[int, ...]]:
    """The facets F_{i,s} of Definition def:K, with a_i = a[i] and (p_k, q_k) = pairs[k]."""
    out = []
    for i in range(3):
        for s in product(*pairs):
            sign = (-1) ** sum(s[k] == pairs[k][1] for k in range(3))
            edge = (a[i], a[(i + 1) % 3]) if sign == 1 else (a[(i + 1) % 3], a[i])
            out.append((*edge, *s))
    return out


class TestData(unittest.TestCase):
    """Lemma lem:data."""

    @classmethod
    def setUpClass(cls):
        cls.catalogue = TypeCatalogue(RESULTS / "types", D5N9.prefix, 5, 9)
        cls.labels = cls.catalogue.labels()

    def test_322_types(self):
        self.assertEqual(self.labels, [f"fmm-9-{k}" for k in range(322)])

    def test_simplicial_and_pairwise_distinct(self):
        forms = set()
        for label in self.labels:
            facets = self.catalogue.facets(label)
            self.assertTrue(all(len(f) == 5 for f in facets), label)
            forms.add(canonical_form(facets, 9))
        self.assertEqual(len(forms), 322)

    def test_coherent(self):
        for label in self.labels:
            with self.subTest(label=label):
                self.assertTrue(OrientedComplex(d=5, n=9, facets=self.catalogue.facets(label))
                                .is_valid())

    def test_fmm_9_1_is_k(self):
        """The triangle {3, 4, 5} and the pairs {0, 8}, {1, 7}, {2, 6} of the proof."""
        self.assertEqual({frozenset(f) for f in self.catalogue.facets("fmm-9-1")},
                         {frozenset(f) for f in k_facets(TRIANGLE, PAIRS)})
        self.assertIn(r"\{3, 4, 5\}", tex("elimination"))
        self.assertIn(r"$\{0, 8\}$, $\{1, 7\}$, $\{2, 6\}$", tex("elimination"))

    def test_audit(self):
        audit = json.loads((RESULTS / "audit.json").read_text())
        self.assertEqual((audit["types"], audit["distinct_canonical_forms"]), (322, 322))
        self.assertTrue(audit["spheres"] and audit["pairwise_distinct"])
        self.assertEqual(audit["winners"], ["fmm-9-1"])

    def test_source_lines_are_the_last_322(self):
        lines = json.loads((RESULTS / "source_lines.json").read_text())["lines"]
        self.assertEqual(sorted(lines.values()), list(range(47923 - 321, 47924)))
        self.assertEqual(lines["fmm-9-0"], 47923 - 321)

    @unittest.skipUnless(DATA.exists(), "data/polytope_n9d5.txt not downloaded")
    def test_file(self):
        raw = DATA.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), D5N9.data_sha256)
        lines = raw.decode().splitlines()
        self.assertEqual(len(lines), 47923)
        simplicial = [k + 1 for k, line in enumerate(lines)
                      if all(len(b.split(",")) == 5 for b in re.findall(r"\[([^\[\]]+)\]", line))]
        self.assertEqual(simplicial, list(range(47923 - 321, 47924)))


class TestK(unittest.TestCase):
    """Definition def:K, Lemmas lem:coherent, lem:det and lem:realise."""

    A, P = (0, 1, 2), ((3, 4), (5, 6), (7, 8))

    def test_coherent(self):
        self.assertTrue(OrientedComplex(d=5, n=9, facets=k_facets(self.A, self.P)).is_valid())

    def test_determinant_formula(self):
        x = np.random.default_rng(0).normal(size=(9, 5))
        signed = sum(np.linalg.det(x[list(f)].T) for f in k_facets(self.A, self.P))
        a, p, q = x[:3], x[3::2], x[4::2]
        formula = np.linalg.det(np.column_stack([a[1] - a[0], a[2] - a[0], *(p - q)]))
        self.assertAlmostEqual(signed, formula, places=9)

    def test_volume_of_the_realisation(self):
        x = np.zeros((9, 5))
        for i in range(3):
            x[i, :2] = math.cos(2 * math.pi * (i + 1) / 3), math.sin(2 * math.pi * (i + 1) / 3)
        for k in range(3):
            x[3 + 2 * k, 2 + k], x[4 + 2 * k, 2 + k] = 1, -1
        signed = sum(np.linalg.det(x[list(f)].T) for f in k_facets(self.A, self.P))
        self.assertAlmostEqual(abs(signed), 12 * math.sqrt(3), places=12)
        self.assertAlmostEqual(abs(signed) / 120, math.sqrt(3) / 10, places=12)


class TestBound(unittest.TestCase):
    """Proposition prop:rivals and Theorem thm:v59."""

    def test_bound_and_beta(self):
        self.assertEqual(D5N9.bound, Fraction(173, 1000))
        beta = 120 * D5N9.bound
        self.assertEqual(beta, Fraction(519, 25))
        self.assertLess(float(D5N9.bound), math.sqrt(3) / 10)
        body = tex("elimination")
        self.assertIn(r"\vol_{5}(P) \leq 173/1000", body)
        self.assertIn(r"$\beta = 519/25$", body)
        self.assertIn(r"\beta/5! = 173/1000", body)
        self.assertIn(r"\frac{\sqrt{3}}{10} = 0.173205\ldots", body)

    def test_ledger(self):
        """Every finished type is proved at the bound, and fmm-9-1 is the winner. The
        statement of prop:rivals needs all 321 others; that is checked once the run is done."""
        catalogue = TypeCatalogue(RESULTS / "types", D5N9.prefix, 5, 9)
        entries = Ledger(RESULTS / "ledger", catalogue).entries()
        self.assertEqual(entries["fmm-9-1"].status, "winner")
        for label, e in entries.items():
            with self.subTest(label=label):
                self.assertEqual(Fraction(e.bound), D5N9.bound)
                self.assertIn(e.status, {"proved", "winner"})
        if len(entries) < 322:
            self.skipTest(f"campaign incomplete: {len(entries)} of 322 types in the ledger")
        self.assertEqual(set(entries), {f"fmm-9-{k}" for k in range(322)})


class TestArtifactReferences(ArtifactChecks, unittest.TestCase):
    """The downloaded data file is a bare \\item without a link and is left out."""

    PAPER = "papers/maxvol-d5-n9"

    @classmethod
    def _citations(cls) -> set[str]:
        unlinked = set(re.findall(r"\\item\\label\{art:(\w+)\}", cls._main()))
        return super()._citations() - unlinked


if __name__ == "__main__":
    unittest.main()
