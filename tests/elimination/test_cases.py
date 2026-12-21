"""The case table and the whole pipeline of each case in a temporary folder: catalogue from
Firsching's list, audit, campaign, archive of every certificate, and the solver-free check
that every rival has an archived certificate passing every exact check.

n = 7 runs by default (seconds); n = 8 and 9 are marked slow (minutes for n = 9 in
INSCRIBED_WORKERS processes, default 5). n = 10 is covered by tests/papers/maxvol_d4_combined.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import pytest

from inscribed.elimination import CASES, ConvexCampaign
from inscribed.enumeration import FirschingSource

WORKERS = int(os.environ.get("INSCRIBED_WORKERS", "5"))
WINNERS = {7: "firsching-7-2", 8: "firsching-8-23", 9: "firsching-9-10",
           10: "firsching-10-11"}
TYPES = {7: 5, 8: 37, 9: 1142, 10: 162004}


class TestTable(unittest.TestCase):
    def test_data_is_pinned(self):
        for n, case in CASES.items():
            path = FirschingSource().path(n)
            if not path.exists():
                continue
            with self.subTest(n=n):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 case.data_sha256)

    def test_paths(self):
        self.assertEqual(CASES[9].results.name, "d4-n09")
        self.assertEqual(CASES[9].archive.name, "inscribed-certificates-d4-n09")


def pipeline(test: unittest.TestCase, n: int) -> None:
    case = CASES[n]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        campaign = ConvexCampaign.for_case(case, results=root, workers=WORKERS,
                                           log=lambda _: None)
        campaign.catalogue.build(FirschingSource()._lines(n), WORKERS, log=lambda _: None)
        audit = campaign.catalogue.audit(case.maximisers, WORKERS)
        test.assertEqual(audit["types"], TYPES[n])
        test.assertTrue(audit["spheres"] and audit["pairwise_distinct"])
        test.assertEqual(audit["winners"], [WINNERS[n]])

        counts = campaign.run(campaign.catalogue.labels())
        test.assertEqual(counts, {"proved": TYPES[n] - 1, "winner": 1})
        rivals = campaign.rivals(audit)
        assert rivals is not None
        test.assertEqual(len(rivals), TYPES[n] - 1)

        out = root / "archive"
        result = campaign.archive(campaign.catalogue.labels(), out)
        test.assertEqual(sorted(result["match"]), sorted(rivals))
        test.assertTrue(list(out.glob("*.tar")))
        checked = campaign.check_archive([out], rivals)
        test.assertEqual(sorted(checked["passed"]), sorted(rivals))
        test.assertFalse(checked["failed"] or checked["missing"] or checked["differ"])


class TestSeven(unittest.TestCase):
    def test_pipeline(self):
        pipeline(self, 7)


@pytest.mark.slow
class TestEight(unittest.TestCase):
    def test_pipeline(self):
        pipeline(self, 8)


@pytest.mark.slow
class TestNine(unittest.TestCase):
    def test_pipeline(self):
        pipeline(self, 9)
