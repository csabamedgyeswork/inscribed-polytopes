"""Tests for inscribed.certify.integer and the exact positive definiteness tests: int64
arithmetic gives the same answers as Python integers and Fractions, and refuses when it
cannot."""

from __future__ import annotations

import gzip
import json
import random
import unittest
from fractions import Fraction

import numpy as np

from inscribed.certify import CertificateVerifier, ExactCertificate
from inscribed.certify.convexity import congruence_positive_definite, positive_definite
from inscribed.certify.integer import exact_matmul, integer_identity
from inscribed.certify.verify import bareiss_positive_definite
from inscribed.store import certificate_dir


def stored(n: int) -> list[ExactCertificate]:
    return [ExactCertificate.from_json(json.loads(gzip.decompress(p.read_bytes())))
            for p in sorted(certificate_dir(4, n).glob("*.certificate.json.gz"))[:4]]


class TestExactMatmul(unittest.TestCase):
    def test_equals_python_integers(self):
        rng = random.Random(0)

        def matrix(rows, cols, bits):
            return np.array([[rng.getrandbits(bits) - 2**(bits - 1) for _ in range(cols)]
                             for _ in range(rows)], dtype=object)

        for rows, inner, cols, bits in ((5, 7, 3, 20), (30, 30, 30, 60), (12, 200, 9, 90)):
            a, b = matrix(rows, inner, bits), matrix(inner, cols, bits)
            self.assertTrue((exact_matmul(a, b) == a.dot(b)).all())


class TestIntegerIdentity(unittest.TestCase):
    def test_agrees_with_fractions(self):
        verifier = CertificateVerifier()
        for cert in stored(7) + stored(8):
            self.assertIs(integer_identity(cert), True)
            self.assertTrue(verifier.residual(cert).is_zero())

    def test_detects_a_change(self):
        cert = stored(7)[0]
        cert.grams[1][0][0] += Fraction(1, 10**9)
        self.assertIs(integer_identity(cert), False)
        cert.grams[1][0][0] -= Fraction(1, 10**9)
        cert.multipliers[0][0] += Fraction(1, 7)
        self.assertIs(integer_identity(cert), False)

    def test_refuses_huge_numbers(self):
        cert = stored(7)[0]
        cert.grams[0][0][0] += Fraction(1, 3**60)
        self.assertIsNone(integer_identity(cert))


class TestPositiveDefinite(unittest.TestCase):
    """The fast test decides like Bareiss on the Gram blocks of the stored certificates, and
    on the same blocks made indefinite or singular."""

    @classmethod
    def setUpClass(cls):
        cls.grams = [g for cert in stored(7) + stored(8) for g in cert.grams]
        cls.small = [g for g in cls.grams if len(g) <= 30]

    def test_stored_blocks_are_positive_definite(self):
        for gram in self.grams:
            self.assertTrue(positive_definite(gram))
        for gram in self.small:
            self.assertTrue(bareiss_positive_definite(gram))

    def test_indefinite_blocks_are_rejected(self):
        """Shifted to midway between the extreme eigenvalues: one is now negative."""
        for gram in self.small:
            low, *_, high = np.linalg.eigvalsh(np.array(gram, dtype=float))
            if high - low < 1e-6:
                continue
            shift = Fraction(round((low + high) / 2 * 10**9), 10**9)
            indefinite = [[x - shift if i == j else x for j, x in enumerate(row)]
                          for i, row in enumerate(gram)]
            self.assertFalse(positive_definite(indefinite))
            self.assertFalse(bareiss_positive_definite(indefinite))

    def test_singular_block_is_rejected(self):
        gram = [row[:] for row in self.small[0]]
        gram[-1] = gram[0][:]
        for row in gram:
            row[-1] = row[0]
        self.assertFalse(congruence_positive_definite(gram))
        self.assertFalse(positive_definite(gram))
        self.assertFalse(bareiss_positive_definite(gram))
