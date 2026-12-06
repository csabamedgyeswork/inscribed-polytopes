"""A compact lossless file format for convexity certificates, for depositing them.

A ``.cert.xz`` file is xz-compressed and holds one line of JSON (everything but the numbers)
followed by the numbers as little-endian signed 64-bit integers: the upper triangle of each
Gram matrix, row by row, times its block's common denominator, then the multipliers h_i times
theirs. Decoding gives back the certificate exactly, with the same canonical JSON and SHA-256.
"""

from __future__ import annotations

import json
import lzma
import sys
from array import array
from fractions import Fraction
from math import lcm

from .convexity import ConvexityCertificate

FORMAT = "inscribed-convexity-certificate-1"
SUFFIX = ".cert.xz"
_KEPT = ("label", "d", "n", "facets", "gamma", "blocks", "multiplier_basis")


def _scaled(values: list[Fraction]) -> tuple[int, list[int]]:
    den = lcm(*(x.denominator for x in values)) if values else 1
    return den, [int(x * den) for x in values]


def _int64(values: list[int]) -> bytes:
    numbers = array("q", values)
    if sys.byteorder == "big":
        numbers.byteswap()
    return numbers.tobytes()


def encode(cc: ConvexityCertificate) -> bytes:
    """Raises OverflowError if a numerator does not fit in 64 bits."""
    data = cc.to_json()
    numbers, sizes, dens = [], [], []
    for gram in cc.certificate.grams:
        k = len(gram)
        den, ints = _scaled([gram[i][j] for i in range(k) for j in range(i, k)])
        sizes.append(k)
        dens.append(den)
        numbers += ints
    rows = cc.certificate.multipliers
    den, ints = _scaled([x for row in rows for x in row])
    header = {"format": FORMAT, "sha256": cc.digest(), "bound": data["bound"],
              "convexity_multipliers": data["convexity_multipliers"],
              **{key: data["certificate"][key] for key in _KEPT},
              "gram_sizes": sizes, "gram_denominators": dens,
              "multiplier_shape": [len(rows), len(rows[0]) if rows else 0],
              "multiplier_denominator": den}
    payload = json.dumps(header, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    return lzma.compress(payload + _int64(numbers + ints), preset=9 | lzma.PRESET_EXTREME)


def decode(raw: bytes) -> tuple[ConvexityCertificate, str]:
    """The certificate and the SHA-256 the file claims for it."""
    payload = lzma.decompress(raw)
    cut = payload.index(b"\n")
    header = json.loads(payload[:cut])
    if header.get("format") != FORMAT:
        raise ValueError(f"unknown format {header.get('format')!r}")
    numbers = array("q")
    numbers.frombytes(payload[cut + 1:])
    if sys.byteorder == "big":
        numbers.byteswap()
    rows, cols = header["multiplier_shape"]
    sizes = header["gram_sizes"]
    if len(numbers) != sum(k * (k + 1) // 2 for k in sizes) + rows * cols:
        raise ValueError("the number of integers does not match the header")
    values = iter(numbers)
    grams = []
    for k, den in zip(sizes, header["gram_denominators"]):
        gram = [[""] * k for _ in range(k)]
        for i in range(k):
            for j in range(i, k):
                gram[i][j] = gram[j][i] = str(Fraction(next(values), den))
        grams.append(gram)
    den = header["multiplier_denominator"]
    multipliers = [[str(Fraction(next(values), den)) for _ in range(cols)] for _ in range(rows)]
    data = {"bound": header["bound"], "convexity_multipliers": header["convexity_multipliers"],
            "certificate": {**{key: header[key] for key in _KEPT}, "grams": grams,
                            "multipliers": multipliers}}
    return ConvexityCertificate.from_json(data), header["sha256"]


__all__ = ["FORMAT", "SUFFIX", "decode", "encode"]
