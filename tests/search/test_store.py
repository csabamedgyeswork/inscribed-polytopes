"""Configuration save/load round-trips."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from inscribed.catalog import RegularSimplex
from inscribed.combinatorics import simplex
from inscribed.store import Configuration, load, load_many, save, save_many


def _cfg():
    family = RegularSimplex()
    return Configuration(points=family.build(d=4), complex=simplex(4),
                         volume=family.closed_form_volume(d=4), label="simplex",
                         source="manual", metadata={"restarts": 10, "seed": 0})


class TestStore(unittest.TestCase):
    def test_round_trip_bit_for_bit(self):
        cfg = _cfg()
        with tempfile.TemporaryDirectory() as tmp:
            path = save(cfg, Path(tmp) / "simplex.json")
            back = load(path)
        self.assertTrue(np.array_equal(back.points, cfg.points))
        self.assertEqual(back.volume, cfg.volume)
        self.assertEqual(back.label, cfg.label)
        self.assertEqual(back.source, cfg.source)
        self.assertEqual(back.metadata, cfg.metadata)
        self.assertEqual(back.complex.facets, cfg.complex.facets)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            Configuration(points=np.zeros((6, 4)), complex=simplex(4), volume=0.0)

    def test_save_and_load_many(self):
        cfgs = [_cfg(), _cfg()]
        with tempfile.TemporaryDirectory() as tmp:
            save_many(cfgs, tmp)
            back = load_many(tmp)
        self.assertEqual(len(back), 2)


if __name__ == "__main__":
    unittest.main()
