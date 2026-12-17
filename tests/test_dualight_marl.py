"""Unit tests for Experiment 022B AAMAS 2024 DuaLight components."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delayed_tsc.delay_aware_marl import RoadnetTopology
from delayed_tsc.dualight_marl import compute_neighbor_distances


class TestDuaLight(unittest.TestCase):
    def test_neighbor_distances_and_masks(self):
        jinan_net = ROOT / "results/experiment_018/cross_city_crest_v1/data/Jinan/roadnet.json"
        topo = RoadnetTopology(json.loads(jinan_net.read_text(encoding="utf-8")))
        dists, masks = compute_neighbor_distances(topo)
        self.assertEqual(dists.shape, (12, 4))
        self.assertEqual(masks.shape, (12, 4))
        # Valid neighbors must have positive distance in km (Jinan roads are 400-800m -> 0.4-0.8 km)
        valid = masks < 0.5
        self.assertTrue(np.any(valid))
        self.assertTrue(np.all(dists[valid] > 0.2))
        self.assertTrue(np.all(dists[valid] < 1.2))
        # Missing neighbors must have distance 0.0
        self.assertTrue(np.all(dists[~valid] == 0.0))


if __name__ == "__main__":
    unittest.main()
