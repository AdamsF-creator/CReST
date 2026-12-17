"""Unit tests for Experiment 021 Delay-Aware Retrained MARL components."""
from collections import deque
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delayed_tsc.delay_aware_marl import (
    CompactReplayBuffer,
    GenericChannel,
    RoadnetTopology,
    assemble_ego_inputs,
    extract_node_features,
)


class TestDelayAwareMARL(unittest.TestCase):
    def test_generic_channel_causality_and_out_of_order(self):
        ch = GenericChannel(0, 10, seed=42)
        for t in range(30):
            ch.send("r1", t, t * 10)
            ch.deliver(t)
            rec = ch.cache.get("r1")
            if rec is not None:
                sampled, seq, arrived, payload = rec
                self.assertLessEqual(sampled, arrived)
                self.assertLessEqual(arrived, t)
                self.assertEqual(payload, sampled * 10)
        # Fixed delay 10 must never deliver before t=10
        ch10 = GenericChannel(10, 10, seed=11)
        for t in range(15):
            ch10.send("r1", t, t)
            ch10.deliver(t)
            if t < 10:
                self.assertNotIn("r1", ch10.cache)
            else:
                self.assertEqual(ch10.cache["r1"][0], t - 10)

    def test_roadnet_topology_and_causal_feature_isolation(self):
        jinan_net = ROOT / "results/experiment_018/cross_city_crest_v1/data/Jinan/roadnet.json"
        topo = RoadnetTopology(json.loads(jinan_net.read_text(encoding="utf-8")))
        self.assertEqual(topo.num_agents, 12)
        self.assertEqual(topo.ego_indices.shape, (12, 5))
        # Verify effective road length subtracts intersection widths (matches realworld.py)
        ny_net = ROOT / "data/derived/ny_triple_f5ba78b1d8db_ae3ceef6e8f3_exact_v2/roadnet.json"
        ny_topo = RoadnetTopology(json.loads(ny_net.read_text(encoding="utf-8")))
        sample_ny_r = ny_topo.internal_roads[0]
        self.assertAlmostEqual(ny_topo.road_lengths[sample_ny_r], 280.0, delta=5.0)
        # Every agent has slot 0 == self
        for i in range(12):
            self.assertEqual(int(topo.ego_indices[i, 0]), i)
            self.assertEqual(float(topo.ego_is_neighbor[i, 0]), 0.0)

        # Causal link isolation: message delayed by 10s must not leak current downstream queue at t=5
        ch = GenericChannel(10, 10, seed=11)
        for r in topo.internal_roads:
            ch.send(r, 0, 99)
        ch.deliver(5)
        self.assertEqual(len(ch.cache), 0)

        waiting = {lid: 2 for lanes in topo.lanes.values() for lid in lanes}
        running = {lid: 1 for lanes in topo.lanes.values() for lid in lanes}
        feats_t5, age_t5, q_t5 = extract_node_features(
            topo, [1] * 12, [0] * 12, waiting, running, ch, now=5, use_delay=True
        )
        self.assertEqual(feats_t5.shape, (12, 44))
        self.assertEqual(age_t5, 0.0)
        self.assertTrue(np.allclose(q_t5, 24.0))
        # Deliver at t=10 -> now delayed payload (99) becomes visible with age == 10.0
        ch.deliver(10)
        feats_t10, age_t10, _ = extract_node_features(
            topo, [1] * 12, [0] * 12, waiting, running, ch, now=10, use_delay=True
        )
        self.assertAlmostEqual(age_t10, 10.0, places=5)
        # Efficient pressure on lanes targeting internal roads must drop by 99/3 = 33
        self.assertLess(float(feats_t10[:, 8:20].mean()), float(feats_t5[:, 8:20].mean()))

        # Ego assembly uses delayed neighbor channel, self uses live history
        node_ch = GenericChannel(10, 10, seed=12)
        node_hist = [deque([feats_t5[i]] * 4, maxlen=4) for i in range(12)]
        ego_seq, ego_ages = assemble_ego_inputs(topo, node_hist, node_ch, now=5, history_len=4, feat_dim=44)
        self.assertEqual(ego_seq.shape, (12, 5, 4, 44))
        self.assertTrue(np.allclose(ego_ages[:, 0], 0.0))

    def test_compact_replay_buffer_wraparound(self):
        buf = CompactReplayBuffer(capacity=10, history_len=4, feat_dim=44)
        for k in range(3):
            s = np.full((4, 5, 4, 44), float(k), dtype=np.float32)
            a = np.zeros((4, 5), dtype=np.float32)
            act = np.array([0, 1, 2, 3], dtype=np.int64)
            rew = np.full((4,), -float(k), dtype=np.float32)
            buf.add_batch(s, a, act, rew, s, a, 0.0)
        self.assertEqual(buf.size, 10)
        rng = np.random.default_rng(7)
        bs, ba_s, bact, brew, bns, ba_ns, bdone = buf.sample(6, rng)
        self.assertEqual(bs.shape, (6, 5, 4, 44))
        self.assertEqual(bs.dtype, np.float32)
        self.assertEqual(bact.shape, (6,))


if __name__ == "__main__":
    unittest.main()
