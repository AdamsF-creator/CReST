"""Unit tests for Experiment 014 road-level B2-anchored receiving control."""
from dataclasses import replace
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delayed_tsc.core import Message, Outgoing, View
from delayed_tsc.receiving import rollout as b2_rollout
from delayed_tsc.road_entry_receiving import (
    ROAD_CONTROLLERS,
    choose_road_entry,
    road_risk_curves,
    road_rollout,
)


class RoadEntryTests(unittest.TestCase):
    def make_view(self, now=60, msg_age=10, entrance_stopped=False, q=8, bg=(), n=5, cap=100):
        msg = (
            None
            if msg_age is None
            else Message("out", 1, now - msg_age, now - msg_age, now, 0, 1, 5, (1, 2, 3))
        )
        ent_lanes = (0, 2, 0) if entrance_stopped else (0, 0, 0)
        item = Outgoing(
            "out", cap, n, n, msg, entrance_stopped, False, None, ent_lanes,
            ((now - 20, (0, 0, 0)), (now - 10, ent_lanes)),
        )
        return View(now, "i", 1, 0, (("in", q, 0), ("alt", q, 0)), (item,), bg)

    def test_static_limit_matches_b2_rollout_exactly(self):
        rng = random.Random(20261211)
        for _ in range(100):
            blocked = rng.choice((False, True))
            q = rng.randrange(0, 25)
            bg_q = rng.randrange(0, 10)
            phase = rng.choice((1, 2))
            v = self.make_view(
                entrance_stopped=blocked, q=q,
                bg=(("right", "out", bg_q),) if bg_q else (),
                n=rng.randrange(0, 40), cap=rng.choice((30, 60, 100)),
            )
            counts = {"out": float(v.outgoing[0].entered_now)}
            curves = {"out": [rng.uniform(0, 0.4) for _ in range(35)]}
            risks, _, _, _ = road_risk_curves(v, "entry_road_b2_static", {}, lambda *a: {})
            ref = b2_rollout(v, (("in", "out"),), counts, curves, phase, unlimited=False)
            got_fast = road_rollout(v, (("in", "out"),), counts, curves, risks, phase, fast=True)
            got_slow = road_rollout(v, (("in", "out"),), counts, curves, risks, phase, fast=False)
            for k in ref:
                self.assertAlmostEqual(got_fast[k], ref[k], places=9)
                self.assertAlmostEqual(got_slow[k], ref[k], places=9)

    def test_deadzone_filters_low_noise_on_clear_roads(self):
        v = self.make_view(entrance_stopped=False, msg_age=0)
        # 3 lanes each at 0.03 -> 1 - (1-0.03)^3 = 0.0873 < tau=0.20 -> zeroed!
        fake_lane = lambda view, ctrl, cal: {"out": np.full((35, 3), 0.03, dtype=float)}
        eff, raw, _, _ = road_risk_curves(v, "entry_road_b2_pred", {"road_deadzone_tau": 0.20}, fake_lane)
        self.assertGreater(float(raw["out"][10]), 0.08)
        self.assertTrue(np.all(eff["out"] == 0.0))

        # High onset risk (0.25 per lane -> 0.578 >= 0.20) passes deadzone after 5s local gate.
        fake_high = lambda view, ctrl, cal: {"out": np.full((35, 3), 0.25, dtype=float)}
        eff2, _, _, _ = road_risk_curves(v, "entry_road_b2_pred", {"road_deadzone_tau": 0.20}, fake_high)
        self.assertTrue(np.all(eff2["out"][:5] == 0.0))
        self.assertAlmostEqual(float(eff2["out"][10]), 1.0 - 0.75**3, places=6)

    def test_clearance_only_ignores_onset_warnings(self):
        v = self.make_view(entrance_stopped=False, msg_age=0)
        fake_high = lambda view, ctrl, cal: {"out": np.full((35, 3), 0.5, dtype=float)}
        eff, _, _, _ = road_risk_curves(v, "entry_road_b2_clear", {"road_deadzone_tau": 0.20}, fake_high)
        self.assertTrue(np.all(eff["out"] == 0.0))

    def test_age_shrink_limits_and_missing_message(self):
        fake_clear = lambda view, ctrl, cal: {"out": np.zeros((35, 3), dtype=float)}
        cal = {"road_deadzone_tau": 0.20, "road_shrink_half_life_s": 15.0}

        # age=0 -> full weight on neighbor clearance after 5s local gate
        v0 = self.make_view(entrance_stopped=True, msg_age=0)
        e0, _, _, w0 = road_risk_curves(v0, "entry_road_b2_shrink", cal, fake_clear)
        self.assertAlmostEqual(w0["out"], 1.0)
        self.assertTrue(np.all(e0["out"][:5] == 1.0))
        self.assertAlmostEqual(float(e0["out"][15]), 0.0)

        # age=15 -> half weight, shrinks halfway back toward local static blocked=1.0
        v15 = self.make_view(entrance_stopped=True, msg_age=15)
        e15, _, _, w15 = road_risk_curves(v15, "entry_road_b2_shrink", cal, fake_clear)
        self.assertAlmostEqual(w15["out"], 0.5)
        self.assertAlmostEqual(float(e15["out"][15]), 0.5)

        # age=30 -> weight=0.25, risk=0.75 (conservative toward B2!)
        v30 = self.make_view(entrance_stopped=True, msg_age=30)
        e30, _, _, w30 = road_risk_curves(v30, "entry_road_b2_shrink", cal, fake_clear)
        self.assertAlmostEqual(w30["out"], 0.25)
        self.assertAlmostEqual(float(e30["out"][15]), 0.75)

        # Missing message -> weight=0.0, exact static B2
        v_none = self.make_view(entrance_stopped=True, msg_age=None)
        en, _, _, wn = road_risk_curves(v_none, "entry_road_b2_shrink", cal, fake_clear)
        self.assertEqual(wn["out"], 0.0)
        self.assertTrue(np.all(en["out"] == 1.0))

    def test_clearance_prediction_increases_score_over_static_b2(self):
        v = self.make_view(entrance_stopped=True, msg_age=0, q=12)
        counts = {"out": 5.0}
        curves = {"out": [0.0] * 35}
        fake_clear = lambda view, ctrl, cal: {
            "out": np.vstack([np.tile([0.0, 1.0, 0.0], (10, 1)), np.zeros((25, 3))])
        }
        r_stat, _, _, _ = road_risk_curves(v, "entry_road_b2_static", {}, fake_clear)
        r_pred, _, _, _ = road_risk_curves(v, "entry_road_b2_shrink", {}, fake_clear)
        s_stat = road_rollout(v, (("in", "out"),), counts, curves, r_stat, phase=1)
        s_pred = road_rollout(v, (("in", "out"),), counts, curves, r_pred, phase=1)
        self.assertGreater(s_pred["score"], s_stat["score"])
        self.assertGreater(s_pred["accepted"], s_stat["accepted"])

    def test_choose_road_entry_dispatch_and_audit(self):
        v = self.make_view(entrance_stopped=True, msg_age=10, q=10)
        moves = {1: (("in", "out"),), 2: (("alt", "out"),)}
        fake_clear = lambda view, ctrl, cal: {"out": np.zeros((35, 3), dtype=float)}
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=5.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35}):
            for ctrl in ROAD_CONTROLLERS:
                action, scores, audit = choose_road_entry(v, moves, "crest_gru", ctrl, {}, fake_clear)
                self.assertIn(action, (1, 2))
                self.assertEqual(set(scores), {1, 2})
                self.assertIn("road_risk_anchors", audit)
                self.assertIn("shrink_weights", audit)

    def test_blocked_side_hysteresis_gate_clamps_uncertain_clearances(self):
        v = self.make_view(entrance_stopped=True, msg_age=0)
        # Single lane at 0.65 -> road raw risk = 0.65 (>0.50 and >0.30) => must clamp to 1.0!
        fake_mid = lambda view, ctrl, cal: {"out": np.tile([0.0, 0.65, 0.0], (35, 1))}
        e50, _, _, _ = road_risk_curves(v, "entry_road_b2_hyst50", {}, fake_mid)
        e30, _, _, _ = road_risk_curves(v, "entry_road_b2_hyst30", {}, fake_mid)
        self.assertTrue(np.all(e50["out"] == 1.0))
        self.assertTrue(np.all(e30["out"] == 1.0))

        # Road raw risk = 0.40 -> passes hyst50 (<=0.50), clamped by hyst30 (>0.30)!
        fake_40 = lambda view, ctrl, cal: {"out": np.tile([0.0, 0.40, 0.0], (35, 1))}
        e50_40, _, _, _ = road_risk_curves(v, "entry_road_b2_hyst50", {}, fake_40)
        e30_40, _, _, _ = road_risk_curves(v, "entry_road_b2_hyst30", {}, fake_40)
        self.assertAlmostEqual(float(e50_40["out"][15]), 0.40, places=6)
        self.assertTrue(np.all(e30_40["out"] == 1.0))

        # Gate runs BEFORE age shrink: at age=15 (w=0.5), raw=0.10 passes hyst30 -> eff = 0.5*0.10 + 0.5*1.0 = 0.55
        v15 = self.make_view(entrance_stopped=True, msg_age=15)
        fake_10 = lambda view, ctrl, cal: {"out": np.tile([0.0, 0.10, 0.0], (35, 1))}
        e30_15, _, _, _ = road_risk_curves(v15, "entry_road_b2_hyst30", {}, fake_10)
        self.assertAlmostEqual(float(e30_15["out"][15]), 0.55, places=6)

        # hyst30_clear ignores onset on clear roads
        vc = self.make_view(entrance_stopped=False, msg_age=0)
        e_clr, _, _, _ = road_risk_curves(vc, "entry_road_b2_hyst30_clear", {}, fake_mid)
        self.assertTrue(np.all(e_clr["out"] == 0.0))

    def test_conservation_pressure_penalizes_occupancy_and_rewards_future_departures(self):
        v_low = self.make_view(entrance_stopped=False, msg_age=0, q=10, n=5, cap=100)
        v_high = self.make_view(entrance_stopped=False, msg_age=0, q=10, n=50, cap=100)
        r_zero = {"out": np.zeros(35, dtype=float)}
        zero_curves = {"out": [0.0] * 35}
        dep_curves = {"out": [1.0] * 35}

        # With beta=0, both unblocked roads below capacity get identical score (B2/Exp014 behavior).
        s_low_0 = road_rollout(v_low, (("in", "out"),), {"out": 5.0}, zero_curves, r_zero, phase=1, pressure_beta=0.0)
        s_high_0 = road_rollout(v_high, (("in", "out"),), {"out": 50.0}, zero_curves, r_zero, phase=1, pressure_beta=0.0)
        self.assertAlmostEqual(s_low_0["score"], s_high_0["score"], places=9)

        # With beta=1.0, higher occupancy gets strictly lower score BEFORE reaching capacity/spillback!
        s_low_1 = road_rollout(v_low, (("in", "out"),), {"out": 5.0}, zero_curves, r_zero, phase=1, pressure_beta=1.0)
        s_high_1 = road_rollout(v_high, (("in", "out"),), {"out": 50.0}, zero_curves, r_zero, phase=1, pressure_beta=1.0)
        self.assertGreater(s_low_1["score"], s_high_1["score"])

        # With beta=1.0, predicted future departures strictly INCREASE score on congested road!
        s_high_dep = road_rollout(v_high, (("in", "out"),), {"out": 50.0}, dep_curves, r_zero, phase=1, pressure_beta=1.0)
        self.assertGreater(s_high_dep["score"], s_high_1["score"])

        # External sink always keeps headroom = 1.0 even when beta > 0.
        v_ext = replace(v_high, outgoing=(replace(v_high.outgoing[0], external_sink=True),))
        s_ext_0 = road_rollout(v_ext, (("in", "out"),), {"out": 50.0}, zero_curves, r_zero, phase=1, pressure_beta=0.0)
        s_ext_1 = road_rollout(v_ext, (("in", "out"),), {"out": 50.0}, zero_curves, r_zero, phase=1, pressure_beta=1.5)
        self.assertAlmostEqual(s_ext_0["score"], s_ext_1["score"], places=9)

    def test_pressure_ablation_controllers(self):
        v = self.make_view(entrance_stopped=True, msg_age=0, q=10, n=40, cap=100)
        moves = {1: (("in", "out"),), 2: (("alt", "out"),)}
        fake_clear = lambda view, ctrl, cal: {"out": np.zeros((35, 3), dtype=float)}
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=40.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [1.0] * 35}):
            _, s_full, a_full = choose_road_entry(v, moves, "crest_gru", "entry_road_b2_press_locked", {"road_pressure_beta": 1.0}, fake_clear)
            _, s_stat, a_stat = choose_road_entry(v, moves, "crest_gru", "entry_road_b2_press_static", {"road_pressure_beta": 1.0}, fake_clear)
            _, s_nofut, a_nofut = choose_road_entry(v, moves, "crest_gru", "entry_road_b2_press_nofuture", {"road_pressure_beta": 1.0}, fake_clear)
        # Static entrance keeps blocked risk=1.0 so score < full clearance
        self.assertGreater(s_full[1], s_stat[1])
        # Future departures reduce occupancy so full score > nofuture score
        self.assertGreater(s_full[1], s_nofut[1])
        self.assertEqual(a_nofut["forecast_departures"]["out"], 0.0)
        self.assertAlmostEqual(a_full["pressure_beta"], 1.0)

    def test_signed_backpressure_and_age_shrink_fallback_to_b2(self):
        # 1 full lane on cap=111 -> n=45 (occ=0.405 > 1/3)
        v_cong = self.make_view(entrance_stopped=False, msg_age=0, q=10, n=45, cap=111)
        r_zero = {"out": np.zeros(35, dtype=float)}
        zero_curves = {"out": [0.0] * 35}

        # Clamped mul_age at beta=3.0 floors at 0.0; signed add_age at alpha=3.0 goes strictly NEGATIVE!
        s_mul = road_rollout(v_cong, (("in", "out"),), {"out": 45.0}, zero_curves, r_zero, phase=1, pressure_beta=3.0, pressure_signed=False)
        s_add = road_rollout(v_cong, (("in", "out"),), {"out": 45.0}, zero_curves, r_zero, phase=1, pressure_beta=3.0, pressure_signed=True)
        self.assertEqual(s_mul["score"], 0.0)
        self.assertLess(s_add["score"], 0.0)

        # Missing message -> age weight = 0.0 -> exact fallback to B2 (pressure disabled, score matches beta=0!)
        v_none = self.make_view(entrance_stopped=False, msg_age=None, q=10, n=45, cap=111)
        moves = {1: (("in", "out"),), 2: (("alt", "out"),)}
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=111.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35}):
            _, s_b2, _ = choose_road_entry(v_none, moves, "crest_gru", "entry_road_b2_static", {}, lambda *a: {})
            _, s_add_none, aud_none = choose_road_entry(v_none, moves, "crest_gru", "entry_road_b2_add_age_a30", {}, lambda *a: {})
            self.assertAlmostEqual(s_add_none[1], s_b2[1], places=9)
            self.assertEqual(aud_none["pressure_weights"]["out"], 0.0)

        # Age=30 with half_life=15 -> weight = 0.25 -> smooth decay toward B2
        v_30 = self.make_view(entrance_stopped=False, msg_age=30, q=10, n=45, cap=111)
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=45.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35}):
            _, s_add_0, _ = choose_road_entry(v_cong, moves, "crest_gru", "entry_road_b2_add_age_a30", {}, lambda *a: {})
            _, s_add_30, aud_30 = choose_road_entry(v_30, moves, "crest_gru", "entry_road_b2_add_age_a30", {}, lambda *a: {})
            self.assertAlmostEqual(aud_30["pressure_weights"]["out"], 0.25, places=6)
            self.assertGreater(s_add_30[1], s_add_0[1])

    def test_cross_city_context_free_pure_conservation_controllers(self):
        from delayed_tsc.entry_receiving import choose_entry
        moves = {1: (("in", "out"),), 2: (("alt", "out"),)}
        v_10 = self.make_view(entrance_stopped=False, msg_age=10, q=10, n=37, cap=111)
        # press_linear_b15 requires NO ENTRY_CONTEXT, NO CREST_GRU_MODEL, NO CREST_FUTURE_MODEL
        with patch.dict("os.environ", {}, clear=False) as env:
            env.pop("ENTRY_CONTEXT", None)
            env.pop("CREST_FUTURE_MODEL", None)
            _, s_lin, aud_lin = choose_entry(v_10, moves, "crest_linear", "entry_road_b2_press_linear_b15")
            self.assertAlmostEqual(aud_lin["pressure_beta"], 1.5)
            self.assertIsNone(aud_lin["pressure_weights"])
            self.assertFalse(aud_lin["pressure_signed"])
            self.assertEqual(aud_lin["forecast_departures"]["out"], 0.0)
            self.assertGreater(s_lin[1], 0.0)

        # press_b30_static at n=37 / cap=111 (= 1 full lane) has headroom = max(0, 1 - 3*(37/111)) = 0
        # regardless of msg_age=10 (no age shrink).
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=37.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35}):
            _, s_b30, aud_b30 = choose_road_entry(
                v_10, moves, "crest_gru", "entry_road_b2_press_b30_static", {}, lambda *a: {}
            )
            _, s_b15, aud_b15 = choose_road_entry(
                v_10, moves, "crest_gru", "entry_road_b2_press_b15_static", {}, lambda *a: {}
            )
            self.assertAlmostEqual(aud_b30["pressure_beta"], 3.0)
            self.assertIsNone(aud_b30["pressure_weights"])
            self.assertAlmostEqual(s_b30[1], 0.0, places=6)
            self.assertAlmostEqual(aud_b15["pressure_beta"], 1.5)
            self.assertGreater(s_b15[1], 0.0)

    def test_v2_platoon_rollout_and_protected_green_hold(self):
        moves = {1: (("in", "out"),), 2: (("alt", "out"),)}
        # Active phase 1 has q=0 stopped but 10 approaching running vehicles; phase 2 has q=8 stopped, 0 running
        base_v = self.make_view(entrance_stopped=False, msg_age=10, q=0, n=10, cap=111)
        v_clear = replace(base_v, queues=(("in", 0, 0), ("alt", 8, 0)), running_queues=(("in", 10), ("alt", 0)))
        with patch("delayed_tsc.road_entry_receiving.estimated_count", return_value=10.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35}):
            # Old crest_b15 ignores running platoon -> switches to phase 2 (score[1]=0 < score[2])
            a_old, s_old, _ = choose_road_entry(v_clear, moves, "crest_gru", "entry_road_b2_press_b15_static", {}, lambda *a: {})
            self.assertEqual(a_old, 2)
            self.assertEqual(s_old[1], 0.0)
            # v2_platoon_b15 includes running platoon -> keeps phase 1 (10 cars at h=0 beats 8 cars at h=5!)
            a_v2, s_v2, aud_v2 = choose_road_entry(v_clear, moves, "crest_gru", "entry_road_b2_v2_platoon_b15", {}, lambda *a: {})
            self.assertEqual(a_v2, 1)
            self.assertGreater(s_v2[1], s_v2[2])
            self.assertTrue(aud_v2["include_running"])
            # v2_platoon_hold triggers protected green hold when clear (10 >= 8)
            a_hold, _, aud_hold = choose_road_entry(v_clear, moves, "crest_gru", "entry_road_b2_v2_platoon_hold", {}, lambda *a: {})
            self.assertEqual(a_hold, 1)
            self.assertTrue(aud_hold["platoon_hold_triggered"])

        # When outgoing road of phase 1 is BLOCKED at entrance, v2_platoon_hold MUST NOT blindly hold against a clear phase 2!
        v_blk = replace(
            self.make_view(entrance_stopped=True, msg_age=10, q=0, n=40, cap=111),
            queues=(("in", 0, 0), ("alt", 8, 0)),
            running_queues=(("in", 10), ("alt", 0)),
        )
        out_blk = v_blk.outgoing[0]
        out_clr = replace(out_blk, road="sink", external_sink=True, entrance_stopped=False)
        v_blk = replace(v_blk, outgoing=(out_blk, out_clr))
        moves_split = {1: (("in", "out"),), 2: (("alt", "sink"),)}
        with patch("delayed_tsc.road_entry_receiving.estimated_count", side_effect=lambda item, *a: 0.0 if item.external_sink else 40.0), \
             patch("delayed_tsc.road_entry_receiving.departure_curves", return_value={"out": [0.0] * 35, "sink": [0.0] * 35}):
            a_blk, _, aud_blk = choose_road_entry(v_blk, moves_split, "crest_gru", "entry_road_b2_v2_platoon_hold", {}, lambda *a: {})
            self.assertEqual(a_blk, 2)
            self.assertFalse(aud_blk["platoon_hold_triggered"])


if __name__ == "__main__":
    unittest.main()
