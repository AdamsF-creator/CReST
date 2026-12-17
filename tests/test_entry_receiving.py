from dataclasses import replace
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from delayed_tsc.core import Message, Outgoing, View
from delayed_tsc.entry_receiving import features, lane_rollout, risk_curves
from verify_realworld import ReceivedPredecessors


class EntryTests(unittest.TestCase):
    def view(self, q=6, background=(), n=0, cap=100):
        msg = Message("out", 1, 30, 30, 30, 0, 1, 5, (1,2,3))
        item = Outgoing("out", cap, n, n, msg, True, False, None, (1,0,0), ((10,(0,0,0)),(20,(1,0,0))))
        return View(30,"i",1,0,(("in",q,0),("other",q,0)),(item,),background)

    def run_phase(self, view, routing, risks, moves=(("in","out"),), phase=1, future=None, fast=True):
        return lane_rollout(view,moves,{"out":float(view.outgoing[0].entered_now)},
            {"out":future or [0.]*35},{"out":np.asarray(risks,dtype=float)},phase,routing,fast)

    def test_blocked_target_does_not_use_free_neighbor_lane(self):
        result = self.run_phase(self.view(),{"in|out":[1,0,0]},[[1,0,0]]*35)
        self.assertAlmostEqual(result["accepted"],1.75)

    def test_target_subqueue_is_not_recycled_to_free_lane(self):
        result = self.run_phase(self.view(),{"in|out":[.5,.5,0]},[[1,0,0]]*35)
        self.assertAlmostEqual(result["accepted"],4.75)

    def test_two_sources_share_receiver_budget_once(self):
        result = self.run_phase(self.view(q=20),{"in|out":[1,0,0],"other|out":[1,0,0]},
            [[0,0,0]]*35,moves=(("in","out"),("other","out")))
        self.assertAlmostEqual(result["accepted"],17.5)

    def test_right_turns_compete_for_same_lane(self):
        result = self.run_phase(self.view(q=20,background=(("right","out",20),)),
            {"in|out":[1,0,0],"right|out":[1,0,0]},[[0,0,0]]*35)
        self.assertAlmostEqual(result["accepted"]+result["background"],17.5)
        self.assertGreater(result["background"],0)

    def test_recovery_releases_service(self):
        v = self.view()
        static = self.run_phase(v,{"in|out":[1,0,0]},[[1,0,0]]*35)
        future = self.run_phase(v,{"in|out":[1,0,0]},[[1,0,0]]*5+[[0,0,0]]*30)
        self.assertGreater(future["accepted"],static["accepted"])
        self.assertGreater(future["score"],static["score"])

    def test_road_capacity_and_cohort_departures_still_apply(self):
        v = self.view(n=2,cap=2)
        static = self.run_phase(v,{"in|out":[1,0,0]},[[0,0,0]]*35)
        future = self.run_phase(v,{"in|out":[1,0,0]},[[0,0,0]]*35,future=[1,1]+[0]*33)
        self.assertEqual(static["accepted"],0)
        self.assertAlmostEqual(future["accepted"],2)

    def test_transition_cost_and_uncontrolled_right_turn(self):
        v = self.view(q=6,background=(("right","out",4),))
        routing = {"in|out":[1,0,0],"right|out":[0,1,0]}
        hold = self.run_phase(v,routing,[[0,0,0]]*35)
        switch = self.run_phase(v,routing,[[0,0,0]]*35,phase=2)
        self.assertGreater(hold["score"],switch["score"])
        self.assertAlmostEqual(hold["background"],switch["background"])

    def test_local_features_do_not_read_neighbor(self):
        v = self.view()
        item = v.outgoing[0]
        other = replace(item,message=replace(item.message,detector_queues=(9,8,7)))
        masks = {"out":{"1":[1,1,1]}}
        self.assertTrue(np.array_equal(features(item,30,masks,0,10,True),features(other,30,masks,0,10,True)))
        self.assertFalse(np.array_equal(features(item,30,masks,0,10),features(other,30,masks,0,10)))
        self.assertEqual(features(item,30,masks,0,10).shape,(2,38))

    def test_future_local_history_is_rejected(self):
        item = replace(self.view().outgoing[0],entrance_history=((31,(0,0,0)),))
        with self.assertRaises(AssertionError):
            features(item,30,{},0,10,True)

    def test_first_five_seconds_respect_current_observation(self):
        with patch.dict("os.environ",{"ENTRY_LOCAL_MODEL":"unused"}), \
             patch("delayed_tsc.entry_receiving.load_model",return_value=({},{})), \
             patch("delayed_tsc.entry_receiving.probabilities",return_value=np.full(12,.5)):
            risks = risk_curves(self.view(),"entry_local",{"service_masks":{}})["out"]
        self.assertTrue(np.all(risks[:5,0]==1))
        self.assertTrue(np.all(risks[:5,1]==0))
        self.assertAlmostEqual(risks[9,0],.5)

    def test_fast_rollout_matches_explicit_target_queues(self):
        rng = random.Random(29)
        for _ in range(100):
            v = self.view(q=rng.randrange(1,25),background=(("right","out",rng.randrange(10)),))
            routing = {"in|out":[.4,.4,.2],"right|out":[.1,.2,.7]}
            fast = self.run_phase(v,routing,[[0,0,0]]*35,phase=rng.choice((1,2)))
            # Compare same phase, including fractional last-car target subqueues.
            phase = rng.choice((1,2))
            a = self.run_phase(v,routing,[[0,0,0]]*35,phase=phase)
            b = self.run_phase(v,routing,[[0,0,0]]*35,phase=phase,fast=False)
            for key in a:
                self.assertAlmostEqual(a[key],b[key],places=7)

    def test_offline_predecessor_matches_complete_out_of_order_scan(self):
        rng = random.Random(17)
        for _ in range(20):
            records = [(s+rng.randrange(31),s,s+1) for s in range(150)]
            oracle = ReceivedPredecessors(records)
            for t in range(180):
                cutoff = t-rng.randrange(41)
                candidates = [(s,seq) for arrival,s,seq in records if arrival<=t and s<=cutoff]
                expected = max(candidates)[1] if candidates else None
                self.assertEqual(oracle.query(t,cutoff),expected)


if __name__ == "__main__":
    unittest.main()
