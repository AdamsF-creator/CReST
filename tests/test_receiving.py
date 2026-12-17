from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from delayed_tsc.core import Message,Outgoing,View
from delayed_tsc.receiving import rollout,choose_receiving


class ReceivingTests(unittest.TestCase):
    def view(self,n=1,cap=2,background=()):
        message=Message("out",1,0,0,0,0,1,0,(0,0,0))
        item=Outgoing("out",cap,n,n,message,False,False)
        return View(0,"i",1,0,(("in1",6,0),("in2",6,0)),(item,),background)

    def test_shared_space_is_used_once(self):
        v=self.view()
        result=rollout(v,(("in1","out"),("in2","out")),{"out":1},{"out":[0]*35},1)
        self.assertAlmostEqual(result["accepted"],1)

    def test_future_departures_replenish_space(self):
        v=self.view(n=2)
        old=rollout(v,(("in1","out"),),{"out":2},{"out":[0]*35},1)
        new=rollout(v,(("in1","out"),),{"out":2},{"out":[1,1]+[0]*33},1)
        self.assertEqual(old["accepted"],0)
        self.assertAlmostEqual(new["accepted"],2)
        self.assertGreater(new["score"],old["score"])

    def test_transition_loses_early_service(self):
        v=self.view(n=0,cap=30)
        hold=rollout(v,(("in1","out"),),{"out":0},{"out":[0]*35},1)
        change=rollout(v,(("in1","out"),),{"out":0},{"out":[0]*35},2)
        self.assertGreater(hold["score"],change["score"])

    def test_right_turns_share_capacity(self):
        v=self.view(background=(("right","out",6),))
        result=rollout(v,(("in1","out"),),{"out":1},{"out":[0]*35},1)
        self.assertAlmostEqual(result["accepted"]+result["background"],1)
        self.assertGreater(result["background"],0)

    def test_static_and_unlimited_differ_when_full(self):
        v=self.view(n=2)
        moves={1:(("in1","out"),),2:(("in2","out"),)}
        _,static,_=choose_receiving(v,moves,"cache","receive_static")
        _,unlimited,_=choose_receiving(v,moves,"cache","receive_unlimited")
        self.assertEqual(static[1],0)
        self.assertGreater(unlimited[1],0)

    def test_fast_service_exactly_matches_stepwise_service(self):
        import random
        from dataclasses import replace
        rng=random.Random(86)
        for _ in range(200):
            v=replace(self.view(n=0,cap=200),
                queues=(("in1",rng.randrange(25),0),("in2",rng.randrange(25),0)),
                background=(("right","out",rng.randrange(25)),))
            for p in (1,2):
                args=(v,(("in1","out"),("in2","out")),{"out":0},{"out":[0]*35},p)
                self.assertEqual(rollout(*args),rollout(*args,fast=False))


if __name__=="__main__":
    unittest.main()
