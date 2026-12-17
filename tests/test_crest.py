from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from delayed_tsc.core import Message, Outgoing, estimated_count


class CrestTests(unittest.TestCase):
    def item(self):
        old = Message("A_B",1,70,70,80,20,1,0,(0,0,0))
        new = Message("A_B",2,90,90,100,30,1,0,(0,0,0))
        return Outgoing("A_B",100,60,50,new,False,False,old)

    def test_corrects_known_entries_and_hidden_departures(self):
        # At s=90 there were 20 cars; 10 entered afterwards; predicted exits=5.
        self.assertEqual(estimated_count(self.item(),"crest_linear",100),25)

    def test_zero_age_matches_conservation_anchor(self):
        base=self.item()
        item=replace(base,entered_now=50,message=replace(base.message,arrived_at=90))
        self.assertEqual(estimated_count(item,"crest_linear",90),20)

    def test_first_packet_falls_back_to_ledger(self):
        item=replace(self.item(),previous_message=None)
        self.assertEqual(estimated_count(item,"crest_linear",100),30)

    def test_cannot_predict_negative_vehicle_count(self):
        self.assertEqual(estimated_count(self.item(),"crest_linear",200),0)

    def test_zero_past_departures_preserve_ledger(self):
        item=self.item()
        item=replace(item,previous_message=replace(item.previous_message,departed=30))
        self.assertEqual(estimated_count(item,"crest_linear",100),30)

    def test_future_message_rejected(self):
        item=self.item()
        with self.assertRaises(AssertionError):
            estimated_count(replace(item,message=replace(item.message,arrived_at=101)),"crest_linear",100)

    def test_counter_reset_rejected(self):
        item=self.item()
        with self.assertRaises(AssertionError):
            estimated_count(replace(item,previous_message=replace(item.previous_message,departed=35)),"crest_linear",100)

    def test_predictions_do_not_mutate_counters(self):
        item=self.item()
        before=(item.entered_now,item.message.departed)
        estimated_count(item,"crest_linear",100)
        self.assertEqual(before,(item.entered_now,item.message.departed))

    def test_gru_features_use_only_received_fields(self):
        from delayed_tsc.crest import gru_features
        item=self.item()
        masks={"A_B":{str(p):[0.,1.,0.] for p in range(5)}}
        features=gru_features(item,100,masks)
        self.assertEqual(features.shape,(2,22))
        self.assertAlmostEqual(features[-1,17],10/35)
        self.assertAlmostEqual(features[-1,15],20/100)

    def test_numpy_gru_gate_order_and_output(self):
        import numpy as np
        from delayed_tsc.crest import numpy_gru_predict
        weights=dict(ih=np.zeros((6,22)),hh=np.zeros((6,2)),bi=np.zeros(6),
                     bh=np.zeros(6),out=np.zeros(2),bias=0.)
        self.assertAlmostEqual(numpy_gru_predict(np.ones((2,22)),weights),np.log(2))

    def test_trimmed_history_matches_full_out_of_order_history(self):
        from delayed_tsc.core import Channel,trim_message_history
        from bisect import insort,bisect_right
        channel=Channel(0,30,84)
        full,short=[],[]
        for t in range(1000):
            channel.send("A_B",t,t,1,t,(0,0,0))
            arrivals=channel.deliver(t)
            for message,accepted in arrivals:
                item=(message.sampled_at,message.sequence,message)
                insort(full,item)
                insort(short,item)
                trim_message_history(short,channel.cache["A_B"].sampled_at)
            latest=channel.cache.get("A_B")
            if latest:
                bound=(latest.sampled_at-10,10**18)
                a,b=bisect_right(full,bound)-1,bisect_right(short,bound)-1
                self.assertEqual(full[a] if a>=0 else None,short[b] if b>=0 else None)
        self.assertLess(len(short),50)


if __name__=="__main__":
    unittest.main()
