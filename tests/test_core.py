from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import inspect
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from delayed_tsc.core import Channel, Message, Outgoing, View, choose, estimated_count
from delayed_tsc.simulation import physical_vehicles


class ProtocolTests(unittest.TestCase):
    def test_lane_change_shadow_not_a_second_vehicle(self):
        self.assertEqual(physical_vehicles(['flow_0_0','flow_1_0_shadow'],{'flow_0_0':0,'flow_1_0':2}),['flow_0_0'])
        with self.assertRaises(AssertionError):
            physical_vehicles(['unexplained'],{})

    def item(self):
        return Outgoing('A_B',100,40,30,Message('A_B',1,5,5,10,20,1,5,(2,)),False,False)

    def test_cache_vs_ledger(self):
        self.assertEqual(estimated_count(self.item(),'cache'),10)
        self.assertEqual(estimated_count(self.item(),'ledger'),20)

    def test_unknown_is_not_zero(self):
        self.assertEqual(estimated_count(replace(self.item(),message=None),'cache'),100)

    def test_zero_delay_count_reconstruction(self):
        item = replace(self.item(),entered_at_sample=40)
        self.assertEqual(estimated_count(item,'cache'),estimated_count(item,'ledger'))

    def test_message_not_visible_before_arrival(self):
        c = Channel(10,10,42)
        c.send('A_B',0,3,1,0,(1,))
        c.deliver(9); self.assertEqual(c.cache,{})
        c.deliver(10); self.assertEqual(c.cache['A_B'].sampled_at,0)

    def test_out_of_order(self):
        c = Channel(0,20,42)
        for t in range(30):
            c.send('A_B',t,t,1,t,(1,)); c.deliver(t)
        last = c.cache['A_B'].sampled_at
        for t in range(30,51):
            c.deliver(t)
            self.assertGreaterEqual(c.cache['A_B'].sampled_at,last)
            last = c.cache['A_B'].sampled_at
        self.assertGreater(c.rejected,0)

    def test_immutable_payload(self):
        with self.assertRaises(FrozenInstanceError):
            self.item().message.departed = 200

    def test_policy_uses_no_engine(self):
        self.assertEqual(list(inspect.signature(choose).parameters),['view','phase_movements','method'])
        self.assertNotIn('cityflow',inspect.getsource(choose))

    def test_actual_data_changes_action(self):
        a = self.item()
        b = replace(a,road='A_C',entered_now=20,entered_at_sample=20)
        view = View(10,'A',1,10,(('in1',10,0),('in2',9,0)),(a,b))
        moves = {1:(('in1','A_B'),),2:(('in2','A_C'),)}
        action,_ = choose(view,moves,'cache')
        fresh = replace(a,entered_at_sample=90)
        other,_ = choose(replace(view,outgoing=(fresh,b)),moves,'cache')
        self.assertNotEqual(action,other)

    def test_fairness_override_shared(self):
        a = self.item()
        view = View(10,'A',1,10,(('in1',15,0),('in2',1,121)),(a,))
        moves = {1:(('in1','A_B'),),2:(('in2','A_B'),)}
        self.assertEqual(choose(view,moves,'cache')[0],2)


if __name__=='__main__':
    unittest.main()
