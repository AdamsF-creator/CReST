from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from delayed_tsc.core import Message, Outgoing, View
from delayed_tsc.policies_v2 import choose_policy, connected_queue_to_entrance


class RealworldTests(unittest.TestCase):
    def view(self):
        message = Message('A_B',1,0,0,0,4,1,0,(1,2,3))
        b = Outgoing('A_B',100,10,10,message,False,False)
        c = replace(b,road='A_C',message=replace(message,road='A_C',detector_queues=(0,0,0)))
        return View(35,'A',1,35,(('in1',10,0),('in2',7,0)),(b,c))

    def test_pressure_formula(self):
        action,scores = choose_policy(self.view(),{1:(('in1','A_B'),),2:(('in2','A_C'),)},'cache','max_pressure')
        self.assertEqual(scores,{1:4.0,2:7.0})
        self.assertEqual(action,2)

    def test_pressure_actually_reads_neighbor_queue(self):
        v = self.view()
        b = replace(v.outgoing[0],message=replace(v.outgoing[0].message,detector_queues=(0,0,0)))
        self.assertEqual(choose_policy(replace(v,outgoing=(b,v.outgoing[1])),{1:(('in1','A_B'),),2:(('in2','A_C'),)},'cache','max_pressure')[0],1)

    def test_fixed_time_is_information_invariant(self):
        v = self.view()
        moves = {i:(('in1','A_B'),) for i in range(1,5)}
        before = choose_policy(v,moves,'cache','fixed_time')
        bad = replace(v,outgoing=(replace(v.outgoing[0],message=None),))
        self.assertEqual(before,choose_policy(bad,moves,'cache','fixed_time'))
        self.assertEqual(before[0],2)

    def test_empty_pressure_holds_despite_missing_message(self):
        v = replace(self.view(),queues=(('in1',0,0),('in2',0,0)))
        v = replace(v,outgoing=(replace(v.outgoing[0],message=None),v.outgoing[1]))
        self.assertEqual(choose_policy(v,{1:(('in1','A_B'),),2:(('in2','A_C'),)},'cache','max_pressure')[0],1)

    def test_isolated_entrance_stop_is_not_spillback(self):
        self.assertFalse(connected_queue_to_entrance([5],100))

    def test_gap_breaks_queue(self):
        self.assertFalse(connected_queue_to_entrance([96,88,80,10],100))

    def test_connected_queue_reaches_entrance(self):
        self.assertTrue(connected_queue_to_entrance(list(range(16,97,8)),100))

    def test_efficient_mp_divides_downstream_queue_by_three(self):
        moves = {1:(('in1','A_B'),),2:(('in2','A_C'),)}
        # A_B has detector_queues=(1,2,3) -> sum=6 -> /3 = 2.0 -> phase 1 = 10 - 2 = 8.0 > phase 2 = 7.0
        action, scores = choose_policy(self.view(), moves, 'cache', 'efficient_mp')
        self.assertEqual(scores, {1: 8.0, 2: 7.0})
        self.assertEqual(action, 1)

    def test_advanced_mp_holds_approaching_running_platoon(self):
        moves = {1:(('in1','A_B'),),2:(('in2','A_C'),)}
        # Make phase 2 have higher efficient pressure (12.0 > 8.0), so efficient_mp switches to phase 2
        v = replace(self.view(), queues=(('in1',10,0),('in2',12,0)), running_queues=(('in1',12),('in2',0)))
        a_eff, _ = choose_policy(v, moves, 'cache', 'efficient_mp')
        a_adv, s_adv = choose_policy(v, moves, 'cache', 'advanced_mp')
        self.assertEqual(a_eff, 2)
        self.assertEqual(s_adv, {1: 8.0, 2: 12.0})
        # Current phase 1 has running platoon 12 >= max(8, 12) -> advanced_mp holds phase 1!
        self.assertEqual(a_adv, 1)
        # If running platoon is smaller (5 < 12), advanced_mp switches to phase 2
        v_small = replace(v, running_queues=(('in1',5),('in2',0)))
        self.assertEqual(choose_policy(v_small, moves, 'cache', 'advanced_mp')[0], 2)

    def test_crest_adv_mp_uses_conservation_count_and_guards_blocked_hold(self):
        moves = {1:(('in1','A_B'),),2:(('in2','A_C'),)}
        # A_B has entered_now=50, departed=0 -> est_count=50, cap=100 -> 13.333*(50/100)=6.667 -> P1 = 10-6.667 = 3.333
        # A_C has entered_now=0, departed=0 -> est_count=0 -> P2 = 8.0
        b = Outgoing('A_B', 100, 50, 50, Message('A_B',1,0,0,0,0,1,0,(0,0,0)), True, False)
        c = Outgoing('A_C', 100, 0, 0, Message('A_C',2,0,0,0,0,1,0,(0,0,0)), False, False)
        # Active phase 1 has running=10, but A_B is entrance_stopped=True -> guarded cur_d = 1.0 < 8.0 -> MUST switch to 2!
        v = View(35, 'A', 1, 35, (('in1',10,0),('in2',8,0)), (b,c), running_queues=(('in1',10),('in2',0)))
        a, scores = choose_policy(v, moves, 'ledger', 'crest_adv_mp')
        self.assertEqual(a, 2)
        self.assertAlmostEqual(scores[1], 10.0 - 13.333333333333334 * 0.5, places=5)
        # When A_B is NOT entrance_stopped, cur_d = 10 >= 8.0 -> holds phase 1
        v_clear = replace(v, outgoing=(replace(b, entrance_stopped=False), c))
        self.assertEqual(choose_policy(v_clear, moves, 'ledger', 'crest_adv_mp')[0], 1)


if __name__=='__main__':
    unittest.main()
