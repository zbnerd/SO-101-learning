"""Counterfactuals must not be mistaken for successful motion."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase09_pitch_ytrace import rejected_scenes, retry, ties


class Attribution(unittest.TestCase):
    def test_rejections_count_only_recorded_packets_per_trial(self):
        trial=dict(track="b_1_A",seed="1",policy="A",reason="target_scene",complete="0")
        packet=dict(track=trial["track"],camera="3",name="block",status="occluded",orphan="0",matched="1")
        other=dict(packet,camera="4",status="visible",orphan="2")
        check=dict(phase="confirmation",result="bin_veto",request="target_identity")
        requests={trial["track"]:[check,dict(check,request="route",result="confirmed")]}
        rows=rejected_scenes([trial,dict(trial,complete="1"),dict(trial,reason="blind_zone")],
                             [packet,other,dict(packet,track="b_1_B")],requests)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["auxiliary"],"bin_veto")
        self.assertEqual(rejected_scenes([trial],[packet],{})[0]["auxiliary"],"not_recorded")
        self.assertEqual([rows[0][k] for k in ("packets","visible_block_packets","occluded_packets",
                                               "orphan_packets","block_packets")],[2,1,1,1,2])
        for bad in ([],[packet,packet]):
            with self.assertRaises(ValueError):
                rejected_scenes([trial],bad,{})

    def test_gate_then_replan(self):
        start=dict(phase="route",result="request")
        veto=dict(phase="confirmation",result="unverified")
        allow=dict(phase="confirmation",result="confirmed")
        result=dict(phase="route",result="unverified",offset="1")
        plan=[dict(selected="0"),dict(selected="0")]
        self.assertIsNone(retry([allow],plan))
        self.assertEqual(retry([start,veto],plan)["retried"],0)
        self.assertEqual(retry([start,allow,result],plan)["retried"],1)
        for bad in ([start, start], [start,veto,result],[start,allow,dict(result,offset="2")]):
            with self.assertRaises(ValueError):
                retry(bad,plan)

    def test_tied_safe_actions_only(self):
        rows=[dict(phase="arm_view",result="clear",score=".71",angle=a) for a in ("-1.4","1.4")]
        rows.append(dict(phase="arm_view",result="blind_sweep",score=".9",angle=".7"))
        self.assertEqual(ties(rows),[-1.4,1.4])
