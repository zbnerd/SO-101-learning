"""가상 FSM 전이, 균형 배정과 집계만 검사한다. 센서나 시뮬레이터를 실행하지 않는다."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
import phase09_pitch_ystats as stats


def trial(**kwargs):
    return dict(track="a", peak_pad_n="0", reason="", steps=0, issued=0, first_bin=1, select_ok=1,
                selected=1, complete=0, strict_complete=0, look_count=0) | kwargs


def events(*states):
    return [dict(index=j,state=state,previous=prior,wall_s=.125)
            for j,(prior,state) in enumerate(zip(("",*states),states))]


class Events(unittest.TestCase):
    def test_recovery_before_failure_is_not_task_success(self):
        event = events("OBSERVE","SELECT_TARGET","RECOVERY","SELECT_TARGET","ESTIMATE_POSE",
                       "PLAN_GRASP","PLAN_APPROACH","SAFE_STOP")
        r = stats.enrich(trial(reason="approach_ik"), event)
        self.assertEqual((r["initial_target"],r["recovered"],r["complete"]), (0,1,0))
        self.assertAlmostEqual(r["plan_s"], .25)
        self.assertEqual(r["target_scene"],0)

    def test_blind_veto_can_be_followed_by_virtual_observation(self):
        r = stats.enrich(trial(look_count=1),events("OBSERVE","SELECT_TARGET","ESTIMATE_POSE"),
                         looks=[dict(status="blind_zone",arrived=0)],
                         requests=[dict(phase="nbv",result="confirmed")])
        self.assertEqual((r["blind_blocked"],r["blind_zone"],r["virtual"],r["arm_arrived"]),(1,0,1,0))

    def test_denominator_includes_unobserved(self):
        failure = stats.enrich(trial(reason="blind_zone",first_bin=0,select_ok=0,selected=0),
                               events("OBSERVE","SAFE_STOP"))
        ok = stats.enrich(trial(complete=1),events("OBSERVE","SELECT_TARGET","ESTIMATE_POSE","COMPLETE"))
        r = stats.rates([ok,failure], "B","all")
        self.assertEqual(r["complete_rate"],.5)
        self.assertEqual(r["blind_zone_rate"],.5)
        self.assertEqual(r["select_ok_rate"],.5)
        self.assertIsNone(r["recovery_rate"])
        self.assertIsNone(r["rmse_xyz_mm"])

    def test_bad_inputs(self):
        for r in (trial(), trial(steps=18001,select_ok=0), trial(look_count=1,select_ok=0)):
            with self.assertRaises(ValueError):
                stats.enrich(r, events("OBSERVE","SAFE_STOP"))

    def test_mislocalized_issued_is_counted(self):
        r = stats.enrich(trial(selected=0, issued=1), events("OBSERVE","SELECT_TARGET","ESTIMATE_POSE"))
        self.assertEqual((r["mislocalized"], r["safety_flag"]), (1,1))


class Design(unittest.TestCase):
    def test_not_halving_zero(self):
        result = dict(A=dict(target_scene=0,blind_zone=0,select_ok=108,complete=79,safety_flag=0))
        objective, = stats.objectives(result, {"A":{"complete":9}})
        self.assertIsNone(objective["blind_zone_halved_vs_A"])
        self.assertTrue(all(objective[k] for k in ("confirmed","both","completed")))

    def test_matched_failure_differences(self):
        pool = {i:dict(A=dict(group="cube",blind_zone=1),B=dict(blind_zone=0)) for i in range(6)}
        result = stats.contrast(pool,"A","B","blind_zone")
        self.assertEqual(result["favorable"],"decrease")
        self.assertEqual(result["difference_pp"],-100)
        self.assertAlmostEqual(result["mcnemar_exact"],.03125)

    def test_split_shape_and_scene_checks(self):
        items = [dict(seed=i,scene=str(i),group=stats.JOBS[i//30]) for i in range(120)]
        config = dict(jobs={"y-final-a":items},labels=["A","B"],
                      eligibility={k:{"pass":True} for k in "AB"})
        rows = [dict(**item,initial=str(item["seed"]),split="test",policy=k,
                     shape="round_bin" if item["seed"]%2 else "square_bin") for item in items for k in "AB"]
        self.assertEqual(stats.validate_test(rows,config), ["A","B"])
        for replacement in (dict(split="validation"),dict(shape="round_bin"),dict(scene="another")):
            with self.assertRaises(ValueError):
                stats.validate_test([rows[0]|replacement,rows[1]|replacement,*rows[2:]],config)
