"""No multi-object motions. Exercise terminal and conservation rules on audit receipts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_archive import read, OBS
from phase10_sequence_score import SequenceAudit


def result(track):
    # Explicit synthetic receipts for algebra tests only. Not physics observations.
    return dict(track=track,stop="COMPLETE",steps=600,selected=1,bilateral=1,lift=1,hold=1,
                transfer=1,opened=1,verified=1,withdraw=1,physical=1,home=1,complete=1,
                strict_complete=1)


class MultiScore(unittest.TestCase):
    def first(self):
        audit = SequenceAudit(("left","right"),3600)
        a = audit.record("left",["left"],8,600,result=result("left"))
        self.assertEqual((a["retained"],a["progress"],a["terminal"]),(1,10,0))
        return audit

    def test_final_once(self):
        for home,verified,t in [(True,True,3600),(False,True,1200),(True,False,1200),(True,True,3601)]:
            audit = self.first()
            a = audit.record("right",["left","right"],8,t,result=result("right"),end=True,
                             home=home,episode_complete=verified)
            self.assertEqual(a["total"],103 if home and verified and t<=3600 else -10)
            with self.assertRaises(ValueError):
                audit.record("right",["left","right"],8,t,end=True,home=True,episode_complete=True)

    def test_preservation_duplicate_and_contact(self):
        audit = self.first()
        for t in (1200,1800):
            self.assertEqual(audit.record("left",["left"],8,t,result=result("left"))["reward"],0)
        self.assertEqual(audit.record("right",["left"],8,3000,end=True,home=True,
                                     episode_complete=True)["total"],-10)
        a = self.first().record("right",["right"],8,1200,result=result("right"))
        self.assertEqual((a["retained"],a["outcome"],a["total"]),(1,"failure",-10))
        for k in ("wrong","collision","drop","unsafe_dispatch","recontact"):
            a = self.first().record("right",["left","right"],8,1200,
                                    result={**result("right"),k:1},home=True,episode_complete=True,end=True)
            self.assertEqual(a["total"],-100)
        self.assertEqual(self.first().record("right",["left","right"],8,1200,
                         result={**result("right"),"verified":0},home=True,episode_complete=True,end=True)["total"],-10)
        with self.assertRaises(ValueError):
            self.first().record("right",["left","right"],8,1200,result=result("left"))
        with self.assertRaises(ValueError):
            self.first().record("right",["left"],7,400)

    def test_stopped_fleet_is_not_sequence_success(self):
        rows = read(OBS/"sequence_audit.csv")
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(int(r["first_complete"]) for r in rows),14)
        for r in rows:
            self.assertEqual(float(r["total"]),-100 if r["seed"]=="3203105" else -10)
            self.assertEqual(float(r["first_progress"])+float(r["end_progress"]),0)


if __name__=="__main__":
    unittest.main()
