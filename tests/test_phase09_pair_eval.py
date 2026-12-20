"""Read-only checks on the 9r-g CPU exports. No policy training or physics."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
import phase09_pair_collect as archive
import phase09_pair_report as report
from phase09_pair_protocol import OUT, DEV, RESERVED, HISTORICAL
from phase09_pair_viewer import Comparison, tracks


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = archive.read(OUT/"dev/trials.csv")
        cls.protocol = archive.load(OUT/"protocol.json")
        cls.plan = archive.load(OUT/"freeze.json")

    def test_fixed_splits(self):
        self.assertEqual(archive.digest(OUT/"training.json"),self.protocol["sources"])
        for name,file in (("protocol","protocol.json"),("weights","weights.json"),("dev","dev/trials.csv")):
            self.assertEqual(archive.digest(OUT/file),self.plan[name])
        scenes=self.protocol["scenes"]
        self.assertEqual(len(set(scenes.values())),126)
        self.assertFalse(set(map(int,scenes)).intersection(RESERVED))
        test=self.protocol["test"]
        self.assertEqual(Counter(g for g,s in test),dict.fromkeys(report.JOBS,30))
        self.assertFalse(set(s for g,s in test).intersection(DEV))
        jobs=[tuple(j) for part in self.plan["jobs"].values() for j in part]
        self.assertCountEqual(jobs, [tuple(j) for j in test]+[("old",s) for s in HISTORICAL])

    def test_frozen_selection_and_veto(self):
        outcomes=archive.screen(self.dev,self.protocol)
        self.assertEqual(outcomes,self.plan["results"])
        self.assertEqual([k for k,d in outcomes.items() if d["accepted"]],self.plan["eligible"])
        label="diffusion_real4367_jaw"
        altered=[dict(r) for r in self.dev]
        next(r for r in altered if r["policy"]==label)["drop"]="1"
        self.assertFalse(archive.screen(altered,self.protocol)[label]["accepted"])
        with self.assertRaises(AssertionError):
            archive.screen(self.dev[:-1]+[self.dev[0]],self.protocol)

    def test_paired_prefix_and_initial_state(self):
        jobs,names=self.protocol["dev"],self.protocol["controllers"]
        archive.paired(self.dev,jobs,names)
        for key in ("scene","initial","lower_state","close_prefix"):
            altered=[dict(r) for r in self.dev]
            next(r for r in altered if r["scope"]=="jaw")[key]="changed"
            with self.assertRaises(AssertionError):
                archive.paired(altered,jobs,names)

    def test_mcnemar(self):
        a=dict.fromkeys(range(12),0)
        b={k:int(k<6) for k in a}
        self.assertEqual(report.paired(a,a)["mcnemar_p"],1)
        self.assertEqual(report.paired(a,b)["gains"],6)
        self.assertEqual(report.paired(b,a)["losses"],6)
        self.assertEqual(report.paired(b,a)["mcnemar_p"],.03125)
        with self.assertRaises(AssertionError):
            report.paired({1:1},{2:1})

    def test_match_by_scene_in_viewer(self):
        bank=tracks([OUT/"dev"])
        player=Comparison(bank,"narrow",3700000,"diffusion_real4367_jaw")
        player.elapsed=4.8
        player.key("O")
        self.assertEqual(player.track_key,("narrow",3700000,"diffusion_real34_jaw"))
        self.assertEqual(player.elapsed,4.8)
        player.key("D")
        self.assertEqual(player.policy,"diffusion_real4367_direct")
        self.assertEqual(player.elapsed,0.)
        self.assertTrue(player.paused)
        player.key("M")
        self.assertEqual(player.policy,"fsm")
        with self.assertRaises(ValueError):
            tracks([OUT/"dev",OUT/"dev"])
