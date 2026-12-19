"""Verify frozen GPU metrics and Kaggle physics recordings without local rollouts."""
from collections import Counter
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_adapt_grid import OUT, CARD, VERSION, digest, read
from phase09_adapt_grid_archive import BATCHES, DEV, FREEZE, check_pairs, load, methods, screen


class TransferGrid(unittest.TestCase):
    def test_two_cards_and_nested_coverage(self):
        doc = json.loads((OUT/"grid.json").read_text())
        self.assertEqual((doc["card"],doc["version"]),(CARD,VERSION))
        for name,sha in doc["outputs"].items():
            self.assertEqual(digest((OUT/name).read_bytes()),sha)
        scores,workers,curves = [read(OUT/f"grid_{k}.csv") for k in ("scores","workers","curves")]
        self.assertEqual(Counter(r["kind"] for r in scores),{"bc":36,"act":2,"diffusion":2})
        self.assertEqual(len(set(r["sha256"] for r in scores)),40)
        self.assertEqual((len(workers),len(curves)),(80,320))
        splits = json.loads((OUT/"prefix.json").read_text())["split"]
        for r in scores:
            split = splits[r["size"]]
            self.assertEqual(int(r["seen"]),split["train_frames"])
            self.assertEqual(r["split"],split["split_sha256"])
            self.assertEqual(int(r["points"]),11053)
            self.assertEqual(int(r["tp"])+int(r["fn"]),572)
            self.assertEqual(int(r["tn"])+int(r["fp"]),10468)
            pair = [w for w in workers if w["name"]==r["name"]]
            self.assertEqual({w["rank"] for w in pair},{"0","1"})
            self.assertTrue(all(int(w["rows"])==51200 and w["same"]=="True"
                                and "T4" in w["device"] for w in pair))
            self.assertEqual([int(c["step"]) for c in curves if c["name"]==r["name"]],
                             list(range(100,801,100)))

    def test_primary_seed_and_disjoint_scenes(self):
        self.assertEqual(len(set(methods())),22)
        self.assertTrue(all("_43_" in k for k in methods()))
        seeds = [s for batch in BATCHES.values() for s in batch]
        self.assertEqual(sorted(seeds),list(range(3304000,3304030)))
        self.assertTrue(set(seeds).isdisjoint(DEV))
        self.assertEqual(sum(s%2 for s in seeds),15)

    def test_pairing_veto(self):
        record = dict(group="narrow",seed=2,shape="round_bin",scene="a",initial="b")
        pair = [dict(record,policy=k) for k in ("classical","bc_vision_5_43_jaw")]
        check_pairs(pair,[2],["bc_vision_5_43_jaw"])
        for field in ("seed","initial","lower_state","close_prefix","scene"):
            with self.subTest(field), self.assertRaises(AssertionError):
                check_pairs([pair[0],dict(pair[1],**{field:3})],[2],["bc_vision_5_43_jaw"])

    def test_gate_rejects_incident(self):
        rows = [dict(group="narrow",seed=s,shape=("round_bin","square_bin")[s%2],
                     scene=str(s),initial="x",policy=k,complete=1,learned=50,collision=0,unexpected=0,
                     wrong=0,drop=0,recontact=0) for s in DEV for k in ["classical",*methods()]]
        from unittest.mock import patch
        with patch.object(Path,"read_bytes",return_value=b"sample"):
            self.assertEqual(screen(rows)["eligible"],methods())
            rows[1]["recontact"] = 1
            self.assertNotIn(rows[1]["policy"],screen(rows)["eligible"])
            with self.assertRaises(AssertionError):
                screen(rows[:-1])

    def test_development_records(self):
        from phase09_adapt_grid_report import pairs, summary
        tracks = load("dev")
        rows = [d["meta"] for d in tracks.values()]
        self.assertEqual(len(tracks),138)
        self.assertEqual(sum(int(r["learned"]) for r in rows),4392)
        frozen = json.loads(FREEZE.read_text())
        self.assertEqual(screen(rows),frozen)
        self.assertEqual(len(frozen["eligible"]),7)
        self.assertTrue(all(k.endswith("_jaw") for k in frozen["eligible"]))
        self.assertEqual(len(list(pairs(rows))),23*22)
        self.assertEqual(sum(r["collision"] for r in summary(rows)),1)
        alarm = tracks["narrow",3302004,"bc_scratch_17_43_close"]
        self.assertEqual(alarm["meta"]["reason"],"collision")
        self.assertEqual(int(alarm["meta"]["steps"]),3013)
        self.assertEqual(len(alarm["command"]),151)
        self.assertEqual(alarm["state"][-1],"SAFE_STOP")
        self.assertTrue(all(int(d["meta"]["steps"])==0 for (g,s,k),d in tracks.items()
                            if s==3302003))

    def test_transient_contact_does_not_imply_grasp(self):
        from phase09_adapt_grid_contact import describe,histories
        rows = read(OUT/"grid_dev_trials.csv")
        sample = [r for r in describe(rows,histories(["dev"]))
                  if r["policy"]=="act_full_17_43_jaw" and r["applied"]]
        self.assertEqual(len(sample),5)
        self.assertTrue(all(r["pad_frames"]>0 for r in sample))
        self.assertEqual(sum(r["complete"] for r in sample),1)
        for r in sample:
            if not r["complete"]:
                self.assertEqual((r["last_three"],r["approved"],r["reason"]),(0,0,"no_contact"))
                self.assertGreater(r["reopened_mm"],7)

    def test_replay_switch(self):
        from phase10_viewer import Viewer
        batch = {("gpu_dev",s,k):d for (g,s,k),d in load("dev").items()}
        viewer = Viewer(batch,"gpu_dev",3302000,"classical",1.)
        self.assertTrue(viewer.paused)
        seen = set()
        for _ in range(23):
            seen.add(viewer.policy)
            viewer.key("X")
            self.assertTrue(viewer.overlay())
            viewer.key("Z")
            self.assertEqual(viewer.index,0)
            self.assertTrue(viewer.paused)
        self.assertEqual(seen,set(methods())|{"classical"})
        self.assertEqual(viewer.policy,"classical")

    def test_matched_contrasts_and_missing_doses(self):
        from phase09_adapt_grid_report import pairs, interval, efficiency
        sample = [dict(policy=k,seed=s,complete=v) for k,data in (("a",(0,0,1)),("b",(1,1,1)))
                  for s,v in enumerate(data)]
        first,reverse = pairs(sample)
        self.assertEqual((first["gain"],first["loss"],first["net"]),(2,0,2))
        self.assertEqual(first["exact_p_unadjusted"],.5)
        self.assertEqual(reverse["net"],-2)
        self.assertEqual(interval(0,0),(None,None))
        plan = json.loads(FREEZE.read_text())
        result = efficiency([dict(policy="bc_vision_10_43_jaw",complete=24)],plan)
        self.assertEqual(result["methods"]["bc_vision"]["first_observed"],10)
        self.assertIsNone(result["methods"]["bc_vision"]["minimum_in_grid"])
        self.assertIsNone(result["methods"]["bc_scratch"]["first_observed"])

    def test_independent_evaluation(self):
        from phase09_adapt_grid_report import disjoint, efficiency, pairs, summary
        rows = [d["meta"] for k in BATCHES for d in load(k).values()]
        plan = json.loads(FREEZE.read_text())
        self.assertEqual(len(rows),240)
        self.assertEqual(len({r["initial"] for r in rows}),30)
        self.assertEqual(len({r["scene"] for r in rows}),30)
        self.assertEqual({r["policy"] for r in rows},{"classical",*plan["eligible"]})
        self.assertTrue(disjoint(rows+read(OUT/"grid_dev_trials.csv")))
        stats = list(summary(rows))
        self.assertEqual(json.loads((OUT/"grid_efficiency.json").read_text()),
                         json.loads(json.dumps(efficiency(stats,plan))))
        for raw,row in zip(read(OUT/"grid_test_summary.csv"),stats,strict=True):
            self.assertEqual(row["n"],30)
            self.assertLessEqual(row["strict_complete"],row["complete"])
            self.assertLessEqual(row["complete"],row["hold"])
            self.assertLessEqual(row["gate"],row["bilateral"])
            self.assertEqual(raw,{k:str(v) if v is not None else "" for k,v in row.items()})
        for r in pairs(rows):
            self.assertEqual(r["both"]+r["neither"]+r["gain"]+r["loss"],30)
            self.assertEqual(r["net"],r["gain"]-r["loss"])
