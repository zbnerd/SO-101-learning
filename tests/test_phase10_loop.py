"""No model or physical execution. Check the geometry seam and versioned Kaggle outputs."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research"))
from phase10_loop_sensor import destination, propose
from phase10_loop_cpu import OUT, FINAL, DEV, JOBS, digest, load, read, sources
from phase10_loop_collect import observations
from phase10_loop_stats import matched, appearance, pair, interval
from phase10_loop_viewer import decode, PAIRS
from phase10_loop_cpu import FIG, RPL


class Segmentation(unittest.TestCase):
    def setUp(self):
        self.component = lambda f: [f]
        self.api = SimpleNamespace(components=self.component)
        self.bins = SimpleNamespace(cam=SimpleNamespace(policy=SimpleNamespace(ins=self.api)),
                                    consistent=lambda u,v: u.name == v.name)
        self.mask = np.zeros((96,128), bool)
        self.mask[30:60,30:60] = True
        self.region = SimpleNamespace(name="round_bin", center=np.zeros(2))

    def test_mask_never_fills_unseen_floor(self):
        raw = np.ones((192,256), bool)
        raw[74,74] = False
        rim = propose(raw, self.mask)
        self.assertTrue(rim[72,72])
        self.assertFalse(rim[74,74] or rim[0,0])
        self.assertFalse(raw[74,74])

    def test_independent_proposal_and_no_fallback(self):
        calls = []
        def fit(packet, width):
            calls.append(self.api.components is self.component)
            return (None, "uncertain") if calls[-1] else (self.region, "clear")
        result = destination(self.bins, fit, None, self.mask, 1, .032)
        self.assertIs(result[0], self.region)
        self.assertEqual(calls, [False,True])
        self.assertIs(self.api.components, self.component)
        for n in (0,2):
            answer = destination(self.bins, lambda *a:(self.region,"clear"), None, self.mask, n, .032)
            self.assertIsNone(answer[0])

    def test_full_scene_veto(self):
        for reason in ("occupied","ambiguous","occluded","blocked_view","unobserved"):
            def fit(*a):
                return self.region, reason if self.api.components is self.component else "clear"
            self.assertEqual(destination(self.bins,fit,None,self.mask,1,.032)[:2], (None,reason))

    def test_no_cross_call_leak(self):
        def broken(*args):
            raise RuntimeError("depth")
        with self.assertRaises(RuntimeError):
            destination(self.bins,broken,None,self.mask,1,.032)
        self.assertIs(self.api.components,self.component)

    def test_disagreement_including_position(self):
        def shifted(*a):
            b = SimpleNamespace(name="round_bin",center=np.array([.00401,0.]))
            return (b if self.api.components is self.component else self.region), "clear"
        self.assertEqual(destination(self.bins,shifted,None,self.mask,1,.032)[1],"disagreement")


class Protocol(unittest.TestCase):
    def test_allocations_and_sources(self):
        frozen=load(FINAL)
        self.assertEqual(frozen["development"],digest(DEV))
        self.assertEqual(frozen["sources"],sources())
        self.assertEqual(frozen["labels"],list("ABCD"))
        self.assertEqual((frozen["confidence"],frozen["hz"],frozen["deadline"]),(.25,[600,30],30))
        self.assertEqual(frozen["weight"],load(RPL/"whole-verify/whole_receipt.json")["sha256"]["final.pt"])
        self.assertEqual(load(OUT/"exclusions.json")["allocation"],digest(FINAL))
        scenes=[x for p in (DEV,FINAL) for part in load(p)["jobs"].values() for x in part]
        self.assertEqual(len(scenes),128)
        for key in ("scene","seed"):
            self.assertEqual(len({r[key] for r in scenes}),128)
        self.assertEqual(Counter((x["group"],x["seed"]%2) for x in scenes[8:]),
                         {(g,n):15 for g in JOBS for n in (0,1)})
        self.assertEqual({k:PAIRS[PAIRS[k]] for k in PAIRS},{k:k for k in "ABCD"})

    def test_missing_and_altered_recording(self):
        base=OUT/"loop-dev"
        rows=read(base/"trials.csv")
        calls=read(base/"observations.csv")
        adopted=read(base/"adoptions.csv")
        matched(rows,load(DEV))
        observations(rows,calls,adopted)
        with self.assertRaises(AssertionError):
            matched(rows[1:],load(DEV))
        with self.assertRaises(AssertionError):
            matched([dict(rows[0],initial="incorrect"),*rows[1:]],load(DEV))
        for bad in (dict(net_ms="1"),dict(returned_ms="-1")):
            with self.assertRaises(AssertionError):
                observations(rows,[dict(calls[0],**bad),*calls[1:]],adopted)
        item=next(x for x in calls if x["source"]=="whole_depth")
        item["conf"]="0.249"
        with self.assertRaises(AssertionError):
            observations(rows,calls,adopted)

    def test_replay_and_authentication(self):
        for job in ("loop-dev","loop-visual","loop-proof"):
            folder=OUT/job
            manifest=load(folder/"run.json")
            self.assertTrue(manifest["private"] and not manifest["gpu"])
            for name,sha in manifest["sha256"].items():
                parent=FIG/job if name=="replay.zip" else folder
                self.assertEqual(digest(parent/name),sha,name)
        masks=read(OUT/"loop-proof/masks.csv")
        for r in masks:
            self.assertEqual(decode(r).shape,(96,128))
        with self.assertRaises(ValueError):
            decode(dict(masks[0],area="-1"))

    def test_static_twins_are_non_actuating_and_paired(self):
        images=read(OUT/"loop-visual/visual.csv")
        summary=appearance(images,load(FINAL))
        self.assertEqual(sum(x["n"] for x in summary if x["visibility"]==x["group"]=="all"),240)
        with self.assertRaises(AssertionError):
            appearance([*images[:-1],images[0]],load(FINAL))

    def test_unsafe_controls_blocked(self):
        rows=read(OUT/"loop-dev/safety.csv")
        self.assertEqual(Counter(x["policy"] for x in rows),{"C":14,"D":14})
        self.assertTrue(all(x["danger"]==x["issued"]=="0" for x in rows))

    def test_exact_counts_keep_zero_step_cases(self):
        r=pair({1:1,2:0,3:0,4:1},{1:0,2:0,3:1,4:1})
        self.assertEqual([r[k] for k in ("gain","loss","failed","retained")],[1]*4)
        self.assertEqual(r["exact_p"],1)
        self.assertEqual(pair(dict.fromkeys(range(6),0),dict.fromkeys(range(6),1))["exact_p"],.03125)
        with self.assertRaises(ValueError):
            pair({1:1},{2:0})
        self.assertGreater(interval(0,30)[1],0)


class ClosedLoop(unittest.TestCase):
    def test_complete_archive(self):
        spec=load(FINAL)
        checks=load(OUT/"analysis/integrity.json")
        self.assertEqual(checks["freeze"],digest(FINAL))
        self.assertEqual(checks["audited"],480)
        self.assertEqual(checks["matched_initials"],120)
        self.assertEqual(checks["exact"],checks["rgb_checks"])
        trials=[]
        for name,sha in checks["version_inventory_sha256"].items():
            root=OUT/name
            self.assertEqual(digest(root/"run.json"),sha)
            receipt=load(root/"run.json")
            for file,checksum in receipt["sha256"].items():
                path=FIG/name/file if file.endswith(".zip") else root/file
                self.assertEqual(digest(path),checksum)
            if name in spec["jobs"]:
                group=read(root/"trials.csv")
                observations(group,read(root/"observations.csv"),read(root/"adoptions.csv"))
                trials.extend(group)
        matched(trials,spec)

    def test_plan_found_before_timeout(self):
        rows=read(OUT/"analysis/cases.csv")
        veto=[x for x in rows if x.get("tamp_veto")=="1"]
        self.assertTrue(veto)
        for x in veto:
            self.assertEqual((x["tamp"],x["plan"],x["complete"]),("1","0","0"))
            self.assertEqual(x["reason"],"state_timeout")

    def test_appearance_not_counted_as_rollout(self):
        table=load(OUT/"analysis/summary.json")
        data=read(OUT/"analysis/arbitration.csv")
        self.assertEqual(len(data),240)
        for k in "CD":
            arm=[x for x in data if x["policy"]==k]
            rates=next(x for x in table["rates"] if x["policy"]==k and x["group"]=="all")
            self.assertEqual(len(arm),120)
            self.assertEqual(sum(int(x["new_complete"]) for x in arm),rates["complete"])
            self.assertEqual(sum(int(x["rgb_hit"]) for x in arm),rates["top_hits"])
            contrast=next(r for r in table["contrasts"] if r["group"]=="all"
                          and r["contrast"]==PAIRS[k]+k and r["metric"]=="complete")
            self.assertEqual(sum(int(x["delta"]) for x in arm),contrast["gain"]-contrast["loss"])


if __name__ == "__main__":
    unittest.main()
