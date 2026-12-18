"""9n outcome and split invariants, no simulator execution."""
import csv
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
from phase09_scale import pick,episode
from phase09_compare import outcome

OUT=ROOT/"results/phase09-compare-v1"


class Contracts(unittest.TestCase):
    def trajectory(self,n=60):
        held=dict(lift=True,seated=False,both=True,home=False,rise_mm=50.,distance_mm=1.)
        placed=dict(lift=False,seated=True,both=False,home=False,rise_mm=4.,distance_mm=110.)
        return [held]*n+[placed]*60+[dict(placed,home=True)]*15

    def test_require_order_and_separation(self):
        a=self.trajectory()
        self.assertEqual(outcome(a,True)["complete"],1)
        self.assertEqual(outcome(a[:-1],True)["complete"],0)
        self.assertEqual(outcome(a,False)["complete"],0)
        self.assertEqual(outcome(self.trajectory(59),True)["placed"],0)
        self.assertEqual(outcome(a[::-1],True)["placed"],0)
        self.assertEqual(outcome([],False)["complete"],0)
        self.assertEqual(outcome(a+[a[0]],True)["placed"],0)

    def test_episode_padding(self):
        q=np.arange(11*6).reshape(11,6)
        x=episode(q)
        self.assertEqual(x.shape,(11,54))
        np.testing.assert_array_equal(x[0,6:],np.zeros(48))
        np.testing.assert_array_equal(x[-1,6:],(q[-1]-q[-2:-10:-1]).flatten())
        np.testing.assert_array_equal(episode(q[5:])[0,6:],np.zeros(48))

    def test_independent_seeds_and_nested_subsets(self):
        rows=[dict(seed=i,shape=("round_bin","square_bin")[i%2],accepted=i!=2)
              for i in range(110)]
        self.assertEqual(pick(rows,50),pick(rows[::-1],100)[:50])
        self.assertNotIn(rows[2],pick(rows,100))
        self.assertEqual(sum(r["shape"]=="round_bin" for r in pick(rows,100)),50)
        with self.assertRaises(ValueError):
            pick(rows[:50],50)
        with self.assertRaises(ValueError):
            pick(rows+[rows[0]],100)


def archived(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def test_matched_test(self):
        expert=archived("classic_test")
        frozen=archived("frozen_test")
        seeds=set(range(2941000,2941030))
        self.assertEqual(len(expert),30)
        self.assertEqual({int(r["seed"]) for r in expert},seeds)
        expected={(str(seed),policy,mode) for seed in seeds
                  for policy in ("bc","act","diffusion") for mode in ("raw","guard")}
        self.assertEqual(len(frozen),len(expected))
        self.assertEqual({(r["seed"],r["policy"],r["mode"]) for r in frozen},expected)
        for r in expert:
            self.assertEqual((r["complete"],r["strict"],r["home"]),("1","1","1"))
            self.assertEqual(int(r["commands"]),20*int(r["frames"]))
            pair=[x for x in frozen if x["seed"]==r["seed"]]
            self.assertEqual({x["initial"] for x in pair},{r["initial"]})
            self.assertEqual(len({x["first_rgb"] for x in pair}),1)
        terminal_twenty=0
        for r in frozen:
            # A veto on substep 20 preempts Audit.sample(), even though commands % 20 == 0.
            steps=int(r["commands"])
            self.assertEqual(steps%20,int(r["partial"]))
            final=steps-20*int(r["frames"])
            self.assertEqual(int(r["attempts"]),int(r["frames"])+1)
            if r["stop"]=="command_range":
                self.assertEqual(final,0)
            else:
                self.assertIn(final,range(1,21))
            if final==20:
                self.assertEqual(r["stop"],"collision_alarm")
                terminal_twenty+=1
            self.assertEqual(float(r["peak_n"]),0.)
            self.assertEqual((r["bilateral"],r["complete"]),("0","0"))
            if r["mode"]=="guard":
                self.assertIn(r["stop"],{"command_range","joint_limit","collision_alarm"})
        self.assertEqual(terminal_twenty,7)
        self.assertEqual(sum(int(r["retries"]) for r in expert),5)

    def test_command_prefix_and_offline_denominators(self):
        for split,count in (("test",859),("check",115)):
            rows=archived("onset_"+split)
            def group(mode):
                return {(r["seed"],r["policy"],r["frame"]):(r["rgb"],r["target"])
                        for r in rows if r["mode"]==mode}
            a,b=group("raw"),group("guard")
            self.assertEqual(len(b),count)
            self.assertEqual(len(a)+len(b),len(rows))
            self.assertEqual({k:a[k] for k in b},b)
        for r in archived("shadow_metrics"):
            rows=[x for x in archived("shadow_frames") if x["policy"]==r["policy"]]
            self.assertEqual(len(rows),324)
            self.assertEqual(len({x["seed"] for x in rows}),3)
            self.assertAlmostEqual(float(r["rmse_deg"]),
                np.degrees(np.sqrt(np.mean([float(x["mse_rad2"]) for x in rows]))),places=7)

    def test_new_demonstrations_and_fingerprints(self):
        import hashlib
        train=archived("expert_train_a")+archived("expert_train_b")
        val=archived("expert_validation")
        known=archived("classic_test")+archived("classic_check")+archived("expert_probe")
        all_rows=train+val+known
        self.assertEqual(len({x["seed"] for x in all_rows}),len(all_rows))
        accepted=[x for x in train+val if int(x["accepted"])]
        self.assertEqual(len({x["poses"] for x in accepted}),len(accepted))
        self.assertEqual(len({x["sha256"] for x in accepted}),len(accepted))
        for x in accepted:
            self.assertEqual((x["end"],x["strict"],x["home"],x["physical"]),("COMPLETE","1","1","1"))
            self.assertEqual(int(x["frames"])*20,int(x["commands"]))
        proof=json.loads((OUT/"splits.json").read_text())
        for n in (50,100):
            sub=pick(train,n)
            v=sorted((x for x in val if int(x["accepted"])),key=lambda x:int(x["seed"]))
            data=dict(train=[int(r["seed"]) for r in sub],validation=[int(r["seed"]) for r in v],
                      files={r["file"]:r["sha256"] for r in sub+v})
            digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
            self.assertEqual(digest,proof[str(n)]["split_sha256"])
            self.assertEqual(sum(int(x["frames"]) for x in sub),proof[str(n)]["train_frames"])
            self.assertEqual(sum(int(x["frames"]) for x in v),proof[str(n)]["validation_frames"])

            self.assertEqual(sum(r["shape"]=="round_bin" for r in sub),n//2)

    def test_preflight_and_versions(self):
        import hashlib
        reference=json.loads((OUT/"scale_reference.json").read_text())
        self.assertEqual(reference["50"]["val"],reference["100"]["val"])
        self.assertEqual(reference["100"]["val"]["frames"],11053)
        for pair in reference.values():
            for r in pair.values():
                self.assertGreater(r["motion_frames"],0)
                self.assertLess(r["motion_frames"],r["frames"])
                self.assertAlmostEqual(r["rmse_rad"],np.sqrt(np.mean(np.square(r["axis_rad"]))))
        archives=json.loads((OUT/"runs.json").read_text())["versions"]
        for row in archives:
            self.assertTrue(row["is_private"])
            self.assertFalse(row["enable_internet"])
            self.assertEqual(row["enable_gpu"],row["status"]=="NO_RUN")
            if row["status"]=="NO_RUN":
                self.assertEqual(row["machine_shape"],"NvidiaTeslaT4")
                self.assertEqual({n.split("phase09-")[-1] for n in row["kernel_sources"]},
                                 {"expert-train-a","expert-train-b","expert-validation","scale-verify"})
            if not row["historical_sources"]:
                for name,sha in row["metrics"].items():
                    if name!="scale_verified.json":
                        self.assertEqual(hashlib.sha256((OUT/name).read_bytes()).hexdigest(),sha)
