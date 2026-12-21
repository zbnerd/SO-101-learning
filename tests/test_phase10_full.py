"""Unit-only invariants. No real cache, GPU run or controller."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from phase10_full_teacher import verdict,packed,top
from phase10_full_batches import plan,spans
from phase10_full_commands import features,candidates
from phase10_full_train import latest


class Full(unittest.TestCase):
    def test_tracks(self):
        shape=np.ones((8,96,128),bool)
        frame=np.array([1,1,2,2,3,3,4,4])
        view=np.tile([0,1],4)
        ep=np.array([0]*6+[1]*2)
        tid=np.zeros(8,int)
        mention=np.ones(8,bool)
        quality=np.tile([.9,.9,.91,0],(8,1))
        label,link=verdict(shape,quality,frame,ep,tid,view,mention)
        np.testing.assert_array_equal(label,[8,7,8,7,8,7,5,5])
        self.assertFalse(link[-1])
        quality[2,0]=0.
        tid[1]=1
        label,link=verdict(shape,quality,frame,ep,tid,view,mention)
        self.assertFalse(link.any())
        self.assertEqual(label[2],1)
        self.assertTrue((label<8).all())
        self.assertEqual(packed(shape).shape,(8,1536))
        self.assertEqual(packed(shape[:0]).shape,(0,1536))

    def test_packing(self):
        x=np.zeros((3,96,128),bool)
        x[:,1::3,2::9]=True
        np.testing.assert_array_equal(np.unpackbits(packed(x),axis=1).reshape(x.shape),x)
        with self.assertRaises(ValueError):
            spans(1,16)

    def test_odd_last_batch_and_resume(self):
        for n in range(2,122):
            a=np.column_stack([np.zeros(n,int),np.arange(n),np.arange(n),np.full(n,2)])
            order,blocks,eps=plan([a],16,0,803)
            self.assertEqual(eps[-1],1)
            np.testing.assert_equal(order,plan([a],16,1,803)[0])
            shards=[[order[start+rank:end:2,1].tolist() for start,end in blocks] for rank in (0,1)]
            self.assertEqual(sorted(x for r in shards for batch in r for x in batch),list(range(n)))
            self.assertTrue(all(0<len(b)<=8 for r in shards for b in r))
            for cursor in range(len(blocks)):
                self.assertEqual(sum(len(b) for r in shards for b in r[:cursor]),blocks[cursor][0])

    def test_checkpoint_order(self):
        with TemporaryDirectory() as name:
            root=Path(name)
            data=dict(step=12,signature="abc",rng=[1,2],complete=False)
            for slot,cursor in enumerate((8,6)):
                torch.save(dict(data,validation_step=cursor),root/f"resume-{slot}.pt")
            self.assertEqual(latest(root,"abc")[0]["validation_step"],8)
            (root/"resume-0.pt").write_bytes(b"truncated")
            self.assertEqual(latest(root,"abc")[0]["validation_step"],6)
            with self.assertRaises(RuntimeError):
                latest(root,"different")

    def test_action_axes(self):
        q=np.arange(240).reshape(40,6)
        t=dict(starts=np.array([0,20,40]),q=q,a=q+1,tid=np.zeros(40,int))
        x,y=features(t,[8,28])
        self.assertEqual(x.shape,(2,54))
        np.testing.assert_equal(y[0],q[8:16]+1-q[8])
        for anchor in (7,14,20,33):
            with self.assertRaises(ValueError):
                features(t,[anchor])
        t["tid"][11]=1
        with self.assertRaises(ValueError):
            features(t,[8])
        cmd=q.copy()
        cmd[2:10,5]=0
        self.assertEqual(list(candidates(q,cmd,1,4)),[(2,10)])

    def test_single_class_head(self):
        x=torch.zeros(2,37,3)
        x[:,4,0]=.8
        x[:,0:4,0]=torch.tensor([128,128,8,8])
        x[:,5,0]=1
        x[0,4,1]=.3
        conf,mask,ambiguous=top((x,(None,None,torch.ones(2,32,96,128))))
        self.assertEqual(mask.sum().item(),8)
        self.assertEqual(ambiguous.tolist(),[True,False])


class Protocol(unittest.TestCase):
    def test_receipts(self):
        from phase10_full_saved import config
        for job,batch in (("full-real",16),("actions-real",128)):
            self.assertEqual(config(job)["batch"],batch)

    def test_mixing(self):
        from phase10_full_protocol import exposures,RATIOS
        a=list(range(2000))
        b=[(i,2*i,2*i+1) for i in a]
        records=dict(exposures(a,b,803))
        self.assertEqual(tuple(records),RATIOS)
        for pct,schedule in exposures(a,b,803):
            self.assertEqual(schedule.shape,(125,16,2))
            np.testing.assert_array_equal(schedule,records[pct])
            self.assertEqual((schedule[:,:,0]==0).sum(),20*pct)
            self.assertEqual(len(np.unique(schedule.reshape(-1,2),axis=0)),2000)
        with self.assertRaises(ValueError):
            list(exposures(a,b[:-1],803))
        with self.assertRaises(ValueError):
            list(exposures(a,a[:0]+b[:-1]+b[:1],803))

    def test_paired(self):
        from phase10_full_protocol import paired_scores,GROUPS,SHAPES
        frozen={k:k+"-v1" for k in "ABCDEFGH"}
        rows=[dict(controller=k,frozen=frozen[k],seed=i,scene=str(i),group=GROUPS[i//30],
                   shape=SHAPES[i%2],initial_hash=str(i),executed=True,complete=i<3 or k=="D",
                   strict=False) for k in frozen for i in range(120)]
        result=paired_scores(rows,set(),set(),frozen)
        self.assertEqual(result["D","all","complete"]["B"]["gain"],117)
        self.assertEqual(result["G","both","strict"]["n"],30)
        for bad in (rows[1:],rows+rows[:1]):
            with self.assertRaises(ValueError):
                paired_scores(bad,set(),set(),frozen)
        with self.assertRaises(ValueError):
            paired_scores(rows,{10},set(),frozen)
        rows[-1]["initial_hash"]="changed"
        with self.assertRaises(ValueError):
            paired_scores(rows,set(),set(),frozen)

    def test_action_metrics(self):
        import json
        from phase10_full_saved import curves,config,identity,verify
        job="actions-real"
        cfg=config(job)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            models=["bc","goal_bc","act","diffusion"]
            files=["history.jsonl","progress.json","resume-0.pt","resume-1.pt"]+[k+"-final.pt" for k in models]
            (p/"files.txt").write_text("\n".join("rpl_actions_real/"+v for v in files))
            row=dict(models=models,signature=identity(cfg),steps=[15015,1904],cursors=[15015,1904],
                     completed=True,path="resume-1.pt",episodes=3492,train=1921919,val=243613,
                     images=2165532,rank_samples=[960960,960959],average=[1.0]*4,mae=[.5]*4)
            (p/"progress.json").write_text(json.dumps(row))
            (p/"history.jsonl").write_text(json.dumps(dict(row,val=0,completed=False))+"\n"+json.dumps(row))
            self.assertEqual(curves(job,p,p/"check")["checkpoints"],2)
            (p/"files.txt").write_text("\n".join(files[:-1]))
            with self.assertRaises(ValueError):
                verify(job,p)

    def test_blind_review(self):
        from phase10_full_review import shortlist,candidates
        z={"review":np.array([1]),"ep":np.array([0,0,1]),"index":np.arange(3),
           "split":np.array([0,0,1]),"quality":np.ones((3,4)),"view":np.array([0,1,0]),
           "trainable":np.array([1,0,0],bool),"reason":np.array([8,1,1])}
        selected=list(candidates(z,0,np.random.default_rng(6)))
        self.assertEqual({r["group"] for r in selected},{"accepted","missing"})
        self.assertEqual(len(shortlist({(r["group"],r["view"]):[r] for r in selected},20,803)),2)
        z["reason"][1]=4
        self.assertIn("disagreement",[r["group"] for r in candidates(z,0,np.random.default_rng(6))])
        z["review"]=np.array([2])
        with self.assertRaises(ValueError):
            list(candidates(z,0,np.random.default_rng(6)))

    def test_checkpoint_verification(self):
        from phase10_full_receipt import inspect_run,identity,digest
        import json
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            names=["bc","goal_bc","act","diffusion"]
            progress=dict(steps=[1,1],models=names,path="resume-1.pt",rank_samples=[1,1],completed=True)
            (p/"progress.json").write_text(json.dumps(progress))
            cfg=dict(job="actions-real",version=2,signature="mock",config=identity({}),
                     progress=digest(p/"progress.json"))
            one=torch.ones(1)
            stats={"diff_mean":one,"diff_sd":one}
            ck=dict(schedule=[1,1],cursor=1,step=1,validation_step=1,config={},signature="mock",
                    world_size=2,rng=[(one,one,0,0)]*2,opt={"state":{0:{"a":one}}},
                    scheduler={"last_epoch":1},scaler={"scale":1},complete=True,rank_samples=[1,1],
                    net={**stats,**{"networks."+name+".x":one for name in names}})
            for i in range(2):
                torch.save(ck,p/f"resume-{i}.pt")
            for k in names:
                export=dict(net={"x":one},config={},kind=k,step=1,epoch=1,stats=stats)
                torch.save(export,p/(k+"-final.pt"))
            self.assertTrue(inspect_run(cfg,p)["verified"])
            torch.save(dict(export,net={"x":one+1}),p/"diffusion-final.pt")
            with self.assertRaises(ValueError):
                inspect_run(cfg,p)

    def test_render_pairs(self):
        from phase10_full_protocol import paired_renderings
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"test.csv"
            p.write_text("scene,split,dr,present,valid,uid,rgb_hash\n"
                         "A,train,0,1,1,a,1\nA,train,1,1,1,b,2\n"
                         "B,train,0,1,0,c,3\nB,train,1,1,1,d,4\n")
            self.assertEqual(paired_renderings(p),[("A","a","b")])
            p.write_text(p.read_text()+"A,validation,0,1,1,e,5\n")
            with self.assertRaises(ValueError):
                paired_renderings(p)
