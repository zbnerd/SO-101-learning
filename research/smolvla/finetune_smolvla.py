"""Fine-tune the local SmolVLA base on 50 historical SO-101 expert replays.

Run from PowerShell with the same 3.12 virtual environment as eval_smolvla_4cases.py.
No hardware, network, or training on the four-condition evaluation set.
The input archives store poses + actuator targets. RGB is reconstructed in
MuJoCo from the pre-control poses; no policy receives object coordinates.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile
from collections import Counter
from datetime import datetime
from time import perf_counter
import math
import random
import numpy as np

ROOT = next((p for p in (Path.cwd(), *Path(__file__).resolve().parents, Path.home()/"SO-101-learning")
             if (p/"research/smolvla/eval_smolvla_4cases.py").is_file()
             and (p/"research/phase10_zone_freeze.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Open the SO-101-learning directory with eval_smolvla_4cases.py in research/smolvla")
sys.path.insert(0,str(ROOT/"research"/"smolvla"))
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
SEED=20261228
SPLIT={"narrow":(17,4),"cube":(17,3),"bin":(9,2),"both":(7,1)}
CHUNK=50
POSE_KEYS=("cube_x","cube_y","cube_yaw","dest_x","dest_y","dest_yaw")


def candidates(root):
    import csv
    sources = [
        ("phase10","loop", "loop-[abc]"),
        ("phase10","k5", "k5-[abc]"),
        ("phase09","redesign", "y-final-*"),
        ("phase09","fusion", "x-final-*"),
        ("phase09","pitch", "test-*"),
        ("phase09","gates", "final-*"),
        ("phase09","pair", "test-*"),
        ("phase09","sight", ""),
        ("phase09","range", ""),
    ]
    seen = set()
    for phase, project, pattern in sources:
        src = root/"results"/f"{phase}-{project}-v1"
        for tab in sorted(src.glob((pattern+"/" if pattern else "")+"trials.csv")):
            folder = root/"figures"/phase/project/tab.parent.relative_to(src)
            with tab.open(encoding="utf-8-sig",newline="") as stream:
                for row in csv.DictReader(stream):
                    if row.get("complete")!="1" or row.get("strict_complete")!="1" or row.get("home")!="1":
                        continue
                    if any(row.get(k) not in ("0","",None) for k in ("collision","drop","wrong","unexpected")):
                        continue
                    g = row["group"]
                    if project=="range":
                        if row["policy"]!="fsm":
                            continue
                        g = {"oA":"narrow","oB":"cube","oC":"bin","oD":"both"}.get(g)
                    if g not in ("narrow","cube","bin","both"):
                        continue
                    p = folder/(row["archive"] if not pattern else "replay.zip")
                    if not p.is_file():
                        continue
                    sid = int(row["seed"])
                    if sid in seen:
                        continue
                    seen.add(sid)
                    keys = ["cube_x","cube_y","cube_yaw","dest_x","dest_y","dest_yaw"]
                    yield dict(group=g,seed=sid,shape=row["shape"],draws=int(row.get("draws") or 1),
                               source=p.relative_to(root).as_posix(),track=row["track"],
                               **{k:float(row[k]) for k in keys})


def placement(row):
    # Compare actual poses in addition to the seed. Round to about a micron.
    return (row["shape"], *(round(float(row[k]),6) for k in POSE_KEYS))


def select_data(root, test):
    exclude={placement(r) for r in test}
    ids={int(r["seed"]) for r in test}
    pool={g:[] for g in SPLIT}
    for row in candidates(root):
        key=placement(row)
        if key in exclude or row["seed"] in ids:
            continue
        pool[row["group"]].append(row)
        exclude.add(key)
        ids.add(row["seed"])
    result=[]
    for g,(n,v) in SPLIT.items():
        # Stable order, alternate bin shapes wherever possible.
        order=sorted(pool[g],key=lambda r:hashlib.sha256(f"{SEED}/{r['seed']}".encode()).hexdigest())
        bins=[[r for r in order if r["shape"]==s] for s in ("round_bin","square_bin")]
        if sum(map(len,bins))<n+v:
            raise ValueError(f"Need {n+v} successful unique {g} scenes. Check the replay archives.")
        for i in range(n+v):
            row=(bins[i%2] or bins[1-i%2]).pop(0)
            result.append({**row,"split":"train" if i<n else "val"})
    if len({r["seed"] for r in result})!=60 or len({placement(r) for r in result})!=60:
        raise ValueError("Split is not unique")
    return result


def dataset(root, records):
    episodes=[]
    for row in records:
        with zipfile.ZipFile(root/row["source"]) as archive:
            raw=archive.read(row["track"]+".npz")
        row["sha256"]=hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw),allow_pickle=False) as d:
            q,cube,u,bin_pose,times=[np.array(d[k],dtype=np.float64)
                                   for k in ("q","cube","command","bin","time")]
            states=d["state"]
            audit=d["audit"]
        length=len(u)
        row["frames"]=length
        if (not CHUNK<=length<=900 or u.shape!=(length,6) or q.shape!=(length+1,6)
            or cube.shape!=(length+1,7) or times.shape!=(length+1,)
            or not all(np.isfinite(x).all() for x in (q,cube,u,bin_pose,times))
            or str(states[-1])!="COMPLETE" or "RETURN_HOME" not in states
            or not audit[-60:,2].all() or not audit[-15:,3].all() or audit[:,1].sum()<60):
            raise ValueError(f"Invalid trajectory {row['track']}")
        np.testing.assert_allclose(np.diff(times),1/30,rtol=0,atol=5e-6)
        np.testing.assert_allclose(q[0],[0,-1.03,1.03,.60,.047,.48],atol=1e-6)
        for prefix,pose in (("cube",cube[0]),("dest",bin_pose)):
            x,y,yaw=[row[prefix+"_"+k] for k in ("x","y","yaw")]
            np.testing.assert_allclose(pose[:2],[x,y],rtol=0,atol=1e-6)
            expected=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
            np.testing.assert_allclose(abs(pose[3:]@expected),1.,atol=1e-6)
        episodes.append(dict(row=row,q=q,cube=cube,u=u))
    return episodes


def targets(ep,t):
    # q[t] is the pose before this command. Archive command[t] is the final
    # setpoint of the next 20 physics ticks. A masked tail never crosses episodes.
    u=ep["u"]
    if not 0<=t<len(u):
        raise IndexError(t)
    i=t+np.arange(CHUNK)
    return u[np.minimum(i,len(u)-1)], i>=len(u)


class Replay:
    def __init__(self,v,world,renderer,agent,episodes):
        self.v=v
        self.t=world
        self.renderer=renderer
        self.agent=agent
        self.episodes=episodes
        self.current=None
        self.val_images={}

    def images(self,idx,k):
        key=(idx,int(k))
        if key in self.val_images:
            return self.val_images[key]
        ep=self.episodes[idx]
        t=self.t
        if self.current!=idx:
            t.reset(ep["row"])
            self.v.check_pose(t,ep["row"])
            self.current=idx
        t.d.qpos[t.qa]=ep["q"][k]
        pose=t.d.joint("block_free").qpos
        pose[:]=ep["cube"][k]
        pose[3:]/=np.linalg.norm(pose[3:])
        self.v.mj.mj_forward(t.m,t.d)
        views={}
        for name,camera in self.agent.views.items():
            self.renderer.update_scene(t.d,camera=camera,scene_option=t.opts)
            views[name]=self.renderer.render().copy()
        if ep["row"]["split"]=="val":
            self.val_images[key]=views
        return views

    def batch(self,samples):
        import torch
        from lerobot.utils.constants import ACTION
        agent=self.agent
        states,actions,masks=[],[],[]
        images={name:[] for name in agent.views}
        for idx,k in samples:
            ep=self.episodes[idx]
            action,pad=targets(ep,k)
            states.append((ep["q"][k]-agent.smean)/(agent.sstd+1e-8))
            actions.append((action-agent.amean)/(agent.astd+1e-8))
            masks.append(pad)
            for name,image in self.images(idx,k).items():
                images[name].append(image)
        batch={key:t.expand(len(samples),-1).contiguous() for key,t in agent.text.items()}
        batch[agent.state_key]=torch.as_tensor(np.stack(states),device="cuda",dtype=torch.float32)
        batch[ACTION]=torch.as_tensor(np.stack(actions),device="cuda",dtype=torch.float32)
        batch["action_is_pad"]=torch.as_tensor(np.stack(masks),device="cuda",dtype=torch.bool)
        for key,imgs in images.items():
            batch[key]=torch.from_numpy(np.stack(imgs)).permute(0,3,1,2).contiguous().cuda().float()/255.
        return batch


def plan(episodes,step,batch,accum):
    # Sample by optimizer step so resuming never alters observation selection.
    count=batch*accum
    rng=random.Random(SEED+step)
    indices=[i for i,e in enumerate(episodes) if e["row"]["split"]=="train"]
    samples=[]
    for _ in range(count):
        i=rng.choice(indices)
        k=rng.randrange(len(episodes[i]["u"]))
        samples.append((i,k))
    return samples


def schedule(step,n,base):
    warm=min(100,max(1,n//10))
    if step<=warm:
        return base*step/warm
    u=(step-warm)/max(1,n-warm)
    return base*(.1+.45*(1+math.cos(math.pi*u)))


def write_json(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def train(v,torch,args,run,episodes):
    from safetensors.torch import save_file,load_file
    import gc
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    world=v.World(v.ASSETS)
    agent=v.Agent(v.MODEL)
    net=agent.net
    if net.config.chunk_size!=CHUNK or not net.config.train_expert_only:
        raise ValueError("Expected the pinned expert-only SmolVLA base, 50-step chunks")
    params={n:p for n,p in net.named_parameters() if p.requires_grad}
    if not params or any(".vlm_with_expert.vlm." in n for n in params):
        raise ValueError("Expected a frozen VLM and trainable action expert")
    for p in params.values():
        if p.dtype!=torch.float32:
            p.data=p.data.float()
    print(f"Trainable: {sum(p.numel() for p in params.values()):,}   "
          f"GPU: {torch.cuda.get_device_name(0)}",flush=True)
    optim=torch.optim.AdamW(list(params.values()),lr=args.lr,
        betas=(.9,.95),eps=1e-8,weight_decay=1e-10,foreach=False)
    use_amp=torch.cuda.is_bf16_supported() and not args.fp32
    print(f"BF16 autocast={use_amp}   effective batch={args.batch*args.accum}",flush=True)
    def snapshot():
        return {k:p.detach().cpu().contiguous() for k,p in params.items()}
    def restore(state):
        if state.keys()!=params.keys():
            raise ValueError("Mismatched trainable parameter list")
        with torch.no_grad():
            for name,p in params.items():
                p.copy_(state[name])
    val=[]
    for idx,ep in enumerate(episodes):
        if ep["row"]["split"]=="val":
            for phase in (.03,.22,.42,.62,.82,.96):
                val.append((idx,int(phase*len(ep["u"]))))
    def loss(samples):
        b=replay.batch(samples)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=use_amp):
            value,_=net(b)
        if not torch.isfinite(value).item():
            raise FloatingPointError("Non-finite loss. Retry with --fp32 in a new run.")
        return value
    @torch.no_grad()
    def validate():
        net.eval()
        total=0.
        # Identical held-out observations and flow noise at every validation.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED+101)
            for start in range(0,len(val),args.batch):
                samples=val[start:start+args.batch]
                total+=float(loss(samples))*len(samples)
        net.train()
        return total/len(val)
    history=[]
    best=float("inf")
    best_step=last=0
    checkpoint=run/"resume.pt"
    def save_step(step):
        tmp=run/"resume.tmp"
        torch.save(dict(step=step,trainable=snapshot(),optimizer=optim.state_dict(),
                        history=history,best=best,best_step=best_step),tmp)
        tmp.replace(checkpoint)
    def save_best():
        tmp=run/"best_expert.tmp"
        save_file(snapshot(),str(tmp))
        tmp.replace(run/"best_expert.safetensors")
    if args.resume:
        snap=torch.load(checkpoint,map_location="cpu",weights_only=True)
        restore(snap["trainable"])
        optim.load_state_dict(snap["optimizer"])
        history,best,best_step,last=(snap[k] for k in ("history","best","best_step","step"))
        del snap
        gc.collect()
        print(f"Resumed at update {last}",flush=True)
    with v.mj.Renderer(world.m,height=192,width=256) as renderer:
        replay=Replay(v,world,renderer,agent,episodes)
        if not last:
            print("Validation before update 1 (60 frames, fixed noise)",flush=True)
            before=validate()
            history.append(dict(step=0,train_loss=None,val_loss=before))
            write_json(run/"history.json",history)
            print(f"Initial held-out loss {before:.6f}",flush=True)
        net.train()
        t0=perf_counter()
        rolling=[]
        for step in range(last+1,args.steps+1):
            lr=schedule(step,args.steps,args.lr)
            for group in optim.param_groups:
                group["lr"]=lr
            torch.manual_seed(SEED+step)
            optim.zero_grad(set_to_none=True)
            total=0.
            samples=plan(episodes,step,args.batch,args.accum)
            for offset in range(0,len(samples),args.batch):
                z=loss(samples[offset:offset+args.batch])/args.accum
                z.backward()
                total+=z.detach().item()
            grad=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            optim.step()
            rolling.append(total)
            if step==1 or step%20==0 or step==args.steps:
                eta=(perf_counter()-t0)/(step-last)*(args.steps-step)/60.
                print(f"[{step}/{args.steps}] loss={np.mean(rolling[-20:]):.5f} "
                      f"grad={float(grad):.3f} lr={lr:.2g} "
                      f"VRAM={torch.cuda.max_memory_allocated()/2**30:.2f}GiB ETA~{eta:.1f}min",flush=True)
            if step%args.interval==0 or step==args.steps:
                score=validate()
                history.append(dict(step=step,train_loss=float(np.mean(rolling)),val_loss=score))
                rolling.clear()
                if score<best:
                    best,best_step=score,step
                    save_best()
                print(f"Validation {step}: {score:.6f}, best trained step={best_step}",flush=True)
                save_step(step)
                write_json(run/"history.json",history)
    optim.zero_grad(set_to_none=True)
    del optim
    gc.collect()
    torch.cuda.empty_cache()
    restore(load_file(str(run/"best_expert.safetensors"),device="cpu"))
    net.eval()
    folder=run/"best"
    folder.mkdir(exist_ok=True)
    net.save_pretrained(folder)
    if not (folder/"config.json").is_file() or not (folder/"model.safetensors").is_file():
        raise RuntimeError("No single-file LeRobot policy export. See best_expert.safetensors.")
    write_json(folder/"so101_adapter.json",dict(
        calibration="shared with eval_smolvla_4cases.py",state_mean=agent.smean.tolist(),
        state_std=agent.sstd.tolist(),action_mean=agent.amean.tolist(),action_std=agent.astd.tolist(),
        task=v.TASK,views=agent.views,stride=v.STRIDE,rate=v.RATE.tolist(),
        best_step=best_step,val_loss=best,base_val_loss=history[0]["val_loss"]))
    if best>=history[0]["val_loss"]:
        print("Caution: validation loss did not improve over the frozen base.",flush=True)
    print(f"Saved trained step {best_step}: {folder}",flush=True)
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=2000)
    parser.add_argument("--batch",type=int,default=2,help="GPU microbatch size")
    parser.add_argument("--accum",type=int,default=2)
    parser.add_argument("--lr",type=float,default=5e-5)
    parser.add_argument("--interval",type=int,default=250,help="Validation/checkpoint period")
    parser.add_argument("--resume",type=Path,help="A run directory containing resume.pt")
    parser.add_argument("--fp32",action="store_true",help="Disable mixed precision")
    parser.add_argument("--no-eval",action="store_true",help="Skip automatic 120-scene evaluation")
    args=parser.parse_args()
    if min(args.steps,args.batch,args.accum,args.interval)<1 or not 0<args.lr<=.01:
        parser.error("Positive steps, batch, accum, interval and a valid learning rate are required.")
    import eval_smolvla_4cases as v
    if v.ROOT.resolve()!=ROOT.resolve() or v.mj.__version__!="3.3.7":
        raise RuntimeError("Check the SO-101 project directory and MuJoCo 3.3.7")
    if not (v.MODEL/"model.safetensors").is_file():
        raise FileNotFoundError(v.MODEL)
    manifest=json.loads((ROOT/"results/phase09-scene-check-v1/scene_check.json").read_text(encoding="utf-8-sig"))
    for rel,digest in manifest["files"].items():
        if rel.startswith("robotstudio_so101/") and rel.endswith((".xml",".stl")):
            if hashlib.sha256((v.ASSETS/rel).read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f"Asset mismatch: {rel}")
    print("Verifying expert tracks and excluding the 120 evaluation layouts",flush=True)
    test=v.make_scenes()
    records=select_data(ROOT,test)
    episodes=dataset(ROOT,records)
    for split in ("train","val"):
        subset=[r for r in records if r["split"]==split]
        print(split,len(subset),"episodes",sum(r["frames"] for r in subset),"frames",
              dict(Counter(r["group"] for r in subset)),flush=True)
    run=args.resume or ROOT/"outputs/smolvla_ft"/datetime.now().strftime("ft50_%Y%m%d_%H%M%S_%f")
    run=run.resolve()
    print("Run:",run,flush=True)
    def script_hash(file):
        return hashlib.sha256(Path(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    settings=dict(seed=SEED,chunk=CHUNK,steps=args.steps,batch=args.batch,accum=args.accum,
                  lr=args.lr,interval=args.interval,fp32=args.fp32,eval_script=script_hash(v.__file__),
                  train_script=script_hash(__file__),scene_hashes=[r["scene"] for r in test],
                  demonstrations=records,base=str(v.MODEL),task=v.TASK)
    if args.resume:
        if json.loads((run/"settings.json").read_text(encoding="utf-8"))!=settings:
            parser.error("Changed data or settings. Use the original options or start a fresh run.")
        if not (run/"resume.pt").is_file():
            parser.error("No completed checkpoint yet. Start a new run.")
    else:
        run.mkdir(parents=True,exist_ok=False)
        write_json(run/"settings.json",settings)
        v.save_csv(run/"demonstrations.csv",records)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this interpreter")
    trained=train(v,torch,args,run,episodes)
    if not args.no_eval:
        import gc
        import subprocess
        gc.collect()
        torch.cuda.empty_cache()
        print("Starting held-out SmolVLA evaluation (4 x 30) ...",flush=True)
        subprocess.run([sys.executable,"-B","-u",str(v.__file__),"--model",str(trained)],
                       cwd=ROOT,check=True)


if __name__=="__main__":
    main()
