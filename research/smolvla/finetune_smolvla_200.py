"""Continue FT50 from its exported step 1750. Uses only the local SO-101 project.
The user launches this script. It never controls hardware or downloads weights.
Default: 2000 extra updates, then the original 120 simulations in a separate process.
--no-eval skips the final simulations. --resume RUN_DIR resumes a new-style run.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np

PARENT = "ft50_20261228_173824_640640"
SEED = 20261229


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def select(ft, root, parent, test):
    forbidden = {ft.placement(r) for r in test}
    seeds = {int(r["seed"]) for r in test}
    pool = {}
    for r in ft.candidates(root):
        if r["seed"] in seeds or ft.placement(r) in forbidden:
            continue
        pool[r["seed"]] = dict(r)
        seeds.add(r["seed"])
        forbidden.add(ft.placement(r))
    records = []
    for old in parent["demonstrations"]:
        r = pool.pop(int(old["seed"]))
        if ft.placement(r) != ft.placement(old):
            raise ValueError("FT50 demonstration changed")
        records.append(dict(r, split=old["split"]))
    # Keep every FT50 split intact. Hold out four additional negative-Y
    # and six positive-Y scenes which were unseen during FT50.
    rng = random.Random(SEED)
    extra = sorted(pool.values(), key=lambda r: r["seed"])
    rng.shuffle(extra)
    for negative, n in ((True, 4), (False, 6)):
        candidates = [r for r in extra if r["group"] == "cube" and (r["cube_y"] < 0) == negative]
        if len(candidates) < n:
            raise ValueError("Insufficient new validation scenes")
        for r in candidates[:n]:
            records.append(dict(r, split="val"))
            extra.remove(r)
    extra.sort(key=lambda r: (r["cube_y"] >= 0, r["group"] == "narrow"))
    records.extend(dict(r, split="train") for r in extra[:150])
    if len(records) != 220 or len({ft.placement(r) for r in records}) != len(records):
        raise ValueError("Expected 220 distinct demonstration scenes")
    return records


def closing_index(ep):
    # Largest closing movement in a 15-action window, using only the expert.
    return int(np.argmax(ep["q"][:-15, 5] - ep["u"][14:, 5]))


class Sampler:
    def __init__(self, episodes):
        self.eps = episodes
        self.start = [i for i, ep in enumerate(episodes) if ep["row"]["split"] == "train"]
        self.val = [i for i, ep in enumerate(episodes) if ep["row"]["split"] == "val"]
        self.side = {s:[i for i in self.start if (episodes[i]["row"]["cube_y"] < 0) == s]
                     for s in (False, True)}
        self.close = [closing_index(ep) for ep in episodes]
        if not all(self.side.values()) or len(self.start) != 200 or len(self.val) != 20:
            raise ValueError("Check training split and cube positions")

    def batch(self, step):
        rng = random.Random(SEED + step)
        # One onset example per update, alternating sides. In each four
        # updates both sides appear at frame zero and during early motion.
        i = rng.choice(self.side[step % 2 == 0])
        t = 0 if (step-1) % 4 < 2 else rng.randrange(1, 15)
        samples = [(i, t)]
        j = rng.choice(self.start)
        samples.append((j, self.close[j] + rng.randint(-16, 6)))
        for _ in range(2):
            j = rng.choice(self.start)
            samples.append((j, rng.randrange(len(self.eps[j]["u"]))))
        rng.shuffle(samples)
        return samples


def train(ft, v, torch, args, parent, out, eps, sampler):
    from safetensors.torch import save_file, load_file
    from lerobot.utils.constants import ACTION
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    world = v.World(v.ASSETS)
    agent = v.Agent(parent / "best")
    net = agent.net
    params = {n:p for n,p in net.named_parameters() if p.requires_grad}
    if not params or not net.config.train_expert_only or net.config.chunk_size != 50:
        raise ValueError("Expected the original expert-only policy")
    if any(".vlm_with_expert.vlm." in n for n in params):
        raise ValueError("Expected frozen VLM")
    for p in params.values():
        if p.dtype != torch.float32:
            p.data = p.data.float()
    optim = torch.optim.AdamW(list(params.values()), lr=args.lr, betas=(.9,.95),
                              weight_decay=1e-10, eps=1e-8, foreach=False)
    print(f"Starting from {parent / 'best'} | {sum(p.numel() for p in params.values()):,} trainable")
    print("Each update: 1 start, 1 closing window, 2 full-episode random frames.", flush=True)
    amp = torch.cuda.is_bf16_supported() and not args.fp32
    def snapshot():
        return {key:p.detach().cpu().contiguous() for key,p in params.items()}

    @torch.no_grad()
    def restore(state):
        if state.keys() != params.keys():
            raise ValueError("Trainable parameters changed")
        for key,p in params.items():
            p.copy_(state[key])

    def loss(samples):
        b = replay.batch(samples)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            value,_ = net(b)
        if not torch.isfinite(value).item():
            raise FloatingPointError("Non-finite loss. Consider --fp32 in a fresh run.")
        return value

    @torch.no_grad()
    def validation():
        # Keep the broad loss, plus separate sign-balanced pan error at HOME
        # and gripper error at the most important closing window.
        net.eval()
        idx = sampler.val
        broad = [(i, int(len(eps[i]["u"])*f)) for i in idx for f in (.03,.22,.42,.62,.82,.96)]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(SEED + 99)
            val = sum(float(loss(broad[k:k+2])) for k in range(0,len(broad),2))/(len(broad)/2)
            pan = {True:[], False:[]}
            grip, demo, model = [], [], []
            for start in (True, False):
                for k in range(0, len(idx), 2):
                    samples = [(i, 0 if start else sampler.close[i]) for i in idx[k:k+2]]
                    b = replay.batch(samples)
                    b.pop(ACTION)
                    b.pop("action_is_pad")
                    for noise in (170010, 170011):
                        agent.reset(noise)
                        z = net.predict_action_chunk(dict(b))[:,14,:].detach().float().cpu().numpy()
                        pred = z * agent.astd + agent.amean
                        if pred.shape != (len(samples), 6) or not np.isfinite(pred).all():
                            raise ValueError("Invalid validation action")
                        for j,(i,t) in enumerate(samples):
                            ep = eps[i]
                            target = ep["u"][t+14]
                            err = np.abs(np.degrees(pred[j]-target))
                            if start:
                                pan[ep["row"]["cube_y"] < 0].append(err[0])
                            else:
                                grip.append(err[5])
                                demo.append(np.degrees(ep["q"][t,5]-target[5]))
                                model.append(np.degrees(ep["q"][t,5]-pred[j,5]))
        net.train()
        return dict(broad_loss=float(val), pan_pos_mae=float(np.mean(pan[False])),
                    pan_neg_mae=float(np.mean(pan[True])), gripper_mae=float(np.mean(grip)),
                    demo_closing_deg=float(np.median(demo)), predicted_closing_deg=float(np.median(model)))

    def score(metrics, baseline):
        # Equal weight to general flow loss, initial pan and closure.
        # Average errors across sides first, so sparse negative Y is represented.
        def pan(d):
            return (d["pan_pos_mae"]+d["pan_neg_mae"])/2
        return (metrics["broad_loss"]/max(1e-8,baseline["broad_loss"])
                + pan(metrics)/max(1e-8,pan(baseline))
                + metrics["gripper_mae"]/max(1e-8,baseline["gripper_mae"]))/3

    history = []
    last = 0
    best = float("inf")
    best_step = None
    ck = out/"resume.pt"
    if args.resume:
        state = torch.load(ck,map_location="cpu",weights_only=True)
        restore(state["params"])
        optim.load_state_dict(state["optimizer"])
        history, last = state["history"], state["step"]
        best_step, best = state["best_step"], state["best"]
        del state
        print("Resumed after update", last)
    def report(step, rolling):
        nonlocal best_step, best
        metrics = validation()
        value = score(metrics, history[0] if history else metrics)
        if not np.isfinite(value):
            raise ValueError("Non-finite validation score")
        history.append(dict(step=step, score=value, train_loss=rolling, **metrics))
        if step and value < best:
            tmp = out/"best_expert.tmp"
            save_file(snapshot(), str(tmp))
            tmp.replace(out/"best_expert.safetensors")
            best, best_step = value, step
        print(f"Update {step} | relative score {value:.3f} (lower is better) | "
              f"pan MAE Y+ {metrics['pan_pos_mae']:.2f}, Y- {metrics['pan_neg_mae']:.2f} deg | "
              f"closing {metrics['predicted_closing_deg']:.2f} / {metrics['demo_closing_deg']:.2f} deg | "
              f"gripper MAE {metrics['gripper_mae']:.2f} deg",flush=True)
        ft.write_json(out/"history.json", history)
        if step:
            tmp = out/"resume.tmp"
            torch.save(dict(params=snapshot(),optimizer=optim.state_dict(),step=step,
                            best=best,best_step=best_step,history=history),tmp)
            tmp.replace(ck)

    with v.mj.Renderer(world.m,height=192,width=256) as renderer:
        replay = ft.Replay(v,world,renderer,agent,eps)
        if not last:
            report(0,None)
        net.train()
        t0 = perf_counter()
        rolling = []
        for step in range(last+1, args.steps+1):
            torch.manual_seed(SEED+step)
            for g in optim.param_groups:
                g["lr"] = ft.schedule(step,args.steps,args.lr)
            samples = sampler.batch(step)
            optim.zero_grad(set_to_none=True)
            total = 0.
            for k in (0,2):
                part = loss(samples[k:k+2])/2
                part.backward()
                total += float(part.detach())
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            optim.step()
            rolling.append(total)
            if step==1 or step%20==0 or step==args.steps:
                eta = (perf_counter()-t0)/(step-last)*(args.steps-step)/60.
                print(f"[{step}/{args.steps}] loss={np.mean(rolling[-20:]):.5f} "
                      f"VRAM={torch.cuda.max_memory_allocated()/2**30:.2f} GiB ETA~{eta:.1f} min",flush=True)
            if step%args.interval==0 or step==args.steps:
                optim.zero_grad(set_to_none=True)
                report(step,float(np.mean(rolling)))
                rolling.clear()
    del optim
    gc.collect()
    torch.cuda.empty_cache()
    restore(load_file(str(out/"best_expert.safetensors"),device="cpu"))
    net.eval()
    dest = out / "best"
    dest.mkdir(exist_ok=True)
    net.save_pretrained(dest)
    if not (dest/"model.safetensors").is_file() or not (dest/"config.json").is_file():
        raise RuntimeError("Missing exported model")
    adapter = read(parent/"best"/"so101_adapter.json")
    old_step = adapter["best_step"]
    meta = {k:x for k,x in adapter.items() if k not in ("val_loss","base_val_loss")}
    meta.update(parent_step=old_step, extra_updates=best_step, best_step=old_step+best_step,
                validation_score=best, parent_path=str(parent))
    ft.write_json(dest/"so101_adapter.json",meta)
    print(f"Best new checkpoint at +{best_step} | score {best:.4f} vs parent 1.0000",flush=True)
    if best >= 1:
        print("No improvement on combined validation score. Parent checkpoint retained separately.",flush=True)
    return dest


def compare(root, out, parent, dest, test, v):
    """Compare complete matched evaluations, including first-step failures."""
    results = root/"outputs/smolvla"
    base = results/"vla4_20261228_175448_205239"
    expected = {(r["group"], int(r["seed"]), r["scene"]) for r in test}
    def rows(folder, model):
        settings = read(folder/"settings.json")
        if Path(settings["model"]).resolve() != model.resolve() or settings["stride"] != 15:
            raise ValueError("Unexpected model or stride")
        with (folder/"trials.csv").open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        if len(data)!=120 or {(r["group"],int(r["seed"]),r["scene"]) for r in data}!=expected:
            raise ValueError("Expected the same 120 distinct trials")
        return data
    before = rows(base, parent/"best")
    candidates = [p.parent for p in results.glob("vla4_*/settings.json")
                  if Path(read(p)["model"]).resolve()==dest.resolve()]
    if len(candidates)!=1:
        raise ValueError("Could not uniquely identify new evaluation")
    after = rows(candidates[0], dest)
    table = []
    for group in v.GROUPS:
        a = [r for r in before if r["group"]==group]
        b = [r for r in after if r["group"]==group]
        if len(a)!=30 or len(b)!=30:
            raise ValueError("Unbalanced evaluation")
        def hits(data, key="complete"):
            return sum(int(r[key]) for r in data)
        delta = round(100*(hits(b)-hits(a))/30, 1)
        table.append(dict(group=group, n=30, ft50_success=hits(a), ft200_success=hits(b),
                          ft50_pct=round(100*hits(a)/30,1), ft200_pct=round(100*hits(b)/30,1),
                          delta_pp=delta, bilateral=hits(b,"bilateral"), lift=hits(b,"lift"),
                          hold=hits(b,"hold"), placed=hits(b,"placed"),
                          first_step_stops=sum(int(r["physics_steps"])==1 for r in b)))
        print(f"{group:7s} FT50 {hits(a)}/30 -> FT200 {hits(b)}/30 ({delta:+.1f} pp)"
              f"  bilateral {hits(b,'bilateral')}/30  hold {hits(b,'hold')}/30")
    v.save_csv(out/"comparison.csv",table)
    print("Comparison",out/"comparison.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.home()/"SO-101-learning")
    ap.add_argument("--steps",type=int,default=2000)
    ap.add_argument("--lr",type=float,default=3e-5)
    ap.add_argument("--interval",type=int,default=500)
    ap.add_argument("--resume",type=Path)
    ap.add_argument("--fp32",action="store_true")
    ap.add_argument("--no-eval",action="store_true")
    args = ap.parse_args()
    if min(args.steps,args.interval)<1 or not (0 < args.lr <= .01):
        ap.error("Invalid steps, interval or learning rate")
    root = args.root.resolve()
    parent = root/"outputs/smolvla_ft"/PARENT
    out = args.resume.resolve() if args.resume else parent.parent/datetime.now().strftime("ft200_%Y%m%d_%H%M%S_%f")
    cfg = read(parent/"settings.json")
    src = root/"research/smolvla"
    if digest(src/"finetune_smolvla.py") != cfg["train_script"] or digest(src/"eval_smolvla_4cases.py") != cfg["eval_script"]:
        ap.error("Use the original FT50 scripts and adapter for a fair comparison.")
    if not (parent/"best/model.safetensors").is_file():
        ap.error("Local FT50 checkpoint missing")
    if args.resume and (out == parent or not (out/"resume.pt").is_file() or (out/"best/model.safetensors").exists()):
        ap.error("Resume only an interrupted FT200 run, before export.")
    os.chdir(root)
    sys.path.insert(0,str(src))
    import finetune_smolvla as ft
    import eval_smolvla_4cases as v
    if v.mj.__version__ != "3.3.7" or v.STRIDE!=15 or v.ROOT.resolve()!=root:
        ap.error("Mismatch in MuJoCo, stride or project")
    adapter = read(parent/"best"/"so101_adapter.json")
    if adapter["best_step"]!=1750 or adapter["task"]!=v.TASK or adapter["stride"]!=15:
        ap.error("Unexpected FT50 adapter")
    test = v.make_scenes()
    if cfg["scene_hashes"] != [r["scene"] for r in test]:
        ap.error("Changed evaluation layouts")
    manifest = read(root/"results/phase09-scene-check-v1/scene_check.json")
    for rel,expected in manifest["files"].items():
        if rel.startswith("robotstudio_so101/") and rel.endswith((".xml",".stl")):
            if hashlib.sha256((v.ASSETS/rel).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Asset mismatch {rel}")
    records = select(ft,root,cfg,test)
    episodes = ft.dataset(root,records)
    old = {r["seed"]:r["sha256"] for r in cfg["demonstrations"]}
    for r in records:
        if r["seed"] in old and r["sha256"]!=old[r["seed"]]:
            raise ValueError("Changed FT50 source archive")
    sampler = Sampler(episodes)
    for split in ("train","val"):
        rows = [r for r in records if r["split"]==split]
        print(split,len(rows),"negative Y",sum(r["cube_y"]<0 for r in rows),dict(Counter(r["group"] for r in rows)))
    settings = dict(parent=str(parent), parent_step=1750, lr=args.lr, seed=SEED, steps=args.steps,
                    interval=args.interval, fp32=args.fp32, batch=2, accum=2, chunk=50,
                    train_script=digest(Path(__file__).resolve()),eval_script=cfg["eval_script"],
                    scene_hashes=cfg["scene_hashes"], demonstrations=records,task=v.TASK)
    if args.resume:
        if read(out/"settings.json")!=settings:
            ap.error("Resume with the original settings and files.")
    else:
        out.mkdir(parents=True,exist_ok=False)
        ft.write_json(out/"settings.json",settings)
        v.save_csv(out/"demonstrations.csv",records)
    print("New run",out,flush=True)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use the Python 3.12 virtual environment.")
    dest = train(ft,v,torch,args,parent,out,episodes,sampler)
    print("Model",dest,flush=True)
    if not args.no_eval:
        gc.collect()
        torch.cuda.empty_cache()
        print("Evaluating the same 120 scenes with unchanged scoring and control limits.",flush=True)
        subprocess.run([sys.executable,"-B","-u",str(v.__file__),"--model",str(dest),"--all"],
                       cwd=root,check=True)
        try:
            compare(root,out,parent,dest,test,v)
        except (OSError,ValueError,KeyError) as exc:
            print("Evaluation saved. Matched comparison unavailable:",exc)


if __name__=="__main__":
    main()
