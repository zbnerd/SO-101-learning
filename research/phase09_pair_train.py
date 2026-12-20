"""9r-g. One torchrun, BC then ACT. No Diffusion parameters or network inputs."""
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import monotonic
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from phase09_real_models import RealPolicy
from phase09_real_stream import COUNT, N, apply_issues, statistics, tensors
from phase09_real_train import BATCH, INPUT, REVISION, SEED
from phase09_resume_state import indices, position, sha
from phase09_resume_train import staged
from phase09_vault_codec import combined, load_timeline
from phase09_vault_metrics import BlockMeter, measure_allreduce
from phase09_pair_feed import supply
from phase09_pair_state import (KINDS, STEPS, capture, output, path_for, report,
                                reset_rng, restore, save_checkpoint, save_json, store, validate_cursor)


class Objective(RealPolicy):
    """Keep the original networks and objectives, retaining per-axis diagnostics."""
    def forward(self, x, images, tasks, views, y, valid):
        pred = self._condition(x, images, tasks, views)
        if self.kind == "bc":
            return (self.head(pred).float()-y[:, 0]).square()
        errors = (pred.float()-y).abs().masked_fill(~valid[:, :, None], 0)
        return errors.sum(dim=1)/valid.sum(dim=1, keepdim=True)


def inputs(rank):
    root = Path(__file__).resolve().parent
    contract = json.loads((root/"vault-contract.json").read_text())
    blocks, timeline = {}, [None]
    if rank == 0:
        entries, paths = combined(INPUT, lambda n: print("CACHE_INDEX", n, flush=True))
        if hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest() != contract["entries"]:
            raise ValueError("Wrong cache. Attach Repair 01 v2 and Part 02–06 v2.")
        timeline[0] = str(paths["timeline.npz"])
        for key, digest in contract["index"].items():
            if entries[key][1] != digest:
                raise ValueError(f"Cache version mismatch {key}")
            if key.endswith(".json"):
                for item in json.loads(paths[key].read_text())["blocks"]:
                    k = item["index"]
                    name = f"rgb-{k:03d}.bin"
                    blocks[k] = paths[name], item, entries[name][1]
    dist.broadcast_object_list(timeline, src=0)
    rows = load_timeline(Path(timeline[0]))
    stats = [None]
    if rank == 0:
        stats[0] = {k:torch.tensor(v, dtype=torch.float32) for k,v in statistics(rows).items()}
    dist.broadcast_object_list(stats, src=0)
    runtime = {p.name:sha(p) for p in root.glob("phase09_*.py")}
    return rows, blocks, stats[0], dict(cache=contract["entries"], code=runtime)


def batch_update(ddp, batch, inputs, stats, opt, scaler, scheduler):
    x, y, valid, tasks, mask, images, idx = inputs
    x = (x-stats["mean"])/stats["sd"]
    y = (y/stats["action_sd"]).masked_fill(~valid[:, :, None], 0)
    images = images.permute(0, 1, 4, 2, 3).float()/255
    images = (images-stats["rgb_mean"])/stats["rgb_sd"]
    for attempt in range(8):
        opt.zero_grad(set_to_none=True)
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        with torch.autocast("cuda", dtype=torch.float16):
            axis = ddp(x, images, tasks.long(), mask, y, valid)
            # DDP averages gradients across two ranks, even for unequal last batches.
            loss = axis.mean(1).sum()*(2/len(batch))
        middle.record()
        scaler.scale(loss).backward()
        end.record()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.)
        if not torch.isfinite(loss).item() or torch.isnan(norm).item():
            raise FloatingPointError("Nonfinite loss or NaN gradient")
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale:
            if not torch.isfinite(norm).item():
                raise FloatingPointError("Nonfinite gradient")
            scheduler.step()
            return axis.detach().double().sum(0), idx, (start, middle, end)
        print("AMP overflow · retry same batch", attempt+1, flush=True)
    raise FloatingPointError("Repeated AMP overflow")


def train(kind, rank, device, rows, blocks, stats, runtime, deadline):
    started = monotonic()
    lr = 1e-3 if kind == "bc" else 5e-4
    folder = output(kind)
    folder.mkdir(exist_ok=True, parents=True)
    spec = dict(kind=kind, revision=REVISION, batch=BATCH, seed=SEED, fps=30, epochs=1,
                tasks=rows["vocab"], axes=rows["names"], count=COUNT, frames=N, source=runtime,
                lr=lr, decay=1e-4, clip=1., optimizer="AdamW", scheduler="constant",
                world_size=2, amp="fp16", objective="MSE" if kind=="bc" else "masked MAE")
    ck, source = restore(kind, INPUT, spec, rows, stats)
    if ck is None and (os.environ.get("SO101_REQUIRE_RESUME") == kind or
                       (kind == "bc" and (os.environ.get("SO101_REQUIRE_RESUME") == "act" or
                       path_for("act").exists() or any(INPUT.rglob(path_for("act").name))))):
        raise FileNotFoundError(f"{kind} 저장본이 없습니다. 이전 Output을 연결하세요.")
    torch.manual_seed(SEED)
    net = Objective(kind, len(rows["vocab"])).to(device)
    if ck:
        net.load_state_dict(ck["model"], strict=True)
    ddp = DistributedDataParallel(net, device_ids=[rank], output_device=rank)
    meter = BlockMeter(device)
    ddp.register_comm_hook(meter, measure_allreduce)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    history, decoded, summed = [], [], 0.
    if ck:
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if (len(opt.state) != len(list(net.parameters())) or opt.param_groups[0]["lr"] != lr
                or any(v["step"].item() != ck["step"] or not torch.isfinite(v["exp_avg"]).all()
                       or not torch.isfinite(v["exp_avg_sq"]).all() for v in opt.state.values())):
            raise ValueError("Invalid optimizer state")
        history, decoded, summed = ck["history"], ck["decoded_issues"], ck["sum_loss"]
        reset_rng(ck["rng"][rank], device)
    else:
        random.seed(SEED+rank)
        np.random.seed(SEED+rank)
        torch.manual_seed(SEED+rank)
    apply_issues(rows, decoded)
    cursor = len(history)
    step, frames, visited, counts = position(rows, cursor)
    start_step = saved = step
    start_counts = counts.copy()
    saved_at = ck["saved_at"] if ck else None
    peers = [None, None]
    dist.all_gather_object(peers, (step, cursor, torch.cuda.get_device_name(device)))
    if any(x[:2] != (step, cursor) for x in peers):
        raise ValueError("DDP resume mismatch")
    if rank == 0:
        print(kind.upper(), "Resume" if ck else "New", step, "frames", frames,
              "source", source, "workers", peers, flush=True)
        if ck and source != path_for(kind):
            import shutil
            store(path_for(kind), lambda p: shutil.copyfile(source, p))
            source = path_for(kind)
    stream = torch.cuda.Stream(device=device)
    s = {k:v.to(device) for k,v in stats.items()}
    paired = int(rows["sizes"][:visited][rows["views"][:visited].all(1)].sum())
    metrics, sync, temp = [], 0., None

    def notify(status, mean, loss=None, axes=None):
        if rank == 0:
            event = dict(kind=kind, step=step, steps=STEPS, frames=frames, episodes=visited,
                         paired=paired, saved=saved, saved_at=saved_at, status=status, lr=lr,
                         loss=loss, mean=mean, axes=axes, objective=spec["objective"],
                         metrics=metrics, nccl_ms=sync, tmp=str(temp) if temp else "",
                         checkpoint=str(path_for(kind)), session_hours=9.5)
            print("REAL_PROGRESS "+json.dumps(event, allow_nan=False), flush=True)

    notify("저장 위치 확인", summed/max(1,frames))
    if cursor < len(rows["spans"]):
        with supply(rank, blocks, cursor) as (temp, read):
            for k in range(cursor, len(rows["spans"])):
                i, j = rows["spans"][k]
                if i != visited or rows["starts"][i] != frames:
                    raise ValueError("Data cursor changed")
                notify(f"블록 {k+1}/289 · CPU 입력 대기", summed/max(1,frames))
                meter.begin()
                tick = monotonic()
                issues, rgb = read(k)
                decoded.extend(issues)
                apply_issues(rows, issues)
                data = tensors(rows, i, j)
                wait = monotonic()-tick
                n = len(data[0])
                if rgb.shape != (n,2,96,128,3) or rgb.dtype != np.uint8:
                    raise ValueError("Bad RGB buffer")
                batches = indices(n, k)
                visits = torch.zeros(n, dtype=torch.int32, device=device)
                total = torch.zeros(6, dtype=torch.float64, device=device)
                timing, seen, local = [], 0, counts[rank]
                for b, batch, loaded in staged(data, rgb, batches, rank, device, stream, meter):
                    errors, idx, events = batch_update(ddp, batch, loaded, s, opt, scaler, scheduler)
                    timing.append(events)
                    visits[idx] += 1
                    total += errors
                    local += len(idx)
                    seen += len(batch)
                    frames += len(batch)
                    paired += int(data[4][batch].all(1).sum())
                    step += 1
                    if b % 8 and b+1 != len(batches):
                        continue
                    fw = sum(a.elapsed_time(m) for a,m,z in timing)/len(timing)
                    bw = sum(m.elapsed_time(z) for a,m,z in timing)/len(timing)
                    packet = torch.zeros((2,11), dtype=torch.float64, device=device)
                    packet[rank,:6] = total
                    packet[rank,6:] = torch.tensor([local,fw,bw,wait,
                        torch.cuda.max_memory_allocated(device)/2**20], device=device)
                    tick = monotonic()
                    dist.all_reduce(packet)
                    table = packet.cpu().numpy()
                    sync = (monotonic()-tick)*1000
                    counts = table[:,6].astype(int).tolist()
                    value = float(table[:,:6].sum()/6)
                    axes = (table[:,:6].sum(0)/seen).tolist()
                    metrics = [dict(samples=c, new=c-start_counts[r], forward_ms=float(table[r,7]),
                                    backward_ms=float(table[r,8]), data_wait_s=float(table[r,9]))
                               for r,c in enumerate(counts)]
                    if not math.isfinite(value) or sum(counts) != frames:
                        raise ValueError("Invalid loss or rank coverage")
                    if b+1 == len(batches):
                        visited = j
                    notify(f"블록 {k+1}/289 · DDP 학습", (summed+value)/frames, value/seen, axes)
                del rgb
                dist.all_reduce(visits)
                if (not torch.all(visits==1).item() or seen != n or frames != rows["starts"][j] or
                        paired != int(rows["sizes"][:j][rows["views"][:j].all(1)].sum())):
                    raise ValueError("Invalid block coverage")
                with (folder/f"rank{rank}.jsonl").open("a") as log:
                    log.write(json.dumps(dict(step=step, cursor=k, samples=local, input_wait_s=wait,
                              forward_ms=fw, backward_ms=bw, **meter.report(temp,k)), allow_nan=False)+"\n")
                summed += value
                mean = summed/frames
                states = [None,None]
                dist.all_gather_object(states,capture(device))
                if rank == 0:
                    (temp/f"{k}.done").touch()
                    history.append(dict(step=step, frames=frames, loss=value/n, mean=mean,
                                        axis_loss=axes, metrics=metrics, nccl_ms=sync))
                    epoch = int(k+1 == len(rows["spans"]))
                    ck = dict(spec=spec, model=net.state_dict(), optimizer=opt.state_dict(),
                              scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                              rng=states, step=step, frames=frames, episodes=visited, epoch=epoch,
                              cursor=0 if epoch else k+1, rank_samples=counts, stats=stats,
                              decoded_issues=decoded, history=history, sum_loss=summed,
                              curve=[dict(epoch=1,step=step,frames=frames,loss=mean)] if epoch else [])
                    validate_cursor(ck, rows)
                    source = save_checkpoint(kind, ck, source)
                    saved, saved_at = step, ck["saved_at"]
                    report(kind, rows, ck, monotonic()-started, start_step, table[:,10].tolist())
                    notify(f"블록 {k+1}/289 · 저장 완료",mean,value/n,axes)
                stop = torch.tensor(int(monotonic() >= deadline), device=device)
                dist.broadcast(stop,src=0)
                if stop.item() and step < STEPS:
                    return False
    if rank == 0:
        ck = torch.load(path_for(kind), map_location="cpu", weights_only=True)
        validate_cursor(ck, rows)
        if step != STEPS or ck["epoch"] != 1 or frames != N:
            raise ValueError("Incomplete final checkpoint")
        check = RealPolicy(kind, len(rows["vocab"]))
        check.load_state_dict(ck["model"], strict=True)
        if any(not torch.equal(v.cpu(), check.state_dict()[k]) for k,v in net.state_dict().items()):
            raise ValueError("Final reload mismatch")
        if start_step == STEPS:
            report(kind, rows, ck, 0., start_step, [])
        task = next(k for k,v in rows["vocab"].items()
                    if v.strip().rstrip(".").lower()=="place each object in the plastic bin")
        export = dict(state_dict=check.legacy_state(task), stats=stats, task=rows["vocab"][task],
                      task_index=task, kind=kind, fps=30, revision=REVISION, epoch=1)
        path = path_for(kind,"bin")
        store(path, lambda p: torch.save(export,p))
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if any(not torch.equal(v,loaded["state_dict"][k]) for k,v in export["state_dict"].items()):
            raise ValueError("Export mismatch")
        save_json(folder/"verified.json",dict(kind=kind,step=step,epoch=1,frames=N,episodes=COUNT,
                  resume_sha256=sha(path_for(kind)),export_sha256=sha(path)))
        notify("Verified · 1에폭 완료",summed/frames,history[-1]["loss"],history[-1]["axis_loss"])
        print("Verified",kind.upper(),step,frames,visited,flush=True)
    dist.barrier(device_ids=[rank])
    return True


def run():
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    device = torch.device("cuda",rank)
    torch.cuda.set_device(device)
    if int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count()!=2 or "T4" not in torch.cuda.get_device_name(device):
        raise RuntimeError("T4 × 2 required")
    dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=10))
    try:
        rows, blocks, stats, runtime = inputs(rank)
        deadline = monotonic()+float(sys.argv[1])*3600
        for kind in KINDS:
            if not train(kind,rank,device,rows,blocks,stats,runtime,deadline):
                if rank==0:
                    print("세션 예산 도달 · Save Output 후 저장본을 연결하세요.",flush=True)
                return
            torch.cuda.reset_peak_memory_stats(device)
        if rank==0:
            print("Verified BC + ACT · Quick Save → Save Output",flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    warnings.filterwarnings("once", category=FutureWarning, module=r"torch\..*")
    warnings.filterwarnings("once", category=DeprecationWarning, module=r"torch\..*")
    run()
