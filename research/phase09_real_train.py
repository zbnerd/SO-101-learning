"""9r-g. Full-corpus pretraining in Kaggle Draft. torchrun --nproc_per_node=2."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from phase09_real_media import REVISION
from phase09_real_stream import COUNT, N, Streams, apply_issues, read_rows, statistics, tensors
from phase09_real_models import RealPolicy

BATCH = 256
SEED = 43
INPUT = Path("/kaggle/input")


def atomic(path, write):
    new = path.with_suffix(".partial")
    write(new)
    new.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(output, spec):
    paths = list(INPUT.rglob(output.name)) + [output]
    best = None
    for p in paths:
        if p.is_file():
            ck = torch.load(p, map_location="cpu", weights_only=True)
            if ck["spec"] != spec:
                raise ValueError(f"Incompatible checkpoint {p}")
            if best is None or best["step"] < ck["step"]:
                best = ck
            elif best["step"] == ck["step"] and any(
                    not torch.equal(v, ck["model"][k]) for k, v in best["model"].items()):
                raise ValueError("Conflicting checkpoints at same step")
    return best


def run(kind, epochs, hours):
    start = monotonic()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert torch.cuda.device_count() == dist.get_world_size() == 2
    assert "T4" in torch.cuda.get_device_name(device)
    print(f"Worker {rank} · {torch.cuda.get_device_name(device)}", flush=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    tmp = Path("/kaggle/temp")/f"real_{kind}"
    folder = Path("/kaggle/working")/f"real_{kind}"
    tmp.mkdir(exist_ok=True, parents=True)
    folder.mkdir(exist_ok=True, parents=True)
    latest = folder/f"real4367_{kind}_resume.pt"
    rows = read_rows()
    if rank == 0:
        print("관절 입력", len(rows["ep"]), "에피소드", len(rows["q"]), "시점 ·",
              "메타데이터 검사에서 제외한 카메라 구간", len(rows["issues"]), flush=True)
    spec = dict(kind=kind, revision=REVISION, batch=BATCH, seed=SEED, fps=30, tasks=rows["vocab"],
                axes=rows["names"], count=COUNT, frames=N, source={
                    p.name: digest(p) for p in Path(__file__).parent.glob("phase09_real_*.py")
                    if p.stem not in ("phase09_real_progress", "phase09_real_notebook")})
    ck = checkpoint(latest, spec)
    decoded_issues = ck["decoded_issues"] if ck else []
    apply_issues(rows, decoded_issues)

    def save_alignment():
        if rank == 0:
            log = dict(metadata=rows["issues"], decoded=decoded_issues)
            atomic(folder/"alignment.json", lambda p: p.write_text(json.dumps(log, indent=2)))

    save_alignment()
    net = RealPolicy(kind, len(rows["vocab"])).to(device)
    ddp = DistributedDataParallel(net, device_ids=[rank])
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3 if kind == "bc" else 5e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    torch.manual_seed(SEED+rank)
    if ck:
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"][rank][0])
        torch.cuda.set_rng_state(ck["rng"][rank][1], device)
        epoch, cursor, step = ck["epoch"], ck["cursor"], ck["step"]
        curve, sum_loss, stats = ck["curve"], ck["sum_loss"], ck["stats"]
    else:
        epoch = cursor = step = 0
        curve, sum_loss = [], 0.
        stats = {k:torch.tensor(v, dtype=torch.float32) for k,v in statistics(rows).items()}
    if rank == 0:
        print("Resume" if ck else "New", kind, "step", step, "epoch index", epoch, flush=True)
    state = torch.tensor([epoch, cursor, step], device=device)
    leader = state.clone()
    dist.broadcast(leader, src=0)
    assert torch.equal(leader, state)
    s = {k:v.to(device) for k,v in stats.items()}
    spans = rows["spans"]
    steps_per_epoch = sum((int(rows["starts"][j]-rows["starts"][i])+BATCH-1)//BATCH
                          for i,j in spans)
    streams = Streams(rows, tmp) if rank == 0 and epoch < epochs else None
    pairs = rows["views"].all(1)
    npaired = np.r_[0, (pairs*rows["sizes"]).cumsum()]

    def notify(status, i, extra=0, rgb=0, loss=None):
        if rank == 0:
            msg = dict(kind=kind, epoch=min(epoch+1, epochs), epochs=epochs, session_hours=hours,
                       frames=int(rows["starts"][i]+extra), episodes=int(i),
                       paired=int(npaired[i]+rgb), step=step, steps=steps_per_epoch*epochs,
                       saved=saved_step, loss=loss, status=status)
            print("REAL_PROGRESS "+json.dumps(msg, allow_nan=False), flush=True)

    def save():
        states = [None, None]
        dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state(device)))
        if rank == 0:
            obj = dict(spec=spec, model=net.state_dict(), optimizer=optimizer.state_dict(),
                       scaler=scaler.state_dict(), rng=states, epoch=epoch, cursor=cursor,
                       step=step, curve=curve, sum_loss=sum_loss, stats=stats,
                       decoded_issues=decoded_issues)
            atomic(latest, lambda p: torch.save(obj, p))
            # Every saved cursor ends exactly on an episode boundary.
            last = spans[cursor-1][1] if cursor else 0
            visited = COUNT if epoch else last
            single = rows["views"][:visited].sum(1) == 1
            meta = dict(revision=REVISION, model=kind, seed=SEED, step=step,
                        completed_epochs=epoch, current_epoch_episodes=last,
                        consumed_frames=int(epoch*N+rows["starts"][last]),
                        unique_episodes=visited, unique_frames=int(rows["starts"][visited]),
                        paired_episodes=int(pairs[:visited].sum()), paired_frames=int(npaired[visited]),
                        single_view_episodes=int(single.sum()),
                        single_view_frames=int(rows["sizes"][:visited][single].sum()),
                        joint_only_episodes=int((~rows["views"][:visited].any(1)).sum()),
                        joint_only_frames=int(rows["sizes"][:visited][~rows["views"][:visited].any(1)].sum()),
                        epoch_loss=curve, worker_peak_mib=peaks, torch=str(torch.__version__),
                        cuda=str(torch.version.cuda), session_seconds=monotonic()-start)
            atomic(folder/"progress.json", lambda p: p.write_text(json.dumps(meta, indent=2)))
            # Per-episode counts are derived only from blocks with exact DDP visit checks.
            completed = epoch+(np.arange(COUNT)<last)
            frames = completed*rows["sizes"]
            coverage = np.column_stack([rows["ep"], completed, frames, frames*pairs,
                                        frames[:, None]*rows["views"]])
            atomic(folder/"coverage.csv", lambda p: np.savetxt(p, coverage, fmt="%d", delimiter=",",
                    header="episode,passes,frames,both_views,overhead,wrist", comments=""))
        dist.barrier()

    saved_step = step
    if epoch >= epochs:
        notify("이미 저장된 전체 학습 완료", COUNT, loss=curve[-1]["loss"])
        if rank == 0:
            print("All requested epochs already complete. No updates.", flush=True)
    while epoch < epochs:
        notify("영상 파일 확인 및 AV1 디코딩", spans[cursor][0])
        with ThreadPoolExecutor(max_workers=1) as worker:
            if rank == 0:
                next_block = worker.submit(streams.block, cursor)
            while cursor < len(spans):
                i, j = spans[cursor]
                # The decoder runs on rank zero only. Both ranks must use its mask
                # before building targets or counting paired frames.
                report = [next_block.result() if rank == 0 else None]
                dist.broadcast_object_list(report, src=0)
                if epoch:
                    previous = [e for e in decoded_issues if i <= e["index"] < j]
                    if report[0] != previous:
                        raise ValueError(f"Decoded camera alignment changed at block {cursor}")
                elif report[0]:
                    decoded_issues.extend(report[0])
                    apply_issues(rows, report[0])
                    pairs = rows["views"].all(1)
                    npaired = np.r_[0, (pairs*rows["sizes"]).cumsum()]
                    save_alignment()
                data = tensors(rows, i, j)
                n = len(data[0])
                rgb = np.load(tmp/f"batch{cursor%2}.npy", mmap_mode="r")
                assert len(rgb) == n
                if rank == 0 and cursor+1 < len(spans):
                    next_block = worker.submit(streams.block, cursor+1)
                order = np.random.default_rng([SEED, epoch, cursor]).permutation(n)
                # Balanced last two batches avoid duplicating odd tails or empty ranks.
                batches = np.array_split(order, (n+BATCH-1)//BATCH)
                visits = torch.zeros(n, dtype=torch.int32, device=device)
                total = torch.zeros((), dtype=torch.float64, device=device)
                processed = paired = 0
                for b, batch in enumerate(batches):
                    idx = batch[rank::2]
                    assert len(idx)
                    x, y, valid, tasks, mask = [torch.from_numpy(z[idx]).to(device) for z in data]
                    x = (x-s["mean"])/s["sd"]
                    y = (y / s["action_sd"]).masked_fill(~valid[:, :, None], 0)
                    images = torch.from_numpy(rgb[idx]).to(device).permute(0, 1, 4, 2, 3).float()/255
                    images = (images-s["rgb_mean"])/s["rgb_sd"]
                    for retry in range(8):
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.float16):
                            losses = ddp(x, images, tasks.long(), mask, y, valid, s["diff_mean"], s["diff_sd"])
                            loss = losses.sum()*(2/len(batch))
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                        scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= scale:
                            break
                    else:
                        raise FloatingPointError("Repeated overflow, block not committed")
                    visits[torch.as_tensor(idx, device=device)] += 1
                    total += losses.detach().double().sum()
                    processed += len(batch)
                    paired += int(data[4][batch].all(1).sum())
                    step += 1
                    if b%8 == 0 or b+1 == len(batches):
                        value = total.clone()
                        dist.all_reduce(value)
                        notify(f"블록 {cursor+1}/{len(spans)} · Step {b+1}/{len(batches)}",
                               i, processed, paired, value.item()/processed)
                del rgb
                dist.all_reduce(visits)
                assert torch.all(visits == 1) and torch.isfinite(value) and processed == n
                assert paired == npaired[j]-npaired[i]
                sum_loss += value.item()
                cursor += 1
                peaks = [None, None]
                dist.all_gather_object(peaks, round(torch.cuda.max_memory_allocated(device)/2**20))
                epoch_end = cursor == len(spans)
                if epoch_end:
                    assert j == COUNT and rows["starts"][j] == N
                    curve.append(dict(epoch=epoch+1, loss=sum_loss/N, step=step, frames=N))
                    notify("에폭 저장", j, loss=sum_loss/N)
                    epoch, cursor, sum_loss = epoch+1, 0, 0.
                save()
                saved_step = step
                stop = torch.tensor(int(rank == 0 and monotonic()-start >= hours*3600), device=device)
                dist.broadcast(stop, src=0)
                if stop.item() and epoch < epochs:
                    if rank == 0:
                        print(f"Session limit · Save Output and attach {latest.name} for resume", flush=True)
                    return
                if epoch_end:
                    break
                notify("체크포인트 저장 완료 · 다음 영상 준비", j, loss=value.item()/n)
    if rank == 0:
        restored = checkpoint(latest, spec)
        assert restored["step"] == step and restored["epoch"] == epoch
        check = RealPolicy(kind, len(rows["vocab"]))
        check.load_state_dict(restored["model"], strict=True)
        assert all(torch.equal(v.cpu(), check.state_dict()[k]) for k,v in net.state_dict().items())
        task = next(k for k,v in rows["vocab"].items()
                    if v.strip().rstrip(".").lower() == "place each object in the plastic bin")
        export = dict(state_dict=check.legacy_state(task), stats=stats, task=rows["vocab"][task],
                      task_index=task, kind=kind, fps=30, revision=REVISION, epoch=epoch)
        path = folder/f"real4367_{kind}_bin.pt"
        atomic(path, lambda p: torch.save(export, p))
        notify("전체 학습 및 체크포인트 재로딩 확인", COUNT, loss=curve[-1]["loss"])
        print("Verified", path, digest(path), "episodes", COUNT, "frames", N, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["diffusion","act","bc"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hours", type=float, default=9.5)
    args = parser.parse_args()
    assert args.hours > 0 and args.epochs >= 1
    dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    try:
        run(args.kind, args.epochs, args.hours)
    finally:
        dist.destroy_process_group()
