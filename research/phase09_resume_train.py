"""Resume 9r-g Diffusion only. The original trainer stays frozen in the notebook."""
from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from phase09_real_models import RealPolicy
from phase09_real_stream import COUNT, N, apply_issues, read_rows, tensors
from phase09_real_train import atomic, BATCH, INPUT, REVISION, SEED, digest
from phase09_resume_state import indices, NAME, ORIGIN, position, restore, V2

OFFLINE = "--cache-only" in sys.argv
if OFFLINE:
    from phase09_vault_loader import read_rows, restore
    from phase09_vault_metrics import BlockMeter, measure_allreduce

OUT = Path("/kaggle/working")/("real_diffusion_offline" if OFFLINE else "real_diffusion_continue")
TEMP = Path("/kaggle/temp/real4367_resume")
LATEST = OUT/NAME


@contextmanager
def supply(rank, rows, cursor):
    """Both ranks wait on CPU until a complete, immutable block is available."""
    name = [None]
    if rank == 0:
        TEMP.mkdir(exist_ok=True, parents=True)
        name[0] = tempfile.mkdtemp(dir=TEMP)
    dist.broadcast_object_list(name, src=0)
    tmp = Path(name[0])
    proc = None
    if rank == 0:
        meta = {k: rows[k] for k in ("lengths", "sources", "spans", "starts", "sizes", "ep")}
        meta.update(parent=os.getpid(), cursor=cursor)
        (tmp/"feed.json").write_text(json.dumps(meta, default=lambda x: x.tolist()))
        np.save(tmp/"stamp.npy", rows["stamp"])
        worker = "phase09_vault_loader.py" if OFFLINE else "phase09_resume_feed.py"
        proc = subprocess.Popen([sys.executable, "-u", worker, str(tmp)],
                                start_new_session=True)

    def read(number):
        ready = tmp/f"{number}.ready"
        start = monotonic()
        while not ready.exists():
            if (tmp/"error.json").exists():
                raise RuntimeError(json.loads((tmp/"error.json").read_text()))
            if proc is not None and proc.poll() is not None and not ready.exists():
                raise RuntimeError(f"CPU producer stopped before block {number} ({proc.returncode})")
            if monotonic()-start > 600:
                raise TimeoutError(f"CPU producer timed out at block {number}, previous checkpoint kept")
            sleep(.1)
        return json.loads(ready.read_text()), np.load(tmp/f"batch{number%2}.npy", mmap_mode="r")

    try:
        yield tmp, read
    finally:
        if proc is not None:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            shutil.rmtree(tmp, ignore_errors=True)


def staged(data, rgb, batches, rank, device, stream, meter=None):
    """Copy batch k+1 on a transfer stream while batch k is on the compute stream."""
    main = torch.cuda.current_stream(device)

    def load(batch):
        idx = batch[rank::2]
        if not 0 < len(idx) <= 128:
            raise ValueError("Invalid rank split")
        started = monotonic()
        host = [torch.from_numpy(x[idx]).pin_memory() for x in (*data, rgb)]
        host.append(torch.from_numpy(idx).pin_memory())
        with torch.cuda.stream(stream):
            if meter:
                meter.pin_s += monotonic()-started
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
            batch_on_device = [x.to(device, non_blocking=True) for x in host]
            if meter:
                end.record()
                meter.transfers.append((begin,end))
            return batch_on_device

    upcoming = load(batches[0])
    for b, batch in enumerate(batches):
        main.wait_stream(stream)
        current = upcoming
        for tensor in current:
            tensor.record_stream(main)
        if b+1 < len(batches):
            upcoming = load(batches[b+1])
        yield b, batch, current


def snapshot(rows, ck, peaks, spec, runtime, elapsed, saved, metrics):
    epoch, cursor, step = ck["epoch"], ck["cursor"], ck["step"]
    count = len(rows["spans"]) if epoch else cursor
    expected, frames, visited, samples = position(rows, count)
    if step != expected or samples != ck["rank_samples"]:
        raise ValueError("Coverage disagreement at save")
    views = rows["views"]
    pairs, single = views.all(1), views.sum(1) == 1
    used = rows["sizes"]*(np.arange(COUNT) < visited)
    coverage = np.column_stack([rows["ep"], (used > 0).astype(int), used, used*pairs,
                                used[:, None]*views])
    meta = dict(revision=REVISION, model="diffusion", seed=SEED, step=step, completed_epochs=epoch,
                current_epoch_episodes=0 if epoch else visited, unique_episodes=visited,
                consumed_frames=frames, unique_frames=frames, epoch_loss=ck["curve"],
                worker_peak_mib=peaks, torch=str(torch.__version__), cuda=str(torch.version.cuda),
                session_seconds=elapsed, rank_samples=samples, origin=ORIGIN, runtime=runtime,
                mean_loss=ck["curve"][-1]["loss"] if epoch else ck["sum_loss"]/frames,
                source_step=saved, telemetry=metrics)
    for key, mask in (("paired", pairs), ("single_view", single), ("joint_only", ~views.any(1))):
        meta[key+"_episodes"] = int(mask[:visited].sum())
        meta[key+"_frames"] = int(used[mask].sum())
    alignment = dict(metadata=rows["issues"], decoded=ck["decoded_issues"])
    atomic(OUT/"alignment.json", lambda p: p.write_text(json.dumps(alignment, indent=2)))
    atomic(OUT/"progress.json", lambda p: p.write_text(json.dumps(meta, indent=2, allow_nan=False)))
    atomic(OUT/"coverage.csv", lambda p: np.savetxt(p, coverage, fmt="%d", delimiter=",",
           header="episode,passes,frames,both_views,overhead,wrist", comments=""))
    atomic(LATEST, lambda p: torch.save(dict(ck, spec=spec, origin=ORIGIN, runtime=runtime), p))


def train(rank, device, hours):
    start = monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = read_rows()
    spec = dict(kind="diffusion", revision=REVISION, batch=BATCH, seed=SEED, fps=30,
                tasks=rows["vocab"], axes=rows["names"], count=COUNT, frames=N, source=V2)
    ck, source, runtime = restore(INPUT, LATEST, spec, rows)
    epoch, cursor, step = ck["epoch"], ck["cursor"], ck["step"]
    stats, curve, sum_loss = ck["stats"], ck["curve"], ck["sum_loss"]
    decoded = ck["decoded_issues"]
    apply_issues(rows, decoded)
    spans = rows["spans"]
    _, frames, visited, rank_samples = position(rows, len(spans) if epoch else cursor)
    net = RealPolicy("diffusion", len(rows["vocab"])).to(device)
    net.load_state_dict(ck["model"], strict=True)
    ddp = DistributedDataParallel(net, device_ids=[rank], output_device=rank)
    meter = BlockMeter(device) if OFFLINE else None
    if meter:
        ddp.register_comm_hook(meter, measure_allreduce)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    opt.load_state_dict(ck["optimizer"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    scaler.load_state_dict(ck["scaler"])
    lr = opt.param_groups[0]["lr"]
    if (lr != 5e-4 or opt.param_groups[0]["weight_decay"] != 1e-4
            or len(opt.state) != len(list(net.parameters()))
            or any(v["step"].item() != step or not torch.isfinite(v["exp_avg"]).all()
                   or not torch.isfinite(v["exp_avg_sq"]).all() for v in opt.state.values())):
        raise ValueError("Invalid AdamW state")
    s = {k: v.to(device) for k, v in stats.items()}
    stream = torch.cuda.Stream(device=device)
    torch.set_rng_state(ck["rng"][rank][0])
    torch.cuda.set_rng_state(ck["rng"][rank][1], device)
    saved = session_step = step
    session_counts = rank_samples.copy()
    devices = [None, None]
    dist.all_gather_object(devices, (step, cursor, torch.cuda.get_device_name(device)))
    if any(record[:2] != (step, cursor) for record in devices):
        raise ValueError("DDP cursor mismatch")
    if rank == 0:
        print(f"Checkpoint loaded successfully\nResume Step {step}\nNext Step "
              f"{step+1 if not epoch else 'complete'}\nRestored Frames {frames}\n"
              f"Restored Episodes {visited}\nGPU 0 {devices[0][2]}\nGPU 1 {devices[1][2]}\n"
              f"DDP World Size 2\nAdamW lr={lr} scaler={scaler.get_scale()} sum_loss={sum_loss}\n"
              f"Source {source}", flush=True)
    del ck
    metrics = []
    sync_ms = 0.
    temp = None
    paired = int(rows["sizes"][:visited][rows["views"][:visited].all(1)].sum())

    def notify(status, mean, loss=None):
        if rank == 0:
            msg = dict(kind="diffusion", epochs=1, epoch=1, frames=frames, episodes=visited,
                       step=step, steps=9793, saved=saved, status=status, lr=lr, loss=loss,
                       mean=mean, metrics=metrics, nccl_ms=sync_ms, paired=paired, tmp=str(temp) if temp else "",
                       checkpoint=str(source if saved == session_step else LATEST),
                       cache_only=OFFLINE, session_hours=hours)
            print("REAL_PROGRESS "+json.dumps(msg, allow_nan=False), flush=True)

    if epoch == 0:
        notify("재개 위치 확인 · CPU 준비", sum_loss/frames)
        with supply(rank, rows, cursor) as (temp, read):
            while cursor < len(spans):
                i, j = spans[cursor]
                if visited != i or frames != rows["starts"][i]:
                    raise ValueError("Cursor jumped")
                notify(f"블록 {cursor+1}/{len(spans)} · CPU 영상 버퍼 대기", sum_loss/frames)
                if meter:
                    meter.begin()
                wait = monotonic()
                issues, rgb = read(cursor)
                decoded.extend(issues)
                apply_issues(rows, issues)
                data = tensors(rows, i, j)
                n = len(data[0])
                if len(rgb) != n or rgb.shape[1:] != (2, 96, 128, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Bad RGB block")
                batches = indices(n, cursor)
                visits = torch.zeros(n, dtype=torch.int32, device=device)
                total = torch.zeros((), dtype=torch.float64, device=device)
                data_wait = monotonic()-wait
                timing = []
                block_count = 0
                sync_ms = 0.
                local = rank_samples[rank]
                notify(f"블록 {cursor+1} · GPU 전송 및 DDP 학습", sum_loss/frames)
                for b, batch, inputs in staged(data, rgb, batches, rank, device, stream, meter):
                    x, y, valid, tasks, mask, images, idx = inputs
                    x = (x-s["mean"])/s["sd"]
                    y = (y/s["action_sd"]).masked_fill(~valid[:, :, None], 0)
                    images = images.permute(0, 1, 4, 2, 3).float()/255
                    images = (images-s["rgb_mean"])/s["rgb_sd"]
                    for retry in range(8):
                        opt.zero_grad(set_to_none=True)
                        t0, t1, t2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                        t0.record()
                        with torch.autocast("cuda", dtype=torch.float16):
                            losses = ddp(x, images, tasks.long(), mask, y, valid,
                                         s["diff_mean"], s["diff_sd"])
                            loss = losses.sum()*(2/len(batch))
                        t1.record()
                        scaler.scale(loss).backward()
                        t2.record()
                        scaler.unscale_(opt)
                        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                        if not torch.isfinite(loss).item():
                            raise FloatingPointError("Nonfinite training loss")
                        scale = scaler.get_scale()
                        if torch.isnan(norm).item():
                            raise FloatingPointError("NaN gradient")
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() >= scale:
                            if not torch.isfinite(norm).item():
                                raise FloatingPointError("Nonfinite gradient")
                            break
                        print(f"GPU {rank} AMP overflow at {step+1}, retry {retry+1}", flush=True)
                    else:
                        raise FloatingPointError("Repeated overflow, last checkpoint kept")
                    timing.append((t0, t1, t2))
                    visits[idx] += 1
                    total += losses.detach().double().sum()
                    local += len(idx)
                    frames += len(batch)
                    block_count += len(batch)
                    paired += int(data[4][batch].all(1).sum())
                    step += 1
                    if b % 8 == 0 or b+1 == len(batches):
                        # A real reporting collective. Backward includes overlapped DDP reductions.
                        forward = sum(a.elapsed_time(m) for a, m, z in timing)/len(timing)
                        backward = sum(m.elapsed_time(z) for a, m, z in timing)/len(timing)
                        packet = torch.zeros((2, 6), dtype=torch.float64, device=device)
                        packet[rank, 0] = total
                        packet[rank, 1:] = torch.tensor([local, forward, backward, data_wait,
                            torch.cuda.max_memory_allocated(device)/2**20], device=device)
                        tick = monotonic()
                        dist.all_reduce(packet)
                        report = packet.cpu().tolist()
                        sync_ms = (monotonic()-tick)*1000
                        rank_samples = [int(row[1]) for row in report]
                        value = sum(row[0] for row in report)
                        metrics = [dict(samples=int(row[1]), new=int(row[1])-session_counts[r],
                                        forward_ms=row[2], backward_ms=row[3], data_wait_s=row[4])
                                   for r, row in enumerate(report)]
                        if not np.isfinite(value) or sum(rank_samples) != frames:
                            raise ValueError("Nonfinite loss or inconsistent rank counters")
                        if b+1 == len(batches):
                            visited = j
                        notify(f"블록 {cursor+1}/{len(spans)} · DDP 학습",
                               (sum_loss+value)/frames, value/block_count)
                del rgb
                dist.all_reduce(visits)
                if not torch.all(visits == 1).item() or block_count != n or frames != rows["starts"][j]:
                    raise ValueError("Skipped or repeated training example")
                if paired != int(rows["sizes"][:j][rows["views"][:j].all(1)].sum()):
                    raise ValueError("Incorrect aligned coverage")
                if meter:
                    with (OUT/f"rank{rank}.jsonl").open("a") as fp:
                        record = dict(step=step, cursor=cursor, samples=local, input_wait_s=data_wait,
                                      forward_ms=forward, backward_ms=backward, **meter.report(temp, cursor))
                        fp.write(json.dumps(record, allow_nan=False)+"\n")
                if rank == 0:
                    (temp/f"{cursor}.done").touch()
                cursor += 1
                sum_loss += value
                mean = sum_loss/frames
                notify("학습 상태와 양쪽 난수 저장 중", mean, value/n)
                states = [None, None]
                dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state(device)))
                if cursor == len(spans):
                    epoch = 1
                    curve.append(dict(epoch=1, loss=mean, step=step, frames=N))
                if rank == 0:
                    obj = dict(model=net.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                               rng=states, epoch=epoch, cursor=0 if epoch else cursor, step=step,
                               curve=curve, sum_loss=0. if epoch else sum_loss, stats=stats,
                               decoded_issues=decoded, rank_samples=rank_samples)
                    snapshot(rows, obj, [r[5] for r in report], spec, runtime, monotonic()-start,
                             session_step, metrics)
                    with (OUT/"blocks.jsonl").open("a") as fp:
                        fp.write(json.dumps(dict(step=step, frames=frames, loss=value/n, mean=mean,
                                                metrics=metrics, nccl_ms=sync_ms))+"\n")
                stop = torch.tensor(int(rank == 0 and monotonic()-start >= hours*3600), device=device)
                dist.broadcast(stop, src=0)
                saved = step
                notify("체크포인트 저장 완료", mean, value/n)
                if stop.item() and not epoch:
                    print("Session limit · Quick Save + Save Output", flush=True)
                    return
    if rank == 0:
        final = LATEST if saved != session_step else source
        restored = torch.load(final, map_location="cpu", weights_only=True)
        if restored["step"] != 9793 or restored["epoch"] != 1 or frames != N:
            raise ValueError("Incomplete final checkpoint")
        check = RealPolicy("diffusion", len(rows["vocab"]))
        check.load_state_dict(restored["model"], strict=True)
        if any(not torch.equal(v.cpu(), check.state_dict()[k]) for k, v in net.state_dict().items()):
            raise ValueError("Reload mismatch")
        task = next(k for k,v in rows["vocab"].items()
                    if v.strip().rstrip(".").lower() == "place each object in the plastic bin")
        export = dict(state_dict=check.legacy_state(task), stats=stats, task=rows["vocab"][task],
                      task_index=task, kind="diffusion", fps=30, revision=REVISION, epoch=1)
        path = OUT/"real4367_diffusion_bin.pt"
        atomic(path, lambda p: torch.save(export, p))
        notify("전체 완료 · 모델 재로딩 확인", curve[-1]["loss"], curve[-1]["loss"])
        print("Verified", path, digest(path), "episodes", COUNT, "frames", N, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("once", category=FutureWarning, module=r"torch\..*")
    warnings.filterwarnings("once", category=DeprecationWarning, module=r"torch\..*")
    warnings.filterwarnings("once", message=r"barrier\(\): using the device under current context.*",
                            category=UserWarning, module=r"torch\.distributed\.c10d_logger")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if (int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2 or
            "T4" not in torch.cuda.get_device_name(device)):
        raise RuntimeError("T4 x 2 required")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        train(rank, device, float(sys.argv[1]))
    finally:
        dist.destroy_process_group()
