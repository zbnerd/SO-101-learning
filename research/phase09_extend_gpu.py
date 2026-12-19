"""9r-f. Matched A0/A2 DDPM updates on the original 9n Train prefixes, T4 x2."""
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from phase09_adapt import h, initialize, metrics, models, policy, save, source
from phase09_adapt_design import BATCH, UPDATES, schedule
from phase09_adapt_gpu import progress
from phase09_adapt_prefix import subsets

KIND = "diffusion"
OUT = h.OUT / "extend"
JOB = json.loads(Path(__file__).with_name("extend_plan.json").read_text())


def atomic_json(path, doc):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def verify(path, entry, split):
    assert policy.digest(path) == entry["sha256"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["units"] == "rad" and ck["kind"] == KIND
    assert ck["split"] == entry["split"] == split["split_sha256"]
    assert entry["seen"] == split["train_frames"] and entry["points"] == 11053
    assert [r["step"] for r in entry["curve"]] == list(range(100, UPDATES+1, 100))
    assert {w["rank"] for w in entry["workers"]} == {0, 1}
    assert all(w["same"] and w["rows"] == UPDATES*BATCH//2 for w in entry["workers"])
    assert all(ck["training"][key] == entry[key] for key in ("name", "size", "mode", "seed"))
    net = models.make("video", KIND)
    net.load_state_dict(ck["state_dict"], strict=True)
    assert all(torch.isfinite(v).all() for v in [*net.state_dict().values(), *ck["stats"].values()])
    return ck


def previous(split):
    for source_name, specs in JOB["reuse"].items():
        card, = policy.INPUT.rglob(source_name)
        doc = json.loads(card.read_text())
        assert doc["splits"]["17"] == split
        assert (doc["updates"], doc["batch"]) == (UPDATES, BATCH)
        assert doc["sources"][KIND]["sha256"] == JOB["source"]
        for name, digest in specs.items():
            entry, = (r for r in doc["runs"] if r["name"] == name)
            assert entry["sha256"] == digest
            verify(card.with_name(name+".pt"), entry, split)
            yield dict(entry, origin=source_name, order_seed=entry["seed"])


@torch.no_grad()
def validation_loss(net, data, rows):
    # Same validation noise at every checkpoint. Do not advance either training stream.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(190021)
        return torch.cat([models.losses(net, KIND, data, i) for i in rows.split(48)]).mean().item()


def restore(name, split, rank, net, opt):
    path = OUT/(name+".resume")
    if not path.exists():
        return [], 0.
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert (state["name"], state["split"], state["plan"]) == (name, split, JOB)
    net.load_state_dict(state["net"], strict=True)
    opt.load_state_dict(state["optimizer"])
    cpu, gpu = state["rng"][rank]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    return state["curve"], state["elapsed"]


def snapshot(name, split, rank, net, opt, curve, elapsed):
    rng = [None, None]
    dist.all_gather_object(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))
    if rank == 0:
        path = OUT/(name+".resume")
        temp = OUT/(name+".partial")
        torch.save(dict(name=name, split=split, plan=JOB, net=net.state_dict(), optimizer=opt.state_dict(),
                        rng=rng, curve=curve, elapsed=elapsed), temp)
        temp.replace(path)
    dist.barrier()


def train(d, split, job, pretrained, rank):
    name, seed, mode = job["name"], job["seed"], job["mode"]
    device = d["q"].device
    n = len(d["train"])
    torch.cuda.reset_peak_memory_stats()
    net, meta = initialize(KIND, mode, pretrained, seed)
    net.to(device)
    ddp = DDP(net, device_ids=[rank], broadcast_buffers=False)
    torch.manual_seed(seed+rank)
    opt = torch.optim.AdamW(net.parameters(), lr=models.CONFIG["video"][KIND][2], weight_decay=1e-4)
    order = torch.as_tensor(schedule(n, job["order_seed"]), device=device)
    assert torch.unique(order).numel() == n and BATCH % 2 == 0
    curve, elapsed = restore(name, split, rank, net, opt)
    start = curve[-1]["step"] if curve else 0
    tic = perf_counter()-elapsed
    sums = torch.zeros((), device=device, dtype=torch.float64)
    if rank == 0:
        progress(name=name, step=start, n=n, begin=True)
    for step, rows in enumerate(order[start:], start+1):
        ddp.train()
        opt.zero_grad(set_to_none=True)
        loss = models.losses(ddp, KIND, d, rows[rank::2]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        sums += loss.detach()
        if step % 100 == 0:
            dist.all_reduce(sums)
            if rank == 0:
                val = d["val"][::16]
                v = metrics(net, KIND, d, val, d["stats"])
                tr = metrics(net, KIND, d, d["train"][::max(1, n//512)], d["stats"])
                curve.append(dict(step=step, loss=sums.item()/200, validation_loss=validation_loss(net, d, val),
                                  train_deg=tr["rmse_deg"], val_deg=v["rmse_deg"], f1=v["close_f1"],
                                  seconds=perf_counter()-tic))
                progress(name=name, **curve[-1])
            sums.zero_()
            snapshot(name, split, rank, net, opt, curve, perf_counter()-tic)
        elif rank == 0 and step % 20 == 0:
            progress(name=name, step=step, running_loss=sums.item()/(step % 100))
    vec = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    ref = vec.clone()
    dist.broadcast(ref, src=0)
    workers = [None, None]
    dist.all_gather_object(workers, dict(device=torch.cuda.get_device_name(), rank=rank,
                           same=bool(torch.equal(vec, ref)), rows=UPDATES*BATCH//2,
                           peak_mib=torch.cuda.max_memory_allocated()/2**20))
    if rank == 0:
        result = dict(**job, kind=KIND, curve=curve, workers=workers, split=split["split_sha256"],
                      origin="extend", seen=n, **meta, **metrics(net, KIND, d, d["val"], d["stats"]))
        temp = OUT/(name+".writing")
        result["sha256"] = save(net, KIND, split, d["stats"], result, temp)
        ck = verify(temp, result, split)
        assert all(torch.equal(p.cpu(), ck["state_dict"][key]) for key, p in net.state_dict().items())
        temp.replace(OUT/(name+".pt"))
        result["seconds"] = perf_counter()-tic
        atomic_json(OUT/(name+".json"), result)


def main():
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count() == 2 and int(os.environ["WORLD_SIZE"]) == 2
    assert all("T4" in torch.cuda.get_device_name(i) for i in range(2))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    try:
        tic = perf_counter()
        OUT.mkdir(exist_ok=True)
        if rank == 0:
            progress(total=len(JOB["new"]), updates=UPDATES, batch=BATCH)
        pretrained, _, src = source(KIND)
        assert src["sha256"] == JOB["source"]
        doc = dict(plan=JOB, source=src, updates=UPDATES, batch=BATCH, runs=[], splits={},
                   torch=str(torch.__version__), cuda=torch.version.cuda)
        for n, d, split in subsets(torch.device("cuda", rank)):
            if str(n) not in JOB["splits"]:
                continue
            assert split["split_sha256"] == JOB["splits"][str(n)]
            doc["splits"][n] = split
            if n == 17 and rank == 0:
                doc["runs"].extend(previous(split))
                assert len(doc["runs"]) == 4
                progress(reused=4)
            dist.barrier()
            for job in JOB["new"]:
                if n != job["size"]:
                    continue
                name = job["name"]
                card = OUT/(name+".json")
                existing = [card.exists() if rank == 0 else None]
                dist.broadcast_object_list(existing, src=0)
                if not existing[0]:
                    train(d, split, job, pretrained.state_dict(), rank)
                dist.barrier()
                if rank == 0:
                    result = json.loads(card.read_text())
                    assert all(result[key] == value for key, value in job.items())
                    verify(OUT/(name+".pt"), result, split)
                    doc["runs"].append(result)
                    doc["elapsed_s"] = perf_counter()-tic
                    atomic_json(OUT/"extend_progress.json", doc)
                    progress(verified=len(doc["runs"])-4, name=name, resumed=existing[0])
                dist.barrier()
        if rank == 0:
            assert len({r["name"] for r in doc["runs"]}) == len(doc["runs"]) == 18
            assert len(list(OUT.glob("diffusion_*.pt"))) == len(JOB["new"]) == 14
            atomic_json(OUT/"extend_gpu.json", doc)
            print("Verified checkpoints 18 (14 new + 4 reused)", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
