"""Summarize only recorded throughput and write offline cache metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def session(root):
    info = json.loads((root/"progress.json").read_text())
    step = info["source_step"]
    records = read(root/"blocks.jsonl")
    # A previous Draft can have appended other sessions. Keep the current suffix only.
    records = [r for r in records if step < r["step"] <= info["step"]]
    if not records or records[-1]["frames"] != info["consumed_frames"]:
        raise ValueError("Missing last completed block")
    if any(b["step"] <= a["step"] for a,b in zip(records,records[1:])):
        raise ValueError("Overlapping sessions")
    n = sum(m["new"] for m in records[-1]["metrics"])
    elapsed = info["session_seconds"]
    stats = dict(source_step=step, step=info["step"], samples=n, completed_blocks=len(records),
                 seconds_to_saved_block=elapsed, frames_s_to_saved_block=n/elapsed,
                 last_block_loss=records[-1]["loss"], mean_loss=info["mean_loss"],
                 last_report_collective_ms_mean=mean(b["nccl_ms"] for b in records))
    stats["ranks"] = []
    for rank in range(2):
        rows = [b["metrics"][rank] for b in records]
        wait = sum(r["data_wait_s"] for r in rows)
        m = dict(samples=rows[-1]["new"], block_input_wait_s=wait, wait_fraction=wait/elapsed,
                 block_mean_forward_ms=mean(r["forward_ms"] for r in rows),
                 block_mean_backward_ms=mean(r["backward_ms"] for r in rows))
        path = root/f"rank{rank}.jsonl"
        if path.is_file():
            metrics = [r for r in read(path) if step < r["step"] <= info["step"]]
            if [r["step"] for r in metrics] != [r["step"] for r in records]:
                raise ValueError("Missing telemetry")
            for k in ("voluntary","involuntary","pin_and_gather_s","h2d_ms","ddp_bucket_ms",
                      "h2d_pending","ddp_bucket_pending"):
                m[k] = sum(r[k] for r in metrics)
            io = [r["host_iowait_pct"] for r in metrics if r["host_iowait_pct"] is not None]
            m["host_iowait_pct_block_mean"] = mean(io) if io else None
            m["worker_read_hash_s"] = sum(r["input_worker"]["read_hash_s"] for r in metrics)
            m["worker_unpack_verify_s"] = sum(r["input_worker"]["uncompress_verify_s"] for r in metrics)
        stats["ranks"].append(m)
    if (root/"gpu.jsonl").exists():
        samples = read(root/"gpu.jsonl")
        for rank in range(2):
            values = [int(x) for s in samples if s.get("step") and step < s["step"] <= info["step"]
                      for x in re.findall(rf"GPU {rank}\s+(\d+)%", s["usage"])]
            stats["ranks"][rank].update(gpu_observations=len(values),
                                         gpu_usage_pct=mean(values) if values else None)
    return stats


def assemble(parts, anchor):
    entries, indices, blocks = {}, {}, {}
    for path in sorted(parts.rglob("rgb-part-*.json")):
        meta = json.loads(path.read_text())
        if not meta["complete"] or meta["format"] != "dual-rgb-u8-zstd-v1":
            raise ValueError(path)
        if set(entries) & set(meta["files"]):
            raise ValueError("Duplicate compressed data")
        entries.update(meta["files"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[path.name] = [path.stat().st_size, digest]
        indices[path.name] = digest
        for row in meta["blocks"]:
            k = row["index"]
            if k in blocks or (k < 97 and row["issues"]):
                raise ValueError(k)
            blocks[k] = row
    if set(blocks) != set(range(289)) or sum(b["frames"] for b in blocks.values()) != 2465943:
        raise ValueError("Incomplete frames")
    if any(blocks[i]["episodes"][1] != blocks[i+1]["episodes"][0] for i in range(288)):
        raise ValueError("Episode boundary skipped")
    if blocks[0]["episodes"][0] or blocks[288]["episodes"][1] != 4367:
        raise ValueError("Missing episodes")
    indices["timeline.npz"] = entries["timeline.npz"][1]
    size = sum(v[0] for v in entries.values())
    if size+59608057019+740632787 > 199_000_000_000:
        raise ValueError("Recheck remaining storage budget")
    contract = dict(frames=2465943, index=indices, checkpoint=json.loads(anchor.read_text())["sha256"],
                    entries=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest())
    return dict(files=entries, bytes=size, contract=contract)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--checkpoint-audit",type=Path)
    args = parser.parse_args()
    result = (assemble(args.folder,args.checkpoint_audit) if args.checkpoint_audit
              else session(args.folder))
    print(json.dumps(result,indent=2))
