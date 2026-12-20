"""9r-g. Two independent offline runs. A checkpoint represents complete RGB blocks."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np

from phase09_real_stream import COUNT, N
from phase09_resume_state import position, sha

STEPS = 9793
KINDS = ("bc", "act")
ROOT = Path("/kaggle/working")


def output(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    return ROOT/f"real_{kind}_offline"


def path_for(kind, role="resume"):
    return output(kind)/f"real4367_{kind}_{role}.pt"


def store(path, writer):
    temp = path.with_suffix(path.suffix+".partial")
    writer(temp)
    temp.replace(path)


def save_json(path, data):
    store(path, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n"))


def capture(device):
    import torch
    alg, keys, offset, gauss, value = np.random.get_state()
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device), random.getstate(),
            (alg, keys.tolist(), offset, gauss, value))


def reset_rng(state, device):
    import torch
    cpu, cuda, py, (alg, keys, offset, gauss, value) = state
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda, device)
    random.setstate(py)
    np.random.set_state((alg, np.array(keys, dtype=np.uint32), offset, gauss, value))


def validate_cursor(ck, rows):
    epoch, cursor = ck["epoch"], ck["cursor"]
    if not ((epoch == 0 and 0 < cursor < len(rows["spans"])) or (epoch == 1 and cursor == 0)):
        raise ValueError("Invalid completed block count")
    end = len(rows["spans"]) if epoch else cursor
    step, frames, visited, ranks = position(rows, end)
    if (ck["step"], ck["frames"], ck["episodes"], ck["rank_samples"]) != (step, frames, visited, ranks):
        raise ValueError("Step, cursor or rank coverage mismatch")
    if (len(ck["history"]) != end or ck["history"][-1]["step"] != step or
            not math.isfinite(ck["sum_loss"]) or not math.isclose(
                ck["history"][-1]["mean"], ck["sum_loss"]/frames)):
        raise ValueError("Loss history mismatch")


def restore(kind, inputs, spec, rows, stats):
    """Prefer the highest verified cursor. Never silently reset a damaged run."""
    import torch
    best = source = None
    paths = []
    for role in ("resume", "previous"):
        local = path_for(kind, role)
        paths.extend(sorted(inputs.rglob(local.name)))
        if local.is_file():
            paths.append(local)
    for p in paths:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as exc:
            print(f"손상된 파일 {p} · {exc} · 직전 정상 저장본 확인", flush=True)
            continue
        if ck["spec"] != spec:
            raise ValueError(f"다른 학습 설정의 저장본입니다. {p}")
        validate_cursor(ck, rows)
        if (len(ck["rng"]) != 2 or ck["scheduler"]["last_epoch"] != ck["step"] or
                any(not torch.equal(v, ck["stats"][k]) for k, v in stats.items()) or
                any(not torch.isfinite(v).all() for v in ck["model"].values())):
            raise ValueError(f"Invalid training state {p}")
        if best is None or ck["step"] > best["step"]:
            best, source = ck, p
        elif best["step"] == ck["step"] and sha(p) != sha(source):
            raise ValueError("Conflicting checkpoints at the same step")
    if best is None and (paths or (output(kind)/"progress.json").exists() or
                         path_for(kind, "bin").exists() or list(inputs.rglob(path_for(kind, "bin").name))):
        raise RuntimeError(f"{kind} 복원 실패 · 기존 저장본 확인 필요. 처음부터 실행하지 않습니다.")
    return best, source


def save_checkpoint(kind, ck, current):
    """Only promote a known good checkpoint to the backup slot."""
    import torch
    target = path_for(kind)
    previous = path_for(kind, "previous")
    ck["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if current and current != previous:
        store(previous, lambda tmp: shutil.copyfile(current, tmp))
    store(target, lambda tmp: torch.save(ck, tmp))
    return target


def report(kind, rows, ck, seconds, start_step, peaks):
    """Rebuild companion files even after interruption between two atomic writes."""
    import torch
    folder = output(kind)
    frames, visited = ck["frames"], ck["episodes"]
    used = rows["sizes"]*(np.arange(COUNT) < visited)
    views = rows["views"]
    coverage = np.column_stack((rows["ep"], used > 0, used, used*views.all(1), used[:, None]*views))
    store(folder/"coverage.csv", lambda p: np.savetxt(p, coverage, fmt="%d", delimiter=",",
          header="episode,passes,frames,both_views,overhead,wrist", comments=""))
    save_json(folder/"alignment.json", dict(metadata=rows["issues"], decoded=ck["decoded_issues"]))
    store(folder/"blocks.jsonl", lambda p: p.write_text("".join(
        json.dumps(row, allow_nan=False)+"\n" for row in ck["history"])))
    info = dict(model=kind, step=ck["step"], completed_epochs=ck["epoch"], unique_episodes=visited,
                consumed_frames=frames, unique_frames=frames, mean_loss=ck["sum_loss"]/frames,
                source_step=start_step, session_seconds=seconds, worker_peak_mib=peaks,
                rank_samples=ck["rank_samples"], epoch_loss=ck["curve"], saved_at=ck["saved_at"],
                torch=str(torch.__version__), cuda=str(torch.version.cuda), spec=ck["spec"],
                telemetry=ck["history"][-1]["metrics"])
    for n, key in enumerate(("joint_only", "single_view", "paired")):
        mask = views.sum(1) == n
        info[key+"_episodes"] = int(mask[:visited].sum())
        info[key+"_frames"] = int(used[mask].sum())
    if ck["epoch"] and (frames, visited, info["paired_frames"], info["single_view_frames"],
                        info["joint_only_frames"]) != (N, COUNT, 2460174, 2757, 3012):
        raise ValueError("Final camera coverage changed")
    save_json(folder/"progress.json", info)
