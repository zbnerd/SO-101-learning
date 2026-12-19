"""Kaggle Draft display. Reuse the v2 stdout reader and GPU sampler."""
import json
from pathlib import Path
import subprocess
from time import monotonic

from tqdm import tqdm
from phase09_real_progress import _gpu_status, _training_lines


def activity(tmp, now):
    if not tmp:
        return []
    lines = []
    root = Path(tmp)
    if (root/"cache.json").is_file():
        try:
            state = json.loads((root/"cache.json").read_text())
            return [f"오프라인 캐시 · 블록 {state['block']+1} · {state['task']}"]
        except FileNotFoundError:
            return []
    for path in sorted(root.glob("[01]-*.json")):
        try:
            entry = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        elapsed = now-entry["at"]
        done, total = entry["done"], entry["total"]
        unit = "B" if entry["stage"] == "fetch" else "frame"
        prefix = f"{entry['view']} {Path(entry['rel']).stem} {entry['action']}"
        if entry["attempt"] > 1:
            prefix += f" (시도 {entry['attempt']}/" + ("3)" if unit == "B" else "2)")
        if done != total:
            prefix += " "+tqdm.format_meter(done, total, 0, unit=unit, unit_scale=True,
                                             bar_format="{percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt}")
            prefix += f" {elapsed:.0f}초 전 갱신"
        lines.append(prefix)
    return lines


def panel_lines(e, now, elapsed, since, baseline, stale):
    frames, total = e["frames"], 2465943
    rate = (frames-baseline)/max(.001, now-since)
    eta = tqdm.format_interval((total-frames)/rate) if rate else "계산 중"
    if frames == total:
        eta = "00:00"
    loss = "이번 블록 첫 업데이트 대기" if e["loss"] is None else f"{e['loss']:.6f}"
    steps = e.get("steps", 9793)
    lines = [
        f"Diffusion  Epoch 1/1   Step {e['step']:,}/{steps:,}   경과 {tqdm.format_interval(elapsed)}   "
        f"세션 잔여 {tqdm.format_interval(max(0, e['session_hours']*3600-elapsed))}",
        "Step    "+tqdm.format_meter(e["step"], steps, elapsed,
                                      bar_format="{percentage:5.1f}% |{bar:30}| {n_fmt}/{total_fmt}"),
        "프레임  "+tqdm.format_meter(frames, total, elapsed,
                                      bar_format="{percentage:5.1f}% |{bar:30}| {n_fmt}/{total_fmt}"),
        f"{frames:,} 프레임   {e['episodes']:,}/4,367 에피소드   두 영상 {e['paired']:,}   "
        f"세션 +{frames-baseline:,}   {rate:.1f} frame/s   ETA {eta}",
        f"블록 Loss {loss}   누적 평균 {e['mean']:.6f}   LR {e['lr']:.6g}",
        f"저장 Step {e['saved']:,}   {e['checkpoint']}",
        e["status"] + (f" · 다음 단계 대기 {stale:.0f}초" if stale >= 12 else ""),
    ]
    for r, m in enumerate(e["metrics"]):
        lines.append(f"GPU {r}   이번 세션 {m['new']:,} samples   누적 {m['samples']:,}   "
                     f"Fwd {m['forward_ms']:.1f} ms   Bwd {m['backward_ms']:.1f} ms   "
                     f"블록 입력 대기 {m['data_wait_s']:.1f} s")
    if e["metrics"]:
        lines.append(f"NCCL 집계 및 결과 대기 {e['nccl_ms']:.2f} ms · 역전파 시간에 DDP 통신 포함")
    return lines+activity(e["tmp"], now)


def show_resume(command, work):
    from IPython.display import display
    panel = display({"text/plain": "T4 × 2 · 체크포인트와 재개 위치 확인 중"}, raw=True, display_id=True)
    start = last = monotonic()
    draw_at = gpu_at = 0.
    e = None
    gpu = ""

    def draw(final=False):
        nonlocal draw_at, gpu_at, gpu, panel
        now = monotonic()
        if not final and now < draw_at:
            return
        draw_at = now+(2 if panel else 30)
        if now >= gpu_at:
            gpu, gpu_at = _gpu_status(), now+10
            if "--cache-only" in command:
                path = Path("/kaggle/working/real_diffusion_offline")
                path.mkdir(exist_ok=True)
                with (path/"gpu.jsonl").open("a") as log:
                    log.write(json.dumps(dict(elapsed=now-start, step=e["step"] if e else None,
                                              usage=gpu))+"\n")
        lines = (panel_lines(e, now, now-start, since, baseline, now-last)
                 if e else [f"입력 검증 및 두 GPU 복원 중 · {now-start:.0f}초"])
        lines.append(gpu)
        if panel is not None:
            try:
                panel.update({"text/plain": "\n".join(lines)}, raw=True)
                return
            except Exception:
                panel = None
        print(*lines, sep="\n", flush=True)

    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE) as proc:
        try:
            for line in _training_lines(proc.stdout):
                if line is not None and line.startswith("REAL_PROGRESS "):
                    data = json.loads(line.removeprefix("REAL_PROGRESS "))
                    if e is None:
                        since, baseline = monotonic(), data["frames"]
                    if not e or data["step"] != e["step"]:
                        last = monotonic()
                    e = data
                elif line is not None:
                    print(line, flush=True)
                draw()
            draw(final=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
            if not e:
                raise RuntimeError("No checkpoint restored")
        finally:
            if proc.poll() is None:
                proc.terminate()
