"""One live Kaggle display for both torchrun ranks. No widgets required."""
import json
import os
from pathlib import Path
import selectors
import subprocess
from time import monotonic

from tqdm import tqdm


def _gpu_status():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=3)
        rows = []
        for line in out.splitlines():
            device, usage, used, total = [s.strip() for s in line.split(",")]
            rows.append(f"GPU {device}  {usage}%   VRAM {used}/{total} MiB")
        if rows:
            return "      ".join(rows)
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    return "GPU 사용률과 VRAM을 조회할 수 없음"


def _training_lines(stream):
    """Deliver heartbeats even while input video shards are being decoded."""
    with selectors.DefaultSelector() as wait:
        wait.register(stream, selectors.EVENT_READ)
        pending = b""
        while True:
            if not wait.select(timeout=5):
                yield None
                continue
            data = os.read(stream.fileno(), 65536)
            if not data:
                if pending:
                    yield pending.decode(errors="replace")
                return
            *lines, pending = (pending + data).split(b"\n")
            for line in lines:
                yield line.decode(errors="replace")


def show_training(command, work):
    per_epoch = 2_465_943
    started = last_event = monotonic()
    first = latest = None
    active = {}
    last_draw = last_gpu = last_print = float("-inf")
    try:
        from IPython.display import display
        panel = display({"text/plain": "T4 × 2 준비 중"}, raw=True, display_id=True)
    except Exception:
        panel = None

    def draw(final=False):
        nonlocal panel, last_draw, last_gpu, last_print, gpu
        now = monotonic()
        if not final and now - last_draw < 2:
            return
        last_draw = now
        if now - last_gpu >= 10:
            gpu, last_gpu = _gpu_status(), now
        lines = [f"이번 세션 경과 {tqdm.format_interval(now - started)}"]
        if latest is None:
            lines.append("작업자 및 데이터 준비 중 · 첫 학습 기록 대기")
        else:
            e = latest
            remaining = max(0, e["session_hours"]*3600 - (now-started))
            lines[0] += f"   설정한 세션 종료까지 약 {tqdm.format_interval(remaining)}"
            frames = e["frames"]
            count = (e["epoch"] - 1) * per_epoch + frames
            total = e["epochs"] * per_epoch
            # Restored frames count toward completion but never throughput.
            baseline, since = first
            elapsed = max(now - since, 1e-6)
            rate = (count - baseline) / elapsed
            eta = tqdm.format_interval((total - count) / rate) if rate > 0 else "계산 중"
            loss = "대기" if e["loss"] is None else f"{e['loss']:.6f}"
            lines.extend([
                f"{e['kind']}   Epoch {e['epoch']}/{e['epochs']}   "
                f"Step {e['step']:,}/{e['steps']:,}   Loss {loss}",
                "전체  " + tqdm.format_meter(count, total, elapsed, initial=baseline,
                                            rate=rate or None, ncols=86, unit="frame"),
                "에폭  " + tqdm.format_meter(frames, per_epoch, elapsed, ncols=86,
                                            bar_format="{percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}"),
                f"현재 Epoch   {frames:,}/{per_epoch:,} 프레임   "
                f"{e['episodes']:,}/4,367 에피소드 완료   양쪽 영상 {e['paired']:,} 프레임",
                f"전체 학습 ETA {'00:00' if count == total else eta}   "
                f"마지막 저장 Step {e['saved']:,}   {e['status']}",
            ])
            temp = Path("/kaggle/temp")/("real_"+e["kind"])
            for v, name in enumerate(("상단", "손목")):
                path = temp/f"{v}.decode"
                try:
                    rel, size, length, incoming = json.loads(path.read_text())
                    raw = temp/f"{v}.rgb"
                    if incoming and not raw.exists():
                        part = temp/(rel+".part")
                        done = size if (temp/rel).is_file() else part.stat().st_size
                        stage, unit = "다운로드", "B"
                    elif raw.exists():
                        done, size = raw.stat().st_size // (96*128*3), length
                        stage, unit = "디코딩", "frame"
                    else:
                        lines.append(f"{name} {Path(rel).name} SHA-256 확인 중")
                        continue
                    if active.get(v, ())[:2] != (rel, stage):
                        active[v] = (rel, stage, now)
                    meter = tqdm.format_meter(min(done, size), size, now-active[v][2],
                                              unit=unit, unit_scale=True, ncols=72)
                    lines.append(f"{name} {Path(rel).stem} {stage}  {meter}")
                except (FileNotFoundError, json.JSONDecodeError):
                    active.pop(v, None)
            if now - last_event >= 15 and not final:
                lines.append(f"다음 기록 대기 {int(now - last_event)}초 · 마지막 보고값 유지")
        lines.append(gpu)
        if panel is not None:
            try:
                panel.update({"text/plain": "\n".join(lines)}, raw=True)
            except Exception:
                panel = None
        if panel is None and (final or now - last_print >= 30):
            print(*lines, sep="\n", flush=True)
            last_print = now

    gpu = ""
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE) as proc:
        try:
            draw()
            for line in _training_lines(proc.stdout):
                if line is not None:
                    if line.startswith("REAL_PROGRESS "):
                        latest = json.loads(line.removeprefix("REAL_PROGRESS "))
                        last_event = monotonic()
                        if first is None:
                            first = ((latest["epoch"] - 1) * per_epoch + latest["frames"], last_event)
                    else:
                        print(line, flush=True)
                draw()
            draw(final=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
            if latest is None:
                raise RuntimeError("학습 기록이 없습니다. 작업자 출력을 확인하세요.")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
