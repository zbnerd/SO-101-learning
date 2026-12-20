"""Notebook display for one sequential BC and ACT run."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from time import monotonic

from tqdm import tqdm

from phase09_real_progress import _gpu_status, _training_lines
from phase09_resume_progress import activity

KST = timezone(timedelta(hours=9))


def bar(n, total):
    return tqdm.format_meter(n, total, 0, bar_format="{percentage:5.1f}% |{bar:26}| {n_fmt}/{total_fmt}")


def lines(e, rate, elapsed, stale):
    n = 2465943
    done = e["frames"]
    both = done + (n if e["kind"]=="act" else 0)
    loss = "대기" if e["loss"] is None else f"{e['loss']:.6f}"
    saved = "첫 저장 대기"
    if e["saved_at"]:
        saved = datetime.fromisoformat(e["saved_at"]).astimezone(KST).strftime("%H:%M:%S KST")
    eta = "처리량 측정 중"
    if both == 2*n:
        eta = "00:00"
    elif rate:
        seconds = (2*n-both)/rate
        end = (datetime.now(KST)+timedelta(seconds=seconds)).strftime("%H:%M:%S")
        eta = (f"모델 ETA {tqdm.format_interval((n-done)/rate)} · 전체 예상 {tqdm.format_interval(seconds)}"
               f" · {end} KST (현재 모델 속도 기준)")
    name = e["kind"].upper()
    result = [
        f"{name}   Epoch 1/1 · Step {e['step']:,}/{e['steps']:,}   경과 {tqdm.format_interval(elapsed)}"
        f"   설정한 세션 잔여 {tqdm.format_interval(max(0,e['session_hours']*3600-elapsed))}",
        "전체   "+bar(both, 2*n), "에폭   "+bar(done,n),
        f"{done:,} 프레임 · 두 영상 {e['paired']:,} · 시연 {e['episodes']:,}/4,367 · {rate:.1f} frame/s",
        eta, f"{e['objective']} · 블록 {loss} · 누적 평균 {e['mean']:.6f} · LR {e['lr']:.6g}",
        f"저장 Step {e['saved']:,} · {saved} · {e['checkpoint']}",
        e["status"]+(f" · Step 대기 {stale:.0f}초" if stale>=12 else "")]
    if e.get("axes"):
        result.append("관절별 손실 (끝축 그리퍼)   "+"   ".join(f"{a:.5f}" for a in e["axes"]))
    for r,m in enumerate(e["metrics"]):
        result.append(f"GPU {r} · 이번 세션 {m['new']:,} · 모델 누적 {m['samples']:,} samples · "
                      f"Fwd {m['forward_ms']:.1f} ms · Bwd {m['backward_ms']:.1f} ms · 블록 입력 대기 {m['data_wait_s']:.1f} s")
    if e["metrics"]:
        result.append(f"NCCL 집계 및 결과 대기 {e['nccl_ms']:.2f} ms · 역전파에 DDP 통신 포함")
    return result+activity(e["tmp"],monotonic())


def show(command, work):
    from IPython.display import display
    panel = display({"text/plain":"BC → ACT · T4 두 장 준비 중"},raw=True,display_id=True)
    start = last = monotonic()
    gpu_at = draw_at = 0.
    e, gpu, blocks = None, "", 0
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE) as proc:
        try:
            for line in _training_lines(proc.stdout):
                now = monotonic()
                force = False
                if line and line.startswith("REAL_PROGRESS "):
                    new = json.loads(line.removeprefix("REAL_PROGRESS "))
                    if not e or e["kind"] != new["kind"]:
                        base, since, last, gpu_at = new["frames"], now, now, 0
                        force = True
                    if not e or new["step"] != e["step"]:
                        last = now
                    e = new
                    force |= "Verified" in e["status"]
                elif line and line.startswith("CACHE_INDEX "):
                    blocks = int(line.split()[-1])
                    force = True
                elif line is not None:
                    print(line,flush=True)
                if now < draw_at and not force:
                    continue
                draw_at = now+(2 if panel else 30)
                if now >= gpu_at:
                    gpu, gpu_at = _gpu_status(), now+10
                    if e:
                        path = Path(e["checkpoint"]).with_name("gpu.jsonl")
                        with path.open("a") as fp:
                            fp.write(json.dumps(dict(elapsed=now-start,step=e["step"],usage=gpu))+"\n")
                text = (lines(e,(e["frames"]-base)/max(.01,now-since),now-start,now-last)
                        if e else ["기존 입력 연결 · "+bar(blocks,289),"정규화 통계와 DDP 준비 중"])
                text.append(gpu)
                if panel:
                    try:
                        panel.update({"text/plain":"\n".join(text)},raw=True)
                        continue
                    except Exception:
                        panel = None
                print(*text,sep="\n",flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,command)
            if not e:
                raise RuntimeError("No training record")
            return e
        finally:
            if proc.poll() is None:
                proc.terminate()
