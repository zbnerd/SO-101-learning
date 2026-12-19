"""Rank-zero events in a single Kaggle notebook panel. No widget requirement."""
import json
import subprocess
from time import monotonic
from tqdm import tqdm


def gpu_status():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=3)
        return "    ".join(f"GPU {i}  {u}%  VRAM {m}/{cap} MiB" for i, u, m, cap in
                           (s.split(", ") for s in out.splitlines()))
    except (ValueError, OSError, subprocess.SubprocessError):
        return "GPU 실시간 계측 불가. 저장 파일에서 작업자별 메모리를 확인하세요."


def show_training(command, work):
    from IPython.display import display

    started = monotonic()
    panel = display({"text/plain": "T4 × 2 준비 중"}, raw=True, display_id=True)
    done = reused = 0
    lines = []
    gpu = ""
    last = float("-inf")
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if not line.startswith("SO101_PROGRESS "):
                print(line, end="", flush=True)
                continue
            e = json.loads(line.split(" ", 1)[1])
            now = monotonic()
            if "total" in e:
                total, updates, batch = e["total"], e["updates"], e["batch"]
                lines = ["Train·Validation, 사전학습 가중치와 기존 4개 체크포인트 검증 중"]
            elif "reused" in e:
                reused = e["reused"]
                lines = ["기존 4개 검증 완료"]
            elif "verified" in e:
                done = e["verified"]
                lines = [e["name"]+"  저장본 재로딩 검증 완료"]
            else:
                step = e["step"]
                if e.get("begin"):
                    t0, start_step, n, loss, val = now, step, e["n"], "준비 중", "100 step마다 측정"
                if "running_loss" in e:
                    loss = f"{e['running_loss']:.6f} (GPU 0)"
                if "loss" in e:
                    loss = f"{e['loss']:.6f} (두 GPU)"
                    val = (f"{e['validation_loss']:.6f} @ {step}   "
                           f"RMSE {e['val_deg']:.4f}°   F1 {e['f1']:.3f}")
                rate = (step-start_step)/max(now-t0, 1e-6)
                lines = [f"{e['name']}    시연 {e['name'].split('_')[2]}개    "
                         f"Epoch {step*batch/n:.2f} / {updates*batch/n:.2f}",
                         "Step  "+tqdm.format_meter(step, updates, now-t0, rate=rate or None, ncols=85,
                                                    unit="step"),
                         f"Train Loss {loss}   Validation Loss {val}"]
            if now-last > 5:
                gpu, last = gpu_status(), now
            message = [f"체크포인트 {done+reused}/18  ·  기존 {reused}개 재사용",
                       "신규  "+tqdm.format_meter(done, total, now-started, ncols=85, unit="model"),
                       *lines, gpu]
            if panel is not None:
                panel.update({"text/plain": "\n".join(message)}, raw=True)
            elif "verified" in e or "loss" in e:
                print(*message, sep="\n", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
