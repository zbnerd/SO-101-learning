"""One notebook display for two torchrun workers. Full stdout/stderr stay in the saved output."""
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import time
from tqdm import tqdm


def meter(n,total):
    return tqdm.format_meter(n,total,elapsed=0,bar_format="{percentage:5.1f}% |{bar:26}| {n_fmt}/{total_fmt}")


def gpu():
    try:
        raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.total",
                                     "--format=csv,noheader,nounits"],text=True,timeout=3)
        lines=[]
        for row in raw.splitlines():
            i,u,m,t=map(str.strip,row.split(","))
            lines.append(f"GPU {i}  {u}%   VRAM {m}/{t} MiB")
        return "      ".join(lines)
    except (ValueError,OSError,subprocess.SubprocessError):
        return "GPU 사용량 수집 대기"


def panel(s,devices):
    if not s:
        return "실물 입력 및 체크포인트 확인 중\n"+devices
    t=s["step"]
    speed=s["rate"]
    eta=str(timedelta(seconds=round((s["total"]-t)/speed))) if speed>0 else ("00:00" if t==s["total"] else "계산 중")
    parts="   ".join(f"{k} {v:.4f}" for k,v in s["parts"].items())
    lines=[f'{s["kind"]}   Epoch {s["epoch"]}/{s["epochs"]}   {s["stage"]}   ETA {eta}',
           "단계   "+meter(t,s["total"]),"에폭   "+meter(s["cursor"],s["steps"]),
           f'Loss {s["loss"]:.5f}   에폭 평균 {s["mean"]:.5f}   누적 {s["average"]:.5f}   LR {s["lr"]:.3g}',
           parts, f'{s["samples_s"]:.1f} samples/s   GPU당 누적 {s["samples"]//2:,}   마지막 저장 Step {s["saved"]}',
           devices]
    if not s["fresh"]:
        lines[3:5]=[f'저장본 평균 {s["average"]:.5f}' if t else "첫 미니배치 대기"]
    if s["val"]:
        v=s["val"]
        lines.append(f'검증 Epoch {v["epoch"]}   Loss {v["validation_loss"]:.5f}')
        for name,row in v["metrics"].items():
            if isinstance(row,dict) and "mask_ap" in row:
                lines.append(name+"   "+"   ".join(f"{k} {row[k]:.3f}" for k in ("precision","recall","f1","mask_ap50","mask_ap")))
    else:
        lines.append("첫 검증 대기")
    return "\n".join(lines)


def run(work,cmd,config,screen=None):
    from IPython.display import display,clear_output
    out=Path("/kaggle/working")/("rpl_"+config["kind"])
    out.mkdir(exist_ok=True)
    log=out/"train.log"
    state=work/"live.json"
    state.unlink(missing_ok=True)
    if screen is None:
        screen=display({"text/plain":panel(None,"")},display_id=True,raw=True)
    refresh=0.
    devices=""
    def draw():
        nonlocal refresh,devices
        if time.monotonic()>=refresh:
            devices=gpu()
            refresh=time.monotonic()+5
        data=json.loads(state.read_text()) if state.exists() else None
        step=data["step"] if data else 0
        text=f'실험 {config["sequence"]}   전체 '+meter(config["offset"]+step,config["all_steps"])+"\n"+panel(data,devices)
        if screen is None:
            clear_output(wait=True)
            print(text,flush=True)
        else:
            screen.update({"text/plain":text},raw=True)
    with log.open("a") as f:
        with subprocess.Popen(cmd,cwd=work,stdout=f,stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                draw()
                time.sleep(1)
            code=proc.wait()
    draw()
    if code:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-9000))
            tail=f.read().decode(errors="replace")
        raise RuntimeError(f"학습 중단 (exit {code}) · {log}\n{tail}")
    result=json.loads((out/"progress.json").read_text())
    if not (result["completed"] and result["step"]==result["total"] and
            (out/"final.pt").is_file() and (out/"best.pt").is_file() and (out/Path(result["saved"]).name).is_file()):
        raise RuntimeError("저장 파일과 진행 상태를 확인하세요. "+str(out))
    return screen
